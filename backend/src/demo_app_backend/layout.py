from __future__ import annotations

import math

import networkx as nx
import numpy as np


# Wider than tall: graph panels are roughly 2:1 on desktop, and labels are wider than they are tall.
GRAPH_WIDTH = 1280
GRAPH_HEIGHT = 640
GRAPH_MARGIN = 60
EDGE_THRESHOLD = 0.04  # also used by session.py::_edges() to decide which edges are worth showing
SPRING_ITERATIONS = 300  # D=33, so O(D^2 * iters) is trivial; favor convergence
# Each node's label sits below it, so two nodes collide when their centres are closer than
# about a label's width horizontally AND a node-plus-label's height vertically (layout units).
LABEL_CLEARANCE = (100.0, 80.0)
SEPARATION_ITERATIONS = 80


def compute_layout(
    var_names: list[str],
    marginals: np.ndarray,
    *,
    previous: dict[str, tuple[float, float]] | None = None,
    width: int = GRAPH_WIDTH,
    height: int = GRAPH_HEIGHT,
    margin: int = GRAPH_MARGIN,
    edge_threshold: float = EDGE_THRESHOLD,
    iterations: int = SPRING_ITERATIONS,
    seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """Force-directed node layout driven by posterior edge marginals.

    Unlike a layered/topological layout, this makes no acyclicity assumption and
    has no dependency on any ground-truth DAG - only the discovered edge_marginals
    matrix. Nodes that the posterior currently believes are more likely connected
    (in either direction) are placed closer together. Kamada-Kawai (seeded from
    the spring layout or the previous positions) gives fewer edge crossings than
    a spring layout alone. The result is stretched to fill the canvas and nodes
    whose labels would collide are pushed apart.
    """
    graph = _skeleton_graph(var_names, marginals, edge_threshold)

    scale = min(width, height) / 2 - margin
    center = (width / 2, height / 2)

    pos_seed = _seed_positions(var_names, previous, center, scale, seed)

    name_order = {name: i for i, name in enumerate(var_names)}
    components = [sorted(c, key=lambda n: name_order[n]) for c in nx.connected_components(graph)]

    if len(components) <= 1:
        k = (2 * scale) / math.sqrt(max(len(var_names), 1))
        raw = nx.spring_layout(
            graph,
            k=k,
            pos=pos_seed,
            iterations=iterations,
            weight="weight",
            scale=scale,
            center=center,
            seed=seed,
        )
        raw = _kamada_kawai(graph, raw, scale, center)
    else:
        components.sort(key=lambda c: (-len(c), name_order[c[0]]))
        raw = _packed_component_layout(
            graph, components, pos_seed, width, height, margin, iterations, seed
        )

    return _separate_labels(_fill_canvas(raw, width, height, margin), width, height, margin)


def _packed_component_layout(
    graph: nx.Graph,
    components: list[list[str]],
    pos_seed: dict[str, np.ndarray],
    width: int,
    height: int,
    margin: int,
    iterations: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Lay out each connected component independently, then pack them into a
    grid of cells (largest component first).

    A single spring_layout over the whole graph pushes disconnected
    components apart via repulsion with nothing pulling them back together,
    while each component's own few internal edges still crush its nodes
    together under a `k` tuned for the *full* node count. That produces the
    worst of both worlds: wasted empty canvas between components and
    unreadable overlap within them. A discovery method whose marginals are
    sparse (e.g. ArrowFM on this dataset) produces many small, similarly
    sized components, which makes this especially visible. Packing each
    component into its own appropriately-sized region fixes both.
    """
    n = len(components)
    cols = max(1, math.ceil(math.sqrt(n)))
    rows = max(1, math.ceil(n / cols))
    cell_w = (width - 2 * margin) / cols
    cell_h = (height - 2 * margin) / rows

    positions: dict[str, np.ndarray] = {}

    for idx, nodes in enumerate(components):
        row, col = divmod(idx, cols)
        cell_center = (
            margin + cell_w * (col + 0.5),
            margin + cell_h * (row + 0.5),
        )
        if len(nodes) == 1:
            positions[nodes[0]] = np.array(cell_center, dtype=float)
            continue

        # Scale how much of the cell a component actually uses by its size,
        # so a 2-node pair doesn't spread across the same footprint as a
        # much larger cluster in a neighboring cell.
        fill_fraction = min(1.0, 0.35 + 0.15 * math.sqrt(len(nodes)))
        local_scale = max((min(cell_w, cell_h) / 2 - margin / 4) * fill_fraction, 20.0)
        local_k = (2 * local_scale) / math.sqrt(len(nodes))

        subgraph = graph.subgraph(nodes)
        local_pos_seed = {
            name: pos_seed.get(name, np.array(cell_center, dtype=float)) for name in nodes
        }
        local_raw = nx.spring_layout(
            subgraph,
            k=local_k,
            pos=local_pos_seed,
            iterations=iterations,
            weight="weight",
            scale=local_scale,
            center=cell_center,
            seed=seed,
        )
        positions.update(_kamada_kawai(subgraph, local_raw, local_scale, cell_center))

    return positions


def _kamada_kawai(graph: nx.Graph, pos: dict, scale: float, center) -> dict:
    """Refine a connected layout; stronger links get shorter target lengths."""
    if graph.number_of_nodes() < 3:
        return pos
    lengths = {(u, v): 1.0 / math.sqrt(max(w, 0.05)) for u, v, w in graph.edges(data="weight")}
    nx.set_edge_attributes(graph, lengths, "length")
    return nx.kamada_kawai_layout(graph, pos=pos, weight="length", scale=scale, center=center)


def _fill_canvas(raw: dict, width: int, height: int, margin: int) -> dict[str, np.ndarray]:
    """Stretch positions independently in x and y to fill the canvas inside the margin."""
    names = list(raw)
    xy = np.array([raw[name] for name in names], dtype=float)
    low, span = xy.min(axis=0), np.ptp(xy, axis=0)
    room = np.array([width - 2 * margin, height - 2 * margin], dtype=float)
    # A single node, or nodes in one line, stay centred along the degenerate axis.
    scaled = np.where(span > 1e-9, (xy - low) / np.where(span > 1e-9, span, 1) * room, room / 2) + margin
    return {name: scaled[i] for i, name in enumerate(names)}


def _separate_labels(pos: dict, width: int, height: int, margin: int) -> dict[str, tuple[float, float]]:
    """Push apart node pairs whose LABEL_CLEARANCE boxes overlap, staying inside the canvas.

    Each overlapping pair moves apart along whichever axis needs the smaller
    (relative) move, so labels end up side by side or stacked, not on top of nodes.
    """
    names = list(pos)
    xy = np.array([pos[name] for name in names], dtype=float)
    clearance = np.array(LABEL_CLEARANCE)
    for _ in range(SEPARATION_ITERATIONS):
        moved = False
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                delta = xy[b] - xy[a]
                overlap = clearance - np.abs(delta)
                if (overlap <= 0).any():
                    continue
                axis = int(np.argmin(overlap / clearance))
                # Coincident nodes separate in name order, so the result stays deterministic.
                direction = 1.0 if delta[axis] >= 0 else -1.0
                xy[a, axis] -= direction * overlap[axis] / 2
                xy[b, axis] += direction * overlap[axis] / 2
                moved = True
        xy[:, 0] = xy[:, 0].clip(margin, width - margin)
        xy[:, 1] = xy[:, 1].clip(margin, height - margin)
        if not moved:
            break
    return {name: (float(xy[i, 0]), float(xy[i, 1])) for i, name in enumerate(names)}


def _skeleton_graph(
    var_names: list[str], marginals: np.ndarray, edge_threshold: float
) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(var_names)

    n = len(var_names)
    for i in range(n):
        for j in range(i + 1, n):
            skeleton_p = min(1.0, float(marginals[i, j]) + float(marginals[j, i]))
            if skeleton_p >= edge_threshold:
                graph.add_edge(var_names[i], var_names[j], weight=skeleton_p)

    # Force-directed layout has no gravity-to-center term, so a fully isolated
    # node can drift arbitrarily far under repulsion alone, which then blows up
    # the final rescale for every other node. Guarantee every node has at least
    # one edge by connecting isolated nodes to their strongest marginal neighbor.
    #
    # When a discovery method's marginals are very sparse (e.g. many nodes with
    # literally zero signal to everyone else), every isolated node ties for
    # "best" candidate at the same score. Picking the single first-encountered
    # tied candidate would collapse all of them onto the same anchor node in
    # the layout; instead, spread ties across the tied pool by the isolated
    # node's own index so they fan out instead of stacking on top of each other.
    for i, name in enumerate(var_names):
        if graph.degree(name) > 0:
            continue
        best_p = -1.0
        tied: list[int] = []
        for j in range(n):
            if j == i:
                continue
            skeleton_p = min(1.0, float(marginals[i, j]) + float(marginals[j, i]))
            if skeleton_p > best_p:
                best_p = skeleton_p
                tied = [j]
            elif skeleton_p == best_p:
                tied.append(j)
        if tied:
            best_j = tied[i % len(tied)]
            graph.add_edge(name, var_names[best_j], weight=max(best_p, 0.01))

    return graph


def _seed_positions(
    var_names: list[str],
    previous: dict[str, tuple[float, float]] | None,
    center: tuple[float, float],
    scale: float,
    seed: int,
) -> dict[str, np.ndarray]:
    if previous is not None:
        return {
            name: np.array(previous.get(name, center), dtype=float)
            for name in var_names
        }

    rng = np.random.default_rng(seed)
    return {
        name: np.array(
            (
                center[0] + rng.uniform(-scale, scale),
                center[1] + rng.uniform(-scale, scale),
            ),
            dtype=float,
        )
        for name in var_names
    }
