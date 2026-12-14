from __future__ import annotations

import numpy as np

from demo_app_backend.cape.dag_ops import is_acyclic


MAP_DAG_EDGE_THRESHOLD = 0.5
MAP_DAG_MIN_EDGES = 10


def compute_map_dag(
    var_names: list[str],
    marginals: np.ndarray,
    *,
    threshold: float = MAP_DAG_EDGE_THRESHOLD,
    min_edges: int = MAP_DAG_MIN_EDGES,
) -> list[dict]:
    """Greedy acyclic best-guess DAG from posterior edge marginals.

    Candidate directed edges are sorted by descending probability and accepted
    one at a time into a running adjacency matrix, skipping any edge that
    would create a cycle. Edges below `threshold` are only used to backfill if
    fewer than `min_edges` edges clear the threshold, so the result is never
    near-empty regardless of how diffuse the marginals are.
    """
    d = len(var_names)
    all_candidates = sorted(
        (
            (i, j, float(marginals[i, j]))
            for i in range(d)
            for j in range(d)
            if i != j
        ),
        key=lambda c: (-c[2], c[0], c[1]),
    )

    accepted = np.zeros((d, d), dtype=float)
    kept: list[tuple[int, int, float]] = []

    def try_accept(i: int, j: int, probability: float) -> None:
        accepted[i, j] = 1.0
        if is_acyclic(accepted):
            kept.append((i, j, probability))
        else:
            accepted[i, j] = 0.0

    above_threshold = [c for c in all_candidates if c[2] >= threshold]
    for i, j, probability in above_threshold:
        try_accept(i, j, probability)

    if len(kept) < min_edges:
        already_tried = {(i, j) for i, j, _ in above_threshold}
        for i, j, probability in all_candidates:
            if len(kept) >= min_edges:
                break
            if (i, j) in already_tried:
                continue
            try_accept(i, j, probability)

    # A node with no incident edge yet has no path to or from it, so linking
    # it to its single strongest candidate can never create a cycle. Without
    # this, a node's spring-layout position (which is connectivity-guaranteed,
    # see layout.py::_skeleton_graph) can visually imply a link that isn't
    # actually drawn, making the graph look more fragmented than it is.
    connected = {i for i, j, _ in kept} | {j for i, j, _ in kept}
    for i in range(d):
        if i in connected:
            continue
        best = max((c for c in all_candidates if c[0] == i or c[1] == i), key=lambda c: c[2])
        try_accept(*best)
        connected.add(best[0])
        connected.add(best[1])

    return [
        {"source": var_names[i], "target": var_names[j], "i": i, "j": j, "probability": probability}
        for i, j, probability in kept
    ]
