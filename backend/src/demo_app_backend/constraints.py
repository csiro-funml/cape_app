"""Hard structural restrictions and importance-corrected discovery proposals.

Answers 0/1 require a direction, 2 excludes both, and 3/4 exclude only the
forward/reverse direction. Constraints use canonical unordered pair indices.
"""
from __future__ import annotations

import numpy as np

from demo_app_backend.arrowfm_prior import ArrowDiscovery, orient_skeleton


BOOTSTRAP_CONSTRAINT_MAX_PROPOSALS = 5000


class ConstraintConflictError(ValueError):
    """A rejected cycle, with original variable identifiers for UI highlighting."""

    def __init__(self, path):
        self.path = path
        super().__init__("These constraints require a directed cycle: " +
                         " → ".join(path) +
                         ". Revise or remove one of the required links.")


def constraint_mask(graphs, constraints):
    graphs = np.asarray(graphs)
    valid = np.ones(graphs.shape[:-2], dtype=bool)
    for i, j, answer in constraints:
        forward = np.abs(graphs[..., i, j]) > 1e-12
        reverse = np.abs(graphs[..., j, i]) > 1e-12
        valid &= (forward & ~reverse, reverse & ~forward,
                  ~(forward | reverse), ~forward, ~reverse)[answer]
    return valid


def required_predecessors(d, constraints):
    predecessors = [set() for _ in range(d)]
    for i, j, answer in constraints:
        if answer == 0:
            predecessors[j].add(i)
        elif answer == 1:
            predecessors[i].add(j)
    return predecessors


def validate_constraints(constraints, names):
    """Pair replacement handles same-pair conflicts; required edges must be a DAG."""
    predecessors = required_predecessors(len(names), constraints)
    visiting, visited, path = set(), set(), []

    def visit(node):
        if node in visiting:
            # Traversal follows predecessors, so reverse to describe edge direction.
            cycle = list(reversed(path[path.index(node):] + [node]))
            raise ConstraintConflictError([names[k] for k in cycle])
        if node in visited:
            return
        visiting.add(node)
        path.append(node)
        for parent in sorted(predecessors[node]):
            visit(parent)
        path.pop()
        visiting.remove(node)
        visited.add(node)

    for node in range(len(names)):
        visit(node)


def arrow_order_proposal(discovery, constraints, rng=None, order=None):
    """Restricted Plackett–Luce proposal and log(q0(order)/proposal(order)).

Choosing only eligible nodes guarantees the required partial order. Renormalizing
at each position is NOT exact conditioning of Plackett–Luce; the returned ratio
is essential. Supplying an order evaluates the same proposal for exact tests.
"""
    d = len(discovery.scores)
    predecessors = required_predecessors(d, constraints)
    remaining, placed, sampled = set(range(d)), set(), []
    log_ratio = 0.0
    for position in range(d):
        available = sorted(node for node in remaining if predecessors[node] <= placed)
        if not available:
            raise ValueError("Required links contain a directed cycle.")
        log_all = np.logaddexp.reduce(discovery.scores[sorted(remaining)])
        log_available = np.logaddexp.reduce(discovery.scores[available])
        node = int(order[position]) if order is not None else int(rng.choice(
            available, p=np.exp(discovery.scores[available] - log_available)))
        if node not in available:
            return np.asarray(order), -np.inf
        log_ratio += log_available - log_all
        sampled.append(node)
        placed.add(node)
        remaining.remove(node)
    return np.asarray(sampled), float(log_ratio)


def forced_skeleton(order, constraints):
    ranks = np.argsort(order)
    forced = []
    for i, j, answer in constraints:
        if answer in (0, 1):
            forced.append((i, j, True))
        elif answer == 2 or (answer == 3 and ranks[i] < ranks[j]) or (answer == 4 and ranks[j] < ranks[i]):
            forced.append((i, j, False))
    return forced


def conditioned_particles(discovery, constraints, count, rng):
    """Return valid particles, latent orders, normalized weights, and diagnostics."""
    particles, orders, log_weights = [], [], []
    proposals = 0
    if isinstance(discovery, ArrowDiscovery):
        p = discovery.probabilities
        for _ in range(count):
            order, log_ratio = arrow_order_proposal(discovery, constraints, rng=rng)
            upper = np.triu(rng.random(p.shape) < p, 1)
            skeleton = upper | upper.T
            for i, j, present in forced_skeleton(order, constraints):
                skeleton[i, j] = skeleton[j, i] = present
                log_ratio += np.log(p[i, j]) if present else np.log1p(-p[i, j])
            particles.append(orient_skeleton(skeleton, order))
            orders.append(order)
            log_weights.append(log_ratio)
        proposals = count
        weights = np.exp(log_weights - np.logaddexp.reduce(log_weights))
        method = "arrow_importance"
    else:
        predecessors = required_predecessors(discovery.X.shape[1], constraints)
        if any(len(parents) > discovery.max_parents for parents in predecessors):
            raise ValueError("Required links exceed this bootstrap run's maximum parents. "
                             "Use ArrowFM, increase maximum parents, or revise the constraints.")
        while len(particles) < count and proposals < BOOTSTRAP_CONSTRAINT_MAX_PROPOSALS:
            graph, _ = discovery.sample(rng)
            proposals += 1
            if constraint_mask(graph, constraints):
                particles.append(graph)
        if len(particles) != count:
            raise ValueError(
                f"Bootstrap found {len(particles)} of {count} required valid graphs in "
                f"{proposals} attempts. The constraints were not saved. Use ArrowFM or "
                "revise the constraints; this sampling limit does not prove they are impossible.")
        orders = None
        weights = np.full(count, 1 / count)
        method = "bootstrap_rejection"
    return particles, orders, weights, {
        "constraint_sampler": method,
        "constraint_proposals": proposals,
        "constraint_particles": count,
        "constraint_initial_ess": float(1 / np.sum(weights ** 2)),
    }
