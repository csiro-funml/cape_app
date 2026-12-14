from __future__ import annotations

import numpy as np


def is_acyclic(W: np.ndarray) -> bool:
    """Whether the directed graph with weighted adjacency matrix W has no cycles (depth-first search)."""
    A = np.abs(W) > 1e-12
    D = A.shape[0]
    visited = [False] * D
    on_stack = [False] * D

    def has_cycle_from(v: int) -> bool:
        visited[v] = on_stack[v] = True
        for u in range(D):
            if A[v, u] and (on_stack[u] or (not visited[u] and has_cycle_from(u))):
                return True
        on_stack[v] = False
        return False

    return not any(not visited[node] and has_cycle_from(node) for node in range(D))
