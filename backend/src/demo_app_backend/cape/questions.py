"""Choosing the next system question."""

from __future__ import annotations

import numpy as np

from demo_app_backend.cape.particle_posterior import ParticlePosterior


def screen_pairs_uncertain(marginals: np.ndarray, top_k: int) -> list[tuple[int, int]]:
    """The top_k pairs (i, j) with i < j whose links are most uncertain, most uncertain first."""
    D = marginals.shape[0]
    scored = []
    for i in range(D):
        for j in range(i + 1, D):
            # A pair is as uncertain as its more uncertain direction; p(1 - p) peaks at p = 0.5.
            p_ij, p_ji = marginals[i, j], marginals[j, i]
            scored.append(((i, j), float(max(p_ij * (1.0 - p_ij), p_ji * (1.0 - p_ji)))))
    scored.sort(key=lambda item: -item[1])
    return [pair for pair, _ in scored[:top_k]]


def most_informative_pair(
    posterior: ParticlePosterior, candidates: list[tuple[int, int]], beta_edge: float, beta_dir: float,
) -> tuple[tuple[int, int], float]:
    """The candidate with the highest expected information gain, and that gain. Ties go to the earlier one."""
    best_pair, best_eig = None, -1.0
    for i, j in candidates:
        value = posterior.eig_for_pair(i, j, beta_edge, beta_dir)
        if value > best_eig:
            best_pair, best_eig = (i, j), value
    return best_pair, float(best_eig)
