"""The expert answer model: how likely each answer about a pair of variables is under a candidate graph."""

from __future__ import annotations

import numpy as np

# Edge weights are compared on a log scale relative to this size.
WEIGHT_SCALE = 0.1


def answer_log_probabilities(W: np.ndarray, i: int, j: int, beta_edge: float, beta_dir: float) -> np.ndarray:
    """Log probabilities of the answers i -> j, j -> i and no direct link, in that order on the last axis.

    The model is hierarchical: whether there is a direct link, then its direction given a link. beta_edge and
    beta_dir set how reliable the expert is about each. W is a weighted adjacency matrix, or a stack of them
    on the last two axes. i and j may also be arrays of pairs.
    """
    s_ij = np.log(1e-6 + np.abs(W[..., i, j]) / WEIGHT_SCALE)
    s_ji = np.log(1e-6 + np.abs(W[..., j, i]) / WEIGHT_SCALE)
    edge_logit = beta_edge * np.maximum(s_ij, s_ji)
    direction_logit = beta_dir * (s_ij - s_ji)
    log_edge = -np.logaddexp(0.0, -edge_logit)
    return np.stack((
        log_edge - np.logaddexp(0.0, -direction_logit),
        log_edge - np.logaddexp(0.0, direction_logit),
        -np.logaddexp(0.0, edge_logit),
    ), axis=-1)


def answer_probabilities(W: np.ndarray, i: int, j: int, beta_edge: float, beta_dir: float) -> np.ndarray:
    """Probabilities of the answers i -> j, j -> i and no direct link (see answer_log_probabilities)."""
    return np.exp(answer_log_probabilities(W, i, j, beta_edge, beta_dir))
