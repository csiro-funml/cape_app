"""The expert answer model: how likely each answer about a pair of variables is under a candidate graph."""

from __future__ import annotations

import numpy as np

# The constants of the paper's direction score, equation (1) of Bonilla, Zhao and Steinberg (ICML 2026):
#     s_ij = g(|W_ij| / gamma) with g(u) = log(epsilon + u), and lambda = 0.
# WEIGHT_SCALE is the paper's gamma and EPSILON its epsilon. The paper and its code use gamma = 0.1 and
# epsilon = 1e-6, chosen for weighted graphs. The app samples 0/1 graphs from ArrowFM, for which those values
# make every expert answer near-certain whatever beta_edge and beta_dir are. These values make a present edge
# (|W_ij| = 1) score +1 and an absent one -1, so that sigmoid(beta_edge) is the chance the expert is right
# about whether there is a link, and sigmoid(2 * beta_dir) the chance they are right about its direction.
# See "Expert answer model" in docs/reference.md.
EPSILON = float(np.exp(-1.0))  # about 0.368
WEIGHT_SCALE = float(1.0 / (np.e - np.exp(-1.0)))  # about 0.425


def answer_log_probabilities(W: np.ndarray, i: int, j: int, beta_edge: float, beta_dir: float) -> np.ndarray:
    """Log probabilities of the answers i -> j, j -> i and no direct link, in that order on the last axis.

    The model is hierarchical: whether there is a direct link, then its direction given a link. beta_edge and
    beta_dir set how reliable the expert is about each. W is a weighted adjacency matrix, or a stack of them
    on the last two axes. i and j may also be arrays of pairs.
    """
    s_ij = np.log(EPSILON + np.abs(W[..., i, j]) / WEIGHT_SCALE)
    s_ji = np.log(EPSILON + np.abs(W[..., j, i]) / WEIGHT_SCALE)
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
