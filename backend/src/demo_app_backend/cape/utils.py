from __future__ import annotations

import numpy as np


def entropy_categorical(p: np.ndarray) -> float:
    """Entropy, in nats, of a categorical distribution."""
    p = np.clip(p, 1e-12, 1.0)
    return float(-np.sum(p * np.log(p)))


def ess(weights: np.ndarray) -> float:
    """Effective sample size of a set of weights."""
    w = weights / np.sum(weights)
    return float(1.0 / np.sum(w**2))


def normalize(weights: np.ndarray) -> np.ndarray:
    """Weights scaled to sum to one, or uniform weights if they sum to zero or less."""
    s = float(np.sum(weights))
    if s <= 0:
        return np.full_like(weights, 1.0 / len(weights), dtype=float)
    return weights / s
