from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


def ridge_coef(Xp: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    if Xp.size == 0:
        return np.zeros((0,), dtype=float)
    XtX = Xp.T @ Xp
    XtX.flat[:: XtX.shape[0] + 1] += ridge
    Xty = Xp.T @ y
    return np.linalg.solve(XtX, Xty)


def sample_linear_dag(
    X: np.ndarray,
    rng: np.random.Generator,
    max_parents: int,
    corr_screen_k: int,
    ridge: float,
) -> np.ndarray:
    if X.ndim != 2:
        raise ValueError("X must be a 2D array")
    if max_parents < 0:
        raise ValueError("max_parents must be non-negative")
    if corr_screen_k < 1:
        raise ValueError("corr_screen_k must be at least 1")
    if ridge < 0:
        raise ValueError("ridge must be non-negative")

    n, d = X.shape
    order = rng.permutation(d)
    W = np.zeros((d, d), dtype=float)

    for pos, j in enumerate(order):
        prev = order[:pos]
        if prev.size == 0 or max_parents == 0:
            continue
        y = X[:, j]
        Xprev = X[:, prev]

        corrs = np.abs((Xprev.T @ y) / max(1, (n - 1)))
        k = min(corr_screen_k, prev.size)
        cand_idx = np.argpartition(-corrs, kth=k - 1)[:k]
        cand_parents = prev[cand_idx]

        if cand_parents.size > max_parents:
            cand_corrs = corrs[cand_idx]
            top = np.argpartition(-cand_corrs, kth=max_parents - 1)[:max_parents]
            parents = cand_parents[top]
        else:
            parents = cand_parents

        coef = ridge_coef(X[:, parents], y, ridge=ridge)
        for pnode, w in zip(parents, coef):
            if abs(w) > 1e-3:
                W[pnode, j] = float(w)

    return W


def make_q0_particles_bootstrap(
    X: np.ndarray,
    S: int,
    seed: int,
    bootstrap_n: int | None,
    max_parents: int,
    corr_screen_k: int,
    ridge: float,
    progress: Callable[[int, int], None] | None = None,
) -> list[np.ndarray]:
    """Fit S linear DAGs to bootstrap resamples; `progress(done, S)` follows each fit."""
    if S < 1:
        raise ValueError("S must be at least 1")
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array")

    rng = np.random.default_rng(seed)
    n, _ = X.shape
    if bootstrap_n is None:
        bootstrap_n = n
    if bootstrap_n < 1:
        raise ValueError("bootstrap_n must be at least 1")

    particles: list[np.ndarray] = []
    for done in range(1, S + 1):
        idx = rng.integers(0, n, size=bootstrap_n)
        Xb = X[idx]
        particles.append(sample_linear_dag(Xb, rng, max_parents, corr_screen_k, ridge))
        if progress is not None:
            progress(done, S)
    return particles


@dataclass(frozen=True)
class BootstrapDiscovery:
    """The bootstrap distribution used at initialization, with an advancing RNG."""

    X: np.ndarray
    bootstrap_n: int | None
    max_parents: int
    corr_screen_k: int
    ridge: float

    def sample(self, rng: np.random.Generator) -> tuple[np.ndarray, None]:
        n = self.X.shape[0]
        indices = rng.integers(0, n, size=self.bootstrap_n or n)
        return sample_linear_dag(
            self.X[indices], rng, self.max_parents, self.corr_screen_k, self.ridge,
        ), None
