"""The posterior over causal graphs, approximated by weighted candidate graphs (particles)."""

from __future__ import annotations

import numpy as np

from demo_app_backend.cape.likelihood import answer_log_probabilities, answer_probabilities
from demo_app_backend.cape.utils import entropy_categorical, normalize


class ParticlePosterior:
    def __init__(self, particles: list[np.ndarray], weights: np.ndarray | None = None):
        self.particles = particles  # Weighted adjacency matrices, D x D.
        S = len(particles)
        if weights is None:
            self.weights = np.full(S, 1.0 / S, dtype=float)
        else:
            self.weights = normalize(weights.astype(float))

    def predictive_answer_dist(self, i: int, j: int, beta_edge: float, beta_dir: float) -> np.ndarray:
        """Posterior predictive probabilities of the answers i -> j, j -> i and no direct link."""
        return self.weights @ answer_probabilities(np.asarray(self.particles), i, j, beta_edge, beta_dir)

    def eig_for_pair(self, i: int, j: int, beta_edge: float, beta_dir: float) -> float:
        """Expected information gain about the graph from asking the expert about the pair (i, j)."""
        logp = answer_log_probabilities(np.asarray(self.particles), i, j, beta_edge, beta_dir)
        p = np.exp(logp)
        return float(entropy_categorical(self.weights @ p) + self.weights @ np.sum(p * logp, axis=1))

    def reweight(self, log_likelihood: np.ndarray) -> None:
        """Multiply each particle's weight by its likelihood, given as logs, and renormalize."""
        with np.errstate(divide="ignore"):
            logw = np.log(self.weights) + log_likelihood
        total = np.logaddexp.reduce(logw)
        if not np.isfinite(total):
            raise ValueError("Expert update produced invalid particle weights")
        self.weights = np.exp(logw - total)

    def resample(self, rng: np.random.Generator) -> np.ndarray:
        """Systematic resampling to equal weights. Returns the index of each new particle's ancestor."""
        S = len(self.weights)
        positions = (rng.random() + np.arange(S)) / S
        csum = np.cumsum(self.weights)
        csum[-1] = 1.0
        idx = np.zeros(S, dtype=int)
        i = j = 0
        while i < S:
            if positions[i] < csum[j]:
                idx[i] = j
                i += 1
            else:
                j += 1
        self.particles = [self.particles[k].copy() for k in idx]
        self.weights = np.full(S, 1.0 / S, dtype=float)
        return idx

    def edge_marginals(self) -> np.ndarray:
        """Posterior probability of each directed edge i -> j."""
        marginals = np.zeros_like(self.particles[0], dtype=float)
        for w, W in zip(self.weights, self.particles):
            marginals += w * (np.abs(W) > 1e-12)
        return marginals
