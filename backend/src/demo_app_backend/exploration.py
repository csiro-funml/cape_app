"""Posterior-invariant moves for the demo's two discovery distributions."""
from __future__ import annotations

import numpy as np

from demo_app_backend.arrowfm_prior import ArrowDiscovery, orient_skeleton
from demo_app_backend.cape.likelihood import answer_log_probabilities
from demo_app_backend.constraints import constraint_mask


# Soft answer "there is a direct link, direction unsure". The expert model is
# hierarchical (link, then direction given a link), so its likelihood is the
# link level alone: p(i->j) + p(j->i) = sigmoid(beta_edge * max(s_ij, s_ji)).
LINKED = 5
_LIKELIHOOD_COLUMN = {0: 0, 1: 1, 2: 2, LINKED: 3}


def answer_log_likelihoods(W, i, j, config):
    """log p(answer | W) for answers 0, 1, 2 and LINKED, in that order on the last axis."""
    logp = answer_log_probabilities(W, i, j, config.beta_edge, config.beta_dir)
    return np.concatenate((logp, np.logaddexp(logp[..., :1], logp[..., 1:2])), axis=-1)


class ExpertHistoryLikelihood:
    def __init__(self, history, config):
        entries = np.asarray(history, dtype=int).reshape(-1, 3)
        self.i, self.j, y = entries.T
        self.column = np.array([_LIKELIHOOD_COLUMN[int(answer)] for answer in y], dtype=int)
        self.config = config

    def __call__(self, W):
        logp = answer_log_likelihoods(W, self.i, self.j, self.config)
        indices = np.broadcast_to(self.column[:, None], logp.shape[:-1] + (1,))
        return np.take_along_axis(logp, indices, axis=-1).sum(axis=-2).squeeze(-1)


def arrow_block_candidates(W, order, pair):
    """An orbit under an involutive order swap and a binary skeleton-edge change.

    Every state in this four-state block yields the same block. Sampling its exact
    conditional distribution therefore preserves the full joint posterior.
    """
    i, j = pair
    swapped = order.copy()
    a, b = np.flatnonzero(order == i)[0], np.flatnonzero(order == j)[0]
    swapped[a], swapped[b] = swapped[b], swapped[a]
    skeleton = (W != 0) | (W.T != 0)
    candidates = []
    for candidate_order in (order, swapped):
        for present in (False, True):
            candidate_skeleton = skeleton.copy()
            candidate_skeleton[i, j] = candidate_skeleton[j, i] = present
            candidates.append((orient_skeleton(candidate_skeleton, candidate_order), candidate_order.copy()))
    return candidates


def arrow_block_distribution(discovery, W, order, pair, likelihood, constraints=()):
    candidates = arrow_block_candidates(W, order, pair)
    logp = np.array([discovery.log_prob(graph, ordering) for graph, ordering in candidates])
    logp += likelihood(np.asarray([graph for graph, _ in candidates]))
    logp = np.where(constraint_mask([graph for graph, _ in candidates], constraints), logp, -np.inf)
    total = np.logaddexp.reduce(logp)
    if not np.isfinite(total):
        raise ValueError("ArrowFM conditional update produced invalid probabilities")
    return candidates, np.exp(logp - total)


def fresh_log_acceptance(old_W, new_W, likelihood, constraints=()):
    if not constraint_mask(new_W, constraints):
        return -np.inf
    # q0 cancels only because the independent proposal is exactly q0.
    return float(min(0.0, likelihood(new_W) - likelihood(old_W)))


def explore(posterior, orders, discovery, history, config, rng, constraints=(), latest_pair=None):
    diagnostics = {"fresh_proposals": 0, "fresh_accepted": 0, "block_updates": 0, "block_changed": 0}
    if (not history and not constraints) or config.rejuvenate_steps == 0:
        return diagnostics
    likelihood = ExpertHistoryLikelihood(history, config)
    d = posterior.particles[0].shape[0]
    latest_pair = latest_pair if latest_pair is not None else (history or constraints)[-1][:2]
    for _ in range(config.rejuvenate_steps):
        for index, W in enumerate(posterior.particles):
            order = orders[index] if orders is not None else None
            if isinstance(discovery, ArrowDiscovery):
                for pair in (latest_pair, rng.choice(d, 2, replace=False)):
                    candidates, probabilities = arrow_block_distribution(discovery, W, order, pair, likelihood, constraints)
                    candidate_W, candidate_order = candidates[rng.choice(4, p=probabilities)]
                    diagnostics["block_updates"] += 1
                    diagnostics["block_changed"] += int(
                        not np.array_equal(W, candidate_W) or not np.array_equal(order, candidate_order)
                    )
                    W, order = candidate_W, candidate_order
            if rng.random() < 0.1:
                diagnostics["fresh_proposals"] += 1
                candidate_W, candidate_order = discovery.sample(rng)
                if np.log(rng.random()) < fresh_log_acceptance(W, candidate_W, likelihood, constraints):
                    diagnostics["fresh_accepted"] += 1
                    W, order = candidate_W, candidate_order
            posterior.particles[index] = W
            if orders is not None:
                orders[index] = order
    return diagnostics
