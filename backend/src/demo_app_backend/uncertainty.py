"""How settled the model is about each pair of variables.

For an unordered pair the model's belief is a distribution over three
relationships: source -> target, target -> source, or no direct link. Candidate
graphs are DAGs, so the two directions are exclusive and the three sum to one.
"""
from __future__ import annotations

from typing import Any

import numpy as np


# A pair counts as uncertain until one relationship reaches this probability.
UNCERTAIN_LINK_CONFIDENCE = 0.8


def _pair_beliefs(marginals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    i, j = np.triu_indices(len(marginals), 1)
    forward, reverse = marginals[i, j], marginals[j, i]
    probabilities = np.clip(np.stack((forward, reverse, 1 - forward - reverse), axis=1), 0, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(probabilities > 0, probabilities * np.log(probabilities), 0.0)
    # Normalized to [0, 1]: 0 when one relationship is certain, 1 when all three are equally likely.
    entropy = -terms.sum(axis=1) / np.log(3)
    return i, j, probabilities, entropy


def link_uncertainty(marginals: np.ndarray) -> dict[str, float | int]:
    """Mean normalized entropy over all pairs, and the number of uncertain pairs."""
    if len(marginals) < 2:
        return {"link_uncertainty": 0.0, "uncertain_links": 0}
    _, _, probabilities, entropy = _pair_beliefs(marginals)
    return {
        "link_uncertainty": float(entropy.mean()),
        "uncertain_links": int((probabilities.max(axis=1) < UNCERTAIN_LINK_CONFIDENCE).sum()),
    }


def uncertain_pairs(marginals: np.ndarray, var_names: list[str]) -> list[dict[str, Any]]:
    """Every uncertain pair, most uncertain first."""
    if len(marginals) < 2:
        return []
    i, j, probabilities, entropy = _pair_beliefs(marginals)
    uncertain = np.flatnonzero(probabilities.max(axis=1) < UNCERTAIN_LINK_CONFIDENCE)
    ranked = uncertain[np.argsort(-entropy[uncertain], kind="stable")]
    return [
        {
            "source": var_names[i[k]], "target": var_names[j[k]],
            "p_source_to_target": float(probabilities[k, 0]),
            "p_target_to_source": float(probabilities[k, 1]),
            "p_no_direct_link": float(probabilities[k, 2]),
            "uncertainty": float(entropy[k]),
        }
        for k in ranked
    ]
