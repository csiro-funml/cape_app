"""A deterministic decision summary of the current weighted DAG particles."""
from __future__ import annotations

import numpy as np

from demo_app_backend.cape.dag_ops import is_acyclic


TIE_TOLERANCE = 1e-12


def posterior_medoid(particles, weights):
    """Minimize expected directed-adjacency Hamming loss over supported particles.

    With marginal P_ij, a candidate A has risk sum(A*(1-P) + (1-A)*P).
    This is the weighted pairwise disagreement objective in O(S*d*d), without
    constructing all S*S distances. A reversal costs two edge disagreements.
    Duplicate particles contribute their full combined mass. Magnitudes of
    bootstrap regression coefficients are not part of this structural loss.
    """
    graphs = np.asarray(particles)
    weights = np.asarray(weights, dtype=float)
    if (graphs.ndim != 3 or graphs.shape[0] == 0 or graphs.shape[1] != graphs.shape[2]
            or graphs.shape[1] == 0 or weights.shape != (len(graphs),)):
        raise ValueError("Cannot summarize an empty or malformed posterior.")
    if not np.isfinite(graphs).all() or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Cannot summarize a posterior with invalid values or weights.")
    total = weights.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Cannot summarize a posterior without positive weight.")
    weights = weights / total
    adjacency = np.abs(graphs) > 1e-12
    # Summing many normalized weights can overshoot one by roundoff. Keep
    # exported probabilities bounded and disagreement scores nonnegative.
    marginals = np.clip(np.einsum("s,sij->ij", weights, adjacency), 0, 1)
    scores = np.sum(np.where(adjacency, 1 - marginals, marginals), axis=(1, 2))
    supported = np.flatnonzero(weights > 0)
    minimum = scores[supported].min()
    tied = supported[np.abs(scores[supported] - minimum) <= TIE_TOLERANCE]
    # Ties depend on structure, not particle order or RNG. Packing preserves
    # lexicographic order of the row-major binary adjacency entries.
    selected = min(tied, key=lambda index: np.packbits(adjacency[index]).tobytes())
    graph = adjacency[selected].astype(int)
    if not is_acyclic(graph):
        raise ValueError("The selected posterior graph is not acyclic; export was not created.")
    matching = np.all(adjacency == adjacency[selected], axis=(1, 2))
    return graph, marginals, {
        "method": "weighted_posterior_medoid",
        "loss": "directed_adjacency_hamming",
        "orientation_reversal_cost": 2,
        "expected_edge_disagreement": float(scores[selected]),
        "selected_graph_posterior_mass": float(np.clip(weights[matching].sum(), 0, 1)),
        "particle_count": len(graphs),
        "candidate_support": "positive_weight_particles",
        "tie_break": "lexicographic_row_major_adjacency",
        "tie_tolerance": TIE_TOLERANCE,
        "notes": "An existing posterior DAG minimizing expected edge disagreement. This is a representative summary, not a MAP estimate or a claim of ground truth.",
    }
