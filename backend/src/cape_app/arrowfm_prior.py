from __future__ import annotations

from dataclasses import dataclass

import numpy as np


_ARROWFM_INSTALL_HINT = (
    "ArrowFM is not installed. Reinstall the backend from the app's folder with: pip install -e ./backend "
    "(see INSTALL.md). "
    "ArrowFM also downloads pretrained weights from Hugging Face at runtime, "
    "so the machine running the backend needs network access the first time it is used."
)

PROBABILITY_EPSILON = 1e-12

# The version of ArrowFM's weights on Hugging Face (ryan-thompson/arrowfm-base) that the app is tested with.
# Change it together with the arrowfm commit in pyproject.toml; see "ArrowFM version" in INSTALL.md.
ARROWFM_WEIGHTS_REVISION = "49a256f80fd38e2df85b974fd00bdc202322dae8"


def orient_skeleton(skeleton: np.ndarray, order: np.ndarray) -> np.ndarray:
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(len(order))
    return (skeleton & (ranks[:, None] < ranks[None, :])).astype(float)


@dataclass(frozen=True)
class ArrowDiscovery:
    """ArrowFM's predicted distribution over skeletons and Plackett–Luce orders, kept for the whole run."""

    probabilities: np.ndarray
    scores: np.ndarray

    def __post_init__(self):
        p = np.asarray(self.probabilities, dtype=float)
        scores = np.asarray(self.scores, dtype=float).reshape(-1)
        if p.shape != (scores.size, scores.size) or scores.size < 2:
            raise ValueError("ArrowFM returned invalid parameter dimensions")
        if not np.isfinite(p).all() or not np.isfinite(scores).all():
            raise ValueError("ArrowFM returned non-finite parameters")
        if np.any((p < 0) | (p > 1)) or not np.allclose(p, p.T, atol=1e-7):
            raise ValueError("ArrowFM skeleton probabilities must be symmetric probabilities")
        p = np.clip((p + p.T) / 2, PROBABILITY_EPSILON, 1 - PROBABILITY_EPSILON)
        np.fill_diagonal(p, 0)
        scores = scores - scores.max()
        p.setflags(write=False)
        scores.setflags(write=False)
        object.__setattr__(self, "probabilities", p)
        object.__setattr__(self, "scores", scores)

    def sample(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        order = np.argsort(-(self.scores + rng.gumbel(size=len(self.scores))))
        upper = np.triu(rng.random(self.probabilities.shape) < self.probabilities, 1)
        return orient_skeleton(upper | upper.T, order), order

    def log_prob(self, W: np.ndarray, order: np.ndarray) -> float:
        skeleton = (W != 0) | (W.T != 0)
        if not np.array_equal(W, orient_skeleton(skeleton, order)):
            return -np.inf
        upper = np.triu_indices(len(order), 1)
        p = self.probabilities[upper]
        log_skeleton = np.where(skeleton[upper], np.log(p), np.log1p(-p)).sum()
        scores = self.scores[order]
        log_order = np.sum(scores - np.logaddexp.accumulate(scores[::-1])[::-1])
        return float(log_skeleton + log_order)


@dataclass(frozen=True)
class ArrowFmDiscoveryResult:
    particles: list[np.ndarray]
    orders: list[np.ndarray]
    discovery: ArrowDiscovery


def _load_predictor(device: str | None):
    try:
        import torch
        from arrowfm import ArrowPredictor
    except ImportError as exc:
        raise ValueError(_ARROWFM_INSTALL_HINT) from exc
    try:
        options = {"device": device} if device else {}
        predictor = ArrowPredictor(revision=ARROWFM_WEIGHTS_REVISION, **options)
    except Exception as exc:
        raise ValueError(
            f"Failed to initialize ArrowFM (weights are fetched from Hugging Face at runtime; "
            f"check network access): {exc}"
        ) from exc
    return torch, predictor


def predict_arrow_parameters(X: np.ndarray, device: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The only ArrowFM model call: raw skeleton probabilities and Plackett–Luce order scores."""
    if X.ndim != 2 or not all(X.shape):
        raise ValueError("X must be a non-empty 2D array")
    torch, predictor = _load_predictor(device)
    try:
        x = torch.from_numpy(X.astype(np.float32))
        _p_hat, (a, s) = predictor.predict_parameters(x)
        p_hat = a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a)
        scores = s.detach().cpu().numpy() if hasattr(s, "detach") else np.asarray(s)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"ArrowFM prediction failed: {exc}") from exc
    return p_hat, scores


def sample_arrowfm_particles(discovery: ArrowDiscovery, S: int, seed: int) -> ArrowFmDiscoveryResult:
    """Draw S particles and their latent orders from ArrowFM's predicted distribution."""
    if S < 1:
        raise ValueError("S must be at least 1")
    rng = np.random.default_rng(seed)
    samples = [discovery.sample(rng) for _ in range(S)]
    return ArrowFmDiscoveryResult(
        particles=[W for W, _ in samples], orders=[order for _, order in samples],
        discovery=discovery,
    )


def make_q0_particles_arrowfm(X: np.ndarray, S: int, seed: int, device: str | None = None) -> ArrowFmDiscoveryResult:
    """Call ArrowFM once, then keep its distribution and every sampled latent order.

    The same clipped probabilities govern initialization and all later moves.
    """
    if S < 1:
        raise ValueError("S must be at least 1")
    discovery = ArrowDiscovery(*predict_arrow_parameters(X, device))
    return sample_arrowfm_particles(discovery, S, seed)
