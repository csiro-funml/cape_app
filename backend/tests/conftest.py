"""Replace ArrowFM's neural network with a fast stand-in, so tests run offline in seconds.

The stand-in still goes through the real adapter in arrowfm_prior.py. Tests marked `real_arrowfm` use the model.
"""
import types

import numpy as np
import pytest

from cape_wellbeing import arrowfm_prior


class CorrelationPredictor:
    """Link probabilities from absolute correlations; the order follows the columns."""

    def predict_parameters(self, X):
        d = X.shape[1]
        probabilities = np.clip(np.abs(np.corrcoef(X, rowvar=False)), 0.02, 0.98)
        np.fill_diagonal(probabilities, 0)
        return None, (probabilities, np.linspace(1, -1, d))


@pytest.fixture(autouse=True)
def fast_arrowfm(request, monkeypatch):
    if request.node.get_closest_marker("real_arrowfm"):
        return
    fake_torch = types.SimpleNamespace(from_numpy=lambda array: array)
    monkeypatch.setattr(arrowfm_prior, "_load_predictor", lambda device: (fake_torch, CorrelationPredictor()))
