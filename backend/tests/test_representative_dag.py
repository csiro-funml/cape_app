from copy import deepcopy
from itertools import product

import numpy as np
import pytest
from fastapi.testclient import TestClient

from demo_app_backend import main
from demo_app_backend.cape.dag_ops import is_acyclic
from demo_app_backend.cape.particle_posterior import ParticlePosterior
from demo_app_backend.constraints import constraint_mask
from demo_app_backend.representative_dag import posterior_medoid
from demo_app_backend.session import StaleFeedbackError
from test_feedback import arrow_session, submit


def graph(*edges, d=3):
    result = np.zeros((d, d))
    for i, j in edges:
        result[i, j] = 1
    return result


def test_medoid_matches_brute_force_weighted_disagreement_for_all_three_node_dags():
    edges = [(i, j) for i in range(3) for j in range(3) if i != j]
    graphs = [graph(*(edge for edge, include in zip(edges, bits) if include))
              for bits in product([0, 1], repeat=len(edges))]
    graphs = np.asarray([g for g in graphs if is_acyclic(g)])
    assert len(graphs) == 25
    rng = np.random.default_rng(19)
    for _ in range(5):
        weights = rng.random(len(graphs))
        weights /= weights.sum()
        losses = np.array([sum(w * np.count_nonzero(a != b) for w, b in zip(weights, graphs)) for a in graphs])
        selected, marginals, info = posterior_medoid(graphs, weights)
        index = next(i for i, g in enumerate(graphs) if np.array_equal(g, selected))
        assert losses[index] == pytest.approx(losses.min(), abs=1e-12)
        assert info["expected_edge_disagreement"] == pytest.approx(losses[index])
        np.testing.assert_allclose(marginals, np.einsum("s,sij->ij", weights, graphs))


def test_duplicate_mass_counts_and_highest_particle_weight_is_not_the_rule():
    graphs = [graph(), graph((0, 1)), graph((0, 1))]
    weights = [.4, .3, .3]
    selected, _, info = posterior_medoid(graphs, weights)
    np.testing.assert_array_equal(selected, graphs[1])
    assert info["selected_graph_posterior_mass"] == pytest.approx(.6)
    # A uniformly weighted, resampled representation has the same decision.
    resampled = [graph()] * 4 + [graph((0, 1))] * 6
    np.testing.assert_array_equal(posterior_medoid(resampled, np.ones(10))[0], selected)


def test_ties_are_deterministic_and_selection_stays_acyclic_when_marginals_cycle():
    graphs = [graph((0, 1), (1, 2)), graph((1, 2), (2, 0)), graph((2, 0), (0, 1))]
    selected, marginals, info = posterior_medoid(graphs, [1, 1, 1])
    assert not is_acyclic(marginals > .5)
    assert is_acyclic(selected)
    np.testing.assert_array_equal(posterior_medoid(graphs[::-1], [1, 1, 1])[0], selected)
    assert info["expected_edge_disagreement"] == pytest.approx(4 / 3)


def test_zero_weight_candidates_are_excluded_even_if_they_would_have_lower_loss():
    graphs = [graph((0, 1), extra, d=4) for extra in [(1, 2), (2, 3), (0, 3)]]
    graphs.append(graph((0, 1), d=4))
    selected, _, _ = posterior_medoid(graphs, [1, 1, 1, 0])
    assert selected.sum() == 2


def test_structural_selection_ignores_coefficients_and_keeps_empty_graphs():
    weighted = graph((0, 1)) * -8
    selected, _, _ = posterior_medoid([weighted, weighted * .01], [1, 2])
    np.testing.assert_array_equal(selected, graph((0, 1)))
    np.testing.assert_array_equal(weighted, graph((0, 1)) * -8)
    empty, _, _ = posterior_medoid([graph()], [1])
    assert empty.shape == (3, 3) and not empty.any()


def test_concentrated_posterior_probabilities_stay_bounded_after_weight_summation():
    selected, marginals, info = posterior_medoid([graph((0, 1))] * 500, np.ones(500))
    assert selected[0, 1] == 1
    assert ((marginals >= 0) & (marginals <= 1)).all()
    assert info["expected_edge_disagreement"] >= 0
    assert 0 <= info["selected_graph_posterior_mass"] <= 1


@pytest.mark.parametrize("weights", [[0, 0], [-1, 2], [np.nan, 1], [1]])
def test_invalid_weights_are_rejected(weights):
    with pytest.raises(ValueError):
        posterior_medoid([graph(), graph((0, 1))], weights)


def test_selected_cycle_is_rejected():
    with pytest.raises(ValueError, match="not acyclic"):
        posterior_medoid([graph((0, 1), (1, 0))], [1])


@pytest.mark.parametrize("answer", [0, 1, 2, 3, 4])
def test_export_obeys_each_hard_constraint_and_is_read_only(arrow_session, answer):
    s = arrow_session
    submit(s, answer=answer, mode="hard")
    state, inference_rng = s.state(), deepcopy(s.rng.bit_generator.state)
    particles, weights, orders = np.array(s.posterior.particles), s.posterior.weights.copy(), np.array(s.orders)
    result = s.export_representative_dag(s.run_id, s.revision)
    selected = np.array(result["graph"]["adjacency"])
    assert is_acyclic(selected) and constraint_mask(selected, s._constraints())
    assert any(np.array_equal(selected, np.abs(g) > 1e-12) for g in particles)
    assert result["graph"]["node_order"] == s.bundle.var_names
    assert len(result["graph"]["nodes"]) == 3
    assert result["active_reviews"][0]["answer"] == answer
    assert result["graph"]["display_filtered"] is False
    for edge in result["graph"]["edges"]:
        i, j = s.bundle.var_names.index(edge["source"]), s.bundle.var_names.index(edge["target"])
        assert edge["posterior_probability"] == pytest.approx(state["marginals"][i][j])
    assert s.state() == state
    assert s.rng.bit_generator.state == inference_rng
    np.testing.assert_array_equal(s.posterior.particles, particles)
    np.testing.assert_array_equal(s.posterior.weights, weights)
    np.testing.assert_array_equal(s.orders, orders)
    assert s.discovery_calls == [17]


def test_export_uses_current_particles_and_revision_guards(arrow_session):
    s = arrow_session
    first = s.export_representative_dag(s.run_id, s.revision)
    assert first["graph"]["edges"] == []
    assert len(first["graph"]["adjacency"]) == 3
    submit(s, answer=0, mode="hard")
    current = s.export_representative_dag(s.run_id, s.revision)
    assert current["graph"]["adjacency"][0][1] == 1
    submit(s, answer=1, mode="hard")
    revised = s.export_representative_dag(s.run_id, s.revision)
    assert revised["graph"]["adjacency"][1][0] == 1
    assert revised["graph"]["adjacency"][0][1] == 0
    for run_id, revision in [(s.run_id, first["revision"]), ("old-run", s.revision)]:
        with pytest.raises(StaleFeedbackError):
            s.export_representative_dag(run_id, revision)


def test_export_fails_if_selected_graph_breaks_constraints(arrow_session):
    s = arrow_session
    submit(s, answer=0, mode="hard")
    s.posterior = ParticlePosterior([graph()])
    with pytest.raises(ValueError, match="violates an active constraint"):
        s.export_representative_dag(s.run_id, s.revision)


def test_export_api_authentication_staleness_and_serialization(arrow_session, monkeypatch):
    s = arrow_session
    monkeypatch.setattr(main, "session", s)
    with TestClient(main.create_app()) as client:
        url = "/api/export/representative-dag"
        params = {"run_id": s.run_id, "revision": s.revision}
        assert client.get(url, params=params).status_code == 401
        client.headers[main.backend_config.password_header] = main.DEMO_PASSWORD
        assert client.get(url).status_code == 422
        assert client.get(url, params={**params, "revision": -1}).status_code == 422
        response = client.get(url, params=params)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        result = response.json()
        assert result["kind"] == "cape_representative_dag"
        assert result["selection"]["method"] == "weighted_posterior_medoid"
        assert "history" not in result
        submit(s, mode="hard")
        assert client.get(url, params=params).status_code == 409
        assert client.get(url, params={**params, "run_id": "old", "revision": s.revision}).status_code == 409
