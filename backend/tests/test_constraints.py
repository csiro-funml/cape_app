"""Hard constraints: exact targets, corrected initialization, replay and API guards."""
from dataclasses import replace
from itertools import combinations
from unittest import mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from demo_app_backend import constraints as constraint_module, main
from demo_app_backend.arrowfm_prior import ArrowDiscovery
from demo_app_backend.cape.dag_ops import is_acyclic
from demo_app_backend.config import DemoConfig
from demo_app_backend.constraints import (
    arrow_order_proposal, conditioned_particles, constraint_mask, forced_skeleton,
)
from demo_app_backend.csv_upload import load_csv_dataset
from demo_app_backend.exploration import arrow_block_distribution, fresh_log_acceptance
from demo_app_backend.session import CapeDemoSession
from test_feedback import DATA, arrow_session, enumerated_reference, submit


def hard(session, **kwargs):
    return submit(session, mode="hard", **kwargs)


def remove(session, **kwargs):
    return submit(session, answer=None, mode="hard", action="remove", **kwargs)


def assert_valid(session):
    assert constraint_mask(session.posterior.particles, session._constraints()).all()
    assert all(is_acyclic(W) for W in session.posterior.particles)
    assert np.isfinite(session.posterior.weights).all()
    assert np.isclose(session.posterior.weights.sum(), 1)


def test_hard_requirement_recovers_empty_pool_even_with_exploration_disabled(arrow_session):
    s = arrow_session
    s.config = replace(s.config, rejuvenate_steps=0)
    # Hard evidence is an indicator; it must not also multiply a soft likelihood.
    with mock.patch("demo_app_backend.cape.particle_posterior.ParticlePosterior.reweight",
                    side_effect=AssertionError("hard evidence passed to soft likelihood")):
        state = hard(s)
    assert_valid(s)
    assert all(W[0, 1] == 1 and W[1, 0] == 0 for W in s.posterior.particles)
    assert state["inference"]["support_before"]["particles"] == 0
    assert state["inference"]["constraint_proposals"] == s.config.particles
    assert len(state["hard_constraints"]) == 1
    assert state["hard_constraints"][0]["mode"] == "hard"
    assert state["manual_count"] == 1 and state["guided_round"] == 0
    assert s.discovery_calls == [17]


@pytest.mark.parametrize("answer", [0, 1, 2, 3, 4])
def test_each_constraint_survives_soft_feedback_resampling_and_exploration(arrow_session, answer):
    s = arrow_session
    s.config = replace(s.config, ess_threshold=1, rejuvenate_steps=2)
    hard(s, answer=answer)
    submit(s, source="b", target="c", answer=0)
    submit(s, source="a", target="c", answer=1)
    assert_valid(s)
    assert s._constraints() == [(0, 1, answer)]


def test_single_direction_exclusion_leaves_reverse_possible(arrow_session):
    s = arrow_session
    hard(s, answer=3)
    assert all(W[0, 1] == 0 for W in s.posterior.particles)
    assert any(W[1, 0] != 0 for W in s.posterior.particles)
    # Reversing the selection must normalize the exclusion, not the allowed edge.
    state = hard(s, source="b", target="a", answer=4)
    assert not state["feedback_result"]["changed"]
    assert s.manual_count == 1


def test_cycle_conflict_is_transactional_and_identifies_cycle(arrow_session):
    s = arrow_session
    hard(s)
    hard(s, source="b", target="c")
    before, rng = s.state(), s.rng.bit_generator.state
    with pytest.raises(ValueError, match="directed cycle: .*a.*b.*c"):
        hard(s, source="c", target="a")
    assert s.state() == before
    assert s.rng.bit_generator.state == rng
    assert_valid(s)


def test_constraint_revision_matches_current_evidence_replay(arrow_session):
    revised = arrow_session
    reference = CapeDemoSession(revised.config, revised.bundle)
    hard(revised, answer=0)
    submit(revised, source="b", target="c", answer=2)
    revised.answer(-1)
    hard(revised, answer=1)
    hard(reference, answer=1)
    submit(reference, source="b", target="c", answer=2)
    np.testing.assert_array_equal(revised.posterior.particles, reference.posterior.particles)
    np.testing.assert_array_equal(revised.posterior.weights, reference.posterior.weights)
    np.testing.assert_array_equal(revised.orders, reference.orders)
    assert revised.rng.bit_generator.state == reference.rng.bit_generator.state
    assert_valid(revised)


def test_mode_change_and_removal_restore_current_evidence_only(arrow_session):
    s = arrow_session
    reference = CapeDemoSession(s.config, s.bundle)
    hard(s)
    submit(s, answer=2)  # Explicitly change the earlier hard answer to soft.
    submit(reference, answer=2)
    assert not s.state()["hard_constraints"]
    np.testing.assert_array_equal(s.posterior.particles, reference.posterior.particles)
    np.testing.assert_array_equal(s.posterior.weights, reference.posterior.weights)
    hard(s, answer=2)
    state = remove(s)
    assert state["feedback_result"]["action"] == "remove"
    assert state["history"][-1]["supersedes"] == 3
    assert not state["active_feedback"] and not state["hard_constraints"]
    np.testing.assert_array_equal(s.posterior.particles, s._initial_particles)
    np.testing.assert_array_equal(s.orders, s._initial_orders)
    assert (0, 1) not in s.asked
    assert not remove(s)["feedback_result"]["changed"]
    assert s.manual_count == 4


def test_failed_constraint_initialization_and_removal_roll_back(arrow_session):
    s = arrow_session
    hard(s)
    before = s.state()
    with mock.patch("demo_app_backend.session.conditioned_particles", side_effect=ValueError("failed")):
        with pytest.raises(ValueError, match="failed"):
            hard(s, answer=1)
    assert s.state() == before
    submit(s, source="b", target="c")
    before = s.state()
    with mock.patch("demo_app_backend.session.explore", side_effect=ValueError("failed")):
        with pytest.raises(ValueError, match="failed"):
            remove(s)
    assert s.state() == before


def test_constraint_budget_removal_and_scheduling(arrow_session):
    s = CapeDemoSession(replace(arrow_session.config, budget=2), arrow_session.bundle)
    q = s.current_query
    hard(s, source=q["source"], target=q["target"])
    assert s.guided_round == 0 and s.manual_count == 1
    assert s.current_query["i"] != q["i"] or s.current_query["j"] != q["j"]
    s.answer(-1)
    s.answer(-1)
    remove(s, source=q["source"], target=q["target"])
    assert s.current_query is None and s.guided_round == 2
    assert s.manual_count == 2


def test_constraints_api_guards_modes_and_removal(arrow_session, monkeypatch):
    s = arrow_session
    monkeypatch.setattr(main, "session", s)
    client = TestClient(main.create_app())
    client.headers[main.backend_config.password_header] = main.DEMO_PASSWORD
    payload = dict(source="a", target="b", answer=3, mode="hard",
                   run_id=s.run_id, revision=s.revision, request_id="hard-1")
    assert client.post("/api/feedback", json={**payload, "mode": "soft"}).status_code == 400
    assert client.post("/api/feedback", json={**payload, "answer": None}).status_code == 400
    assert client.post("/api/feedback", json={**payload, "action": "remove"}).status_code == 400
    assert client.post("/api/feedback", json=payload).status_code == 200
    assert client.post("/api/feedback", json=payload).json()["manual_count"] == 1
    assert client.post("/api/feedback", json={**payload, "mode": "soft"}).status_code == 400
    payload.update(action="remove", answer=None, revision=s.revision, request_id="remove-1")
    assert client.post("/api/feedback", json={**payload, "revision": 0}).status_code == 409
    response = client.post("/api/feedback", json=payload)
    assert response.status_code == 200 and not response.json()["hard_constraints"]
    assert client.post("/api/feedback", json=payload).json()["manual_count"] == 2
    assert client.post("/api/feedback", json={**payload, "run_id": "old"}).status_code == 409


def test_bootstrap_conditioning_and_known_unsupported_requirement():
    bundle = load_csv_dataset(DATA, "data.csv")
    s = CapeDemoSession(DemoConfig(particles=6, max_parents=1, rejuvenate_steps=1), bundle)
    state = hard(s)
    assert_valid(s)
    assert state["inference"]["constraint_sampler"] == "bootstrap_rejection"
    s = CapeDemoSession(DemoConfig(particles=6, max_parents=0), bundle)
    before = s.state()
    with pytest.raises(ValueError, match="maximum parents"):
        hard(s)
    assert s.state() == before
    assert hard(s, answer=2)["hard_constraints"]


def test_bootstrap_sampling_limit_is_not_reported_as_impossibility(monkeypatch):
    s = CapeDemoSession(DemoConfig(particles=4, max_parents=1), load_csv_dataset(DATA, "data.csv"))
    before = s.state()
    monkeypatch.setattr(constraint_module, "BOOTSTRAP_CONSTRAINT_MAX_PROPOSALS", 3)
    with mock.patch.object(type(s.discovery), "sample", return_value=(np.zeros((3, 3)), None)):
        with pytest.raises(ValueError, match="sampling limit does not prove"):
            hard(s)
    assert s.state() == before


def test_constrained_kernels_preserve_exact_joint_posterior():
    discovery, config, history, likelihood, states, lookup, prior, target = enumerated_reference()
    constraints = [(0, 1, 0), (1, 2, 4)]
    allowed = constraint_mask([W for W, _ in states], constraints)
    target = target * allowed
    target /= target.sum()
    matrices = []
    for pair in combinations(range(3), 2):
        transition = np.eye(len(states))
        for row, (W, order) in enumerate(states):
            if not allowed[row]:
                continue
            transition[row] = 0
            candidates, probabilities = arrow_block_distribution(discovery, W, order, pair, likelihood, constraints)
            for (graph, ordering), probability in zip(candidates, probabilities):
                transition[row, lookup[(graph.tobytes(), ordering.tobytes())]] += probability
        np.testing.assert_allclose(transition.sum(axis=1), 1, atol=1e-14)
        np.testing.assert_allclose(target @ transition, target, atol=1e-14)
        matrices.append(transition)
    fresh = np.eye(len(states))
    for row, (W, _) in enumerate(states):
        if not allowed[row]:
            continue
        fresh[row] = 0
        for col, (candidate, _) in enumerate(states):
            acceptance = np.exp(fresh_log_acceptance(W, candidate, likelihood, constraints))
            fresh[row, col] += prior[col] * acceptance
            fresh[row, row] += prior[col] * (1 - acceptance)
    np.testing.assert_allclose(target @ fresh, target, atol=1e-14)
    combined = matrices[0] @ np.mean(matrices, axis=0) @ (.9 * np.eye(len(states)) + .1 * fresh)
    np.testing.assert_allclose(target @ combined, target, atol=1e-14)
    assert np.all(combined[allowed][:, ~allowed] == 0)


def test_arrow_constraint_proposal_importance_ratio_and_sampled_marginals():
    discovery, _, _, _, states, _, _, _ = enumerated_reference()
    discovery = ArrowDiscovery(discovery.probabilities, np.array([2., -1., .7]))
    constraints = [(0, 2, 0), (0, 1, 3)]
    graphs = np.array([W for W, _ in states])
    prior = np.exp([discovery.log_prob(W, order) for W, order in states])
    allowed = constraint_mask(graphs, constraints)
    target = prior * allowed
    target /= target.sum()
    # Independently enumerate the proposal density: restricted sequential order,
    # then the exact conditional skeleton distribution for that particular order.
    for index, (W, order) in enumerate(states):
        if not allowed[index]:
            continue
        remaining, placed, q_order = set(range(3)), set(), 1.
        for node in order:
            available = [v for v in remaining if v != 2 or 0 in placed]
            q_order *= np.exp(discovery.scores[node]) / np.exp(discovery.scores[available]).sum()
            remaining.remove(node)
            placed.add(node)
        same_order = np.array([np.array_equal(order, other) for _, other in states])
        q_skeleton = prior[index] / prior[same_order & allowed].sum()
        _, log_ratio = arrow_order_proposal(discovery, constraints, order=order)
        for i, j, present in forced_skeleton(order, constraints):
            p = discovery.probabilities[i, j]
            log_ratio += np.log(p if present else 1 - p)
        np.testing.assert_allclose(q_order * q_skeleton * np.exp(log_ratio), prior[index], rtol=1e-13)
    sampled, orders, weights, _ = conditioned_particles(discovery, constraints, 12000, np.random.default_rng(823))
    assert constraint_mask(sampled, constraints).all()
    exact = np.einsum("s,sij->ij", target, graphs)
    estimate = np.einsum("s,sij->ij", weights, np.array(sampled))
    np.testing.assert_allclose(estimate, exact, atol=.025)


def test_required_edge_with_tiny_arrow_probability_has_finite_weights(arrow_session):
    s = arrow_session
    s.discovery = ArrowDiscovery(np.full((3, 3), 1e-12), np.array([10., 0., -10.]))
    state = hard(s, answer=1)
    assert_valid(s)
    assert state["marginals"][1][0] == pytest.approx(1)
    assert state["inference"]["constraint_proposals"] == s.config.particles


def test_cycle_api_returns_run_scoped_path_without_committing(arrow_session, monkeypatch):
    s = arrow_session
    hard(s, source="a", target="b")
    hard(s, source="b", target="c")
    before = s.state()
    rng_before = s.rng.bit_generator.state
    monkeypatch.setattr(main, "session", s)
    client = TestClient(main.create_app())
    client.headers[main.backend_config.password_header] = main.DEMO_PASSWORD
    response = client.post("/api/feedback", json={
        "source": "c", "target": "a", "answer": 0, "mode": "hard",
        "run_id": s.run_id, "revision": s.revision, "request_id": "cycle-path",
    })
    assert response.status_code == 400
    payload = response.json()
    assert "directed cycle" in payload["detail"]
    assert payload["conflict"] == {
        "path": ["a", "b", "c", "a"], "run_id": s.run_id, "revision": s.revision,
    }
    assert s.state() == before
    assert s.rng.bit_generator.state == rng_before
    # Guard failures must not return a path for a different run or evidence revision.
    stale = client.post("/api/feedback", json={
        "source": "c", "target": "a", "answer": 0, "mode": "hard",
        "run_id": s.run_id, "revision": s.revision - 1, "request_id": "old-cycle-path",
    })
    assert stale.status_code == 409 and "conflict" not in stale.json()


def test_cycle_path_keeps_original_identifiers_without_parsing_display_text():
    names = ["exposure → wave 1", "Outcome & follow-up", "測定"]
    with pytest.raises(constraint_module.ConstraintConflictError) as raised:
        constraint_module.validate_constraints([(0, 1, 0), (1, 2, 0), (0, 2, 1)], names)
    assert raised.value.path == [*names, names[0]]
