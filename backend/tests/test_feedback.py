"""Unsolicited evidence, replay, transactions, and exact exploration references."""
from dataclasses import replace
from itertools import combinations, permutations, product
from unittest import mock
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from cape_app import main, session as session_module
from cape_app.arrowfm_prior import ArrowDiscovery, ArrowFmDiscoveryResult, orient_skeleton
from cape_app.cape.dag_ops import is_acyclic
from cape_app.cape.likelihood import EPSILON, WEIGHT_SCALE, answer_log_probabilities
from cape_app.cape.particle_posterior import ParticlePosterior
from cape_app.config import SessionConfig, load_backend_config
from cape_app.csv_upload import load_csv_dataset
from cape_app.exploration import (
    LINKED, ExpertHistoryLikelihood, arrow_block_distribution, explore, fresh_log_acceptance,
)
from cape_app.session import CapeSession, StaleFeedbackError


DATA = b"a,b,c\n1,3,4\n2,1,2\n3,5,7\n4,2,3\n5,6,9\n"


@pytest.fixture
def arrow_session(monkeypatch):
    return make_arrow_session(monkeypatch, SessionConfig(particles=40, rejuvenate_steps=1,
                                                         beta_edge=2, beta_dir=2, ess_threshold=0, budget=1, seed=17))


def make_arrow_session(monkeypatch, config):
    calls = []

    def discover(X, S, seed, **kwargs):
        calls.append(seed)
        # Start with no represented edges, despite positive prior probability.
        discovery = ArrowDiscovery(np.full((3, 3), .2), np.array([.4, -.3, .1]))
        return ArrowFmDiscoveryResult(
            particles=[np.zeros((3, 3)) for _ in range(S)],
            orders=[np.arange(3) for _ in range(S)], discovery=discovery,
        )

    monkeypatch.setattr(session_module, "make_q0_particles_arrowfm", discover)
    session = CapeSession(config, load_csv_dataset(DATA, "feedback.csv"))
    session.discovery_calls = calls
    return session


def submit(session, source="a", target="b", answer=0, **kwargs):
    payload = dict(source=source, target=target, answer=answer,
                   run_id=session.run_id, revision=session.revision, request_id=uuid4().hex)
    payload.update(kwargs)
    return session.feedback(**payload)


def test_recovers_unrepresented_link_with_healthy_ess(arrow_session):
    session = arrow_session
    state = submit(session)
    diagnostic = state["inference"]
    assert diagnostic["support_before"]["particles"] == 0
    # A suggestion is evidence, not certainty: with beta_edge = beta_dir = 2 the expert is right about 88% of
    # the time about the link and 98% about its direction. The exact posterior here is about 0.70.
    assert .5 < diagnostic["support_after"]["probability"] < .99
    assert diagnostic["resamples"] == 0
    assert diagnostic["block_updates"] == 2 * session.config.particles
    assert diagnostic["fresh_proposals"] > 0
    assert state["guided_round"] == 0
    assert state["manual_count"] == 1
    assert state["current_query"]["source"] != "a" or state["current_query"]["target"] != "b"
    assert session.discovery_calls == [17]


def test_with_default_reliability_a_suggestion_is_strong_evidence_and_must_hold_is_certain(monkeypatch):
    defaults = load_backend_config().session
    config = replace(defaults, particles=40, rejuvenate_steps=1, ess_threshold=0, budget=1, seed=17)

    suggested = submit(make_arrow_session(monkeypatch, config))
    assert .5 < suggested["marginals"][0][1] < .99  # Moves the link a long way, but not to certainty.

    required = submit(make_arrow_session(monkeypatch, config), mode="hard")
    assert required["marginals"][0][1] == pytest.approx(1)  # A Must hold rule holds in every graph.


def test_removal_revision_rejects_both_directions(arrow_session):
    session = arrow_session
    submit(session)
    state = submit(session, answer=2)
    assert state["marginals"][0][1] + state["marginals"][1][0] < .1
    assert state["history"][-1]["supersedes"] == 1
    assert len(state["history"]) == 2
    assert len(state["active_feedback"]) == 1
    assert state["active_feedback"][0]["answer"] == 2
    assert state["inference"]["replayed"]
    assert session.discovery_calls == [17]


def test_reversal_and_conflicting_cycle_stay_acyclic(arrow_session):
    session = arrow_session
    submit(session)
    reversed_state = submit(session, source="b", target="a", answer=0)
    assert reversed_state["marginals"][1][0] > .5  # Exact posterior about 0.54; the old direction is gone:
    assert reversed_state["marginals"][0][1] < .05
    assert reversed_state["active_feedback"][0]["answer"] == 1
    submit(session, source="a", target="c")
    submit(session, source="c", target="b")
    assert all(is_acyclic(W) for W in session.posterior.particles)
    assert np.isfinite(session.posterior.weights).all()
    assert np.isclose(session.posterior.weights.sum(), 1)
    assert all(np.isfinite(session.discovery.log_prob(W, order))
               for W, order in zip(session.posterior.particles, session.orders))


def test_revision_matches_replay_of_only_active_evidence(arrow_session):
    revised = arrow_session
    reference = CapeSession(revised.config, revised.bundle)
    submit(revised, answer=2)
    submit(revised, source="b", target="c")
    revised.answer(-1)  # Query/oracle RNG use must not change inference replay.
    submit(revised, answer=0)
    submit(reference, answer=0)
    submit(reference, source="b", target="c")
    np.testing.assert_array_equal(revised.posterior.particles, reference.posterior.particles)
    np.testing.assert_array_equal(revised.posterior.weights, reference.posterior.weights)
    np.testing.assert_array_equal(revised.orders, reference.orders)
    assert revised.rng.bit_generator.state == reference.rng.bit_generator.state
    assert revised.guided_round == 1
    assert revised.manual_count == 3


def test_repeated_answer_is_noop_and_requests_are_idempotent(arrow_session):
    session = arrow_session
    original_revision = session.revision
    request_id = uuid4().hex
    first = submit(session, request_id=request_id)
    state = session.state()
    duplicate = submit(session, revision=original_revision, request_id=request_id)
    assert duplicate["feedback_result"]["duplicate"]
    assert session.state() == state
    same = submit(session, source="b", target="a", answer=1)
    assert same["feedback_result"]["changed"] is False
    assert same["revision"] == first["revision"]
    assert session.state() == state
    with pytest.raises(StaleFeedbackError):
        submit(session, answer=2, request_id=request_id)


def test_failed_revision_preserves_entire_session(arrow_session, monkeypatch):
    session = arrow_session
    submit(session)
    before = session.state()
    weights, graphs, orders = session.posterior.weights.copy(), np.array(session.posterior.particles), np.array(session.orders)
    rng_state = session.rng.bit_generator.state
    request_id = uuid4().hex
    with mock.patch("cape_app.session.explore", side_effect=ValueError("inference failed")):
        with pytest.raises(ValueError, match="inference failed"):
            submit(session, answer=2, request_id=request_id)
    assert session.state() == before
    np.testing.assert_array_equal(session.posterior.weights, weights)
    np.testing.assert_array_equal(session.posterior.particles, graphs)
    np.testing.assert_array_equal(session.orders, orders)
    assert session.rng.bit_generator.state == rng_state
    assert request_id not in session._requests
    assert submit(session, answer=2, request_id=request_id)["feedback_result"]["changed"]


def test_resampling_preserves_latent_orders(arrow_session):
    session = arrow_session
    samples = [session.discovery.sample(session.rng) for _ in range(session.config.particles)]
    session.posterior = ParticlePosterior([W for W, _ in samples])
    session.orders = [order for _, order in samples]
    session.config = replace(session.config, ess_threshold=1, rejuvenate_steps=0)
    state = submit(session)
    assert state["inference"]["resamples"] == 1
    assert all(np.isfinite(session.discovery.log_prob(W, order))
               for W, order in zip(session.posterior.particles, session.orders))


def test_manual_budget_and_skipped_pairs():
    session = CapeSession(SessionConfig(particles=8, budget=1, screen_k=1, rejuvenate_steps=0),
                              load_csv_dataset(DATA, "data.csv"))
    query = session.current_query.copy()
    state = session.answer(-1)
    assert state["guided_round"] == 1 and state["current_query"] is None
    state = submit(session, source=query["source"], target=query["target"])
    assert state["guided_round"] == 1 and state["manual_count"] == 1
    assert state["current_query"] is None
    assert len(state["active_feedback"]) == 1


def test_manual_displaces_query_and_next_questions_use_remaining_pairs():
    session = CapeSession(SessionConfig(particles=8, budget=10, screen_k=1, rejuvenate_steps=0),
                              load_csv_dataset(DATA, "data.csv"))
    original = session.current_query.copy()
    submit(session, source=original["source"], target=original["target"])
    assert session.guided_round == 0
    seen = {tuple(sorted((original["i"], original["j"])))}
    for _ in range(2):
        q = session.current_query
        assert q is not None
        pair = tuple(sorted((q["i"], q["j"])))
        assert pair not in seen
        seen.add(pair)
        session.answer(-1)
    assert session.current_query is None
    assert session.guided_round == 2


def test_api_guards_validation_metadata_and_retry(arrow_session, monkeypatch):
    monkeypatch.setattr(main, "session", arrow_session)
    with TestClient(main.create_app()) as client:
        payload = dict(source="a", target="b", answer=0, run_id=arrow_session.run_id,
                       revision=0, request_id="manual-1")
        assert client.post("/api/feedback", json=payload).status_code == 401
        client.headers[main.backend_config.password_header] = main.APP_PASSWORD
        for change in ({"source": "missing"}, {"target": "a"}):
            assert client.post("/api/feedback", json={**payload, **change}).status_code == 400
        assert client.post("/api/feedback", json={**payload, "answer": -1}).status_code == 422
        assert client.post("/api/feedback", json={**payload, "run_id": "old"}).status_code == 409
        first = client.post("/api/feedback", json=payload)
        assert first.status_code == 200
        assert client.post("/api/feedback", json=payload).json()["manual_count"] == 1
        assert client.post("/api/feedback", json={**payload, "answer": 2}).status_code == 409
        assert client.post("/api/answer", json={"answer": 0, "revision": 0}).status_code == 409
        assert client.post("/api/answer", json={"answer": -1}).status_code == 200  # legacy clients
        response = client.post("/api/feedback", json={**payload, "answer": 2, "revision": 2, "request_id": "revise"})
        assert response.status_code == 200
        assert response.json()["guided_round"] == 1
        assert response.json()["active_feedback"][0]["source"] == "a"


def test_guided_idempotency_does_not_answer_next_pair(arrow_session):
    session = arrow_session
    payload = dict(answer=-1, run_id=session.run_id, revision=0, request_id="skip")
    first = session.answer(**payload)
    repeated = session.answer(**payload)
    assert first["guided_round"] == repeated["guided_round"] == 1
    assert len(session.history) == 1


def test_unrepresented_feedback_is_reported_honestly(arrow_session):
    # Without exploration nothing can add the link the expert asserts, and the state says so.
    session = arrow_session
    session.config = replace(session.config, rejuvenate_steps=0)
    state = submit(session)
    assert state["inference"]["unrepresented"]
    assert state["marginals"][0][1] == 0
    assert state["active_feedback"][0]["answer"] == 0


def test_likelihood_extremes_and_zero_support_do_not_reset_weights():
    graphs = np.array([np.zeros((3, 3)), np.zeros((3, 3))])
    graphs[1, 1, 2] = 1
    logs = answer_log_probabilities(graphs, 0, 1, 100, 100)
    assert np.isfinite(logs).all()
    np.testing.assert_allclose(np.exp(logs).sum(axis=-1), 1)
    posterior = ParticlePosterior(list(graphs), weights=np.array([.8, .2]))
    posterior.reweight(logs[:, 0])  # Neither graph has the link, so both explain the answer equally badly.
    np.testing.assert_allclose(posterior.weights, [.8, .2])


def enumerated_reference():
    pairs = list(combinations(range(3), 2))
    discovery = ArrowDiscovery(np.array([[0, .15, .4], [.15, 0, .35], [.4, .35, 0]]), np.array([.4, -.3, .1]))
    config = SessionConfig(beta_edge=.15, beta_dir=.2, rejuvenate_steps=1, particles=1)
    history = [(0, 1, 0), (1, 2, 2)]
    likelihood = ExpertHistoryLikelihood(history, config)
    states = []
    for bits in product((0, 1), repeat=3):
        skeleton = np.zeros((3, 3), dtype=bool)
        for (i, j), bit in zip(pairs, bits):
            skeleton[i, j] = skeleton[j, i] = bit
        for order in permutations(range(3)):
            states.append((orient_skeleton(skeleton, np.array(order)), np.array(order)))
    lookup = {(W.tobytes(), order.tobytes()): index for index, (W, order) in enumerate(states)}
    prior = np.exp([discovery.log_prob(W, order) for W, order in states])
    log_target = np.log(prior) + likelihood(np.array([W for W, _ in states]))
    target = np.exp(log_target - np.logaddexp.reduce(log_target))
    return discovery, config, history, likelihood, states, lookup, prior, target


def test_exact_three_variable_kernels_and_combination_preserve_target():
    discovery, config, history, likelihood, states, lookup, prior, target = enumerated_reference()
    np.testing.assert_allclose(prior.sum(), 1, atol=1e-14)
    matrices = []
    for pair in combinations(range(3), 2):
        transition = np.zeros((48, 48))
        for row, (W, order) in enumerate(states):
            candidates, p = arrow_block_distribution(discovery, W, order, pair, likelihood)
            for (candidate, candidate_order), probability in zip(candidates, p):
                transition[row, lookup[(candidate.tobytes(), candidate_order.tobytes())]] += probability
        np.testing.assert_allclose(target @ transition, target, atol=1e-14)
        np.testing.assert_allclose(target[:, None] * transition, (target[:, None] * transition).T, atol=1e-14)
        matrices.append(transition)
    fresh = np.zeros((48, 48))
    for row, (W, _) in enumerate(states):
        for col, (candidate, _) in enumerate(states):
            acceptance = np.exp(fresh_log_acceptance(W, candidate, likelihood))
            fresh[row, col] += prior[col] * acceptance
            fresh[row, row] += prior[col] * (1 - acceptance)
    np.testing.assert_allclose(target @ fresh, target, atol=1e-14)
    combined = matrices[-1] @ np.mean(matrices, axis=0) @ (.9 * np.eye(48) + .1 * fresh)
    np.testing.assert_allclose(combined.sum(axis=1), 1, atol=1e-14)
    np.testing.assert_allclose(target @ combined, target, atol=1e-14)


def test_sampled_marginals_match_enumerated_reference():
    discovery, config, history, likelihood, states, lookup, prior, target = enumerated_reference()
    rng = np.random.default_rng(211)
    W, order = discovery.sample(rng)
    posterior, orders = ParticlePosterior([W]), [order]
    samples = []
    for iteration in range(6000):
        explore(posterior, orders, discovery, history, config, rng)
        if iteration >= 1000:
            samples.append(posterior.particles[0].copy())
    exact = np.einsum("s,sij->ij", target, np.array([W for W, _ in states]))
    samples = np.asarray(samples)
    # Batch means account for the autocorrelation of the Markov chain. The exact
    # transition test above separately detects even tiny stationary-distribution bias.
    batches = samples.reshape(20, 250, 3, 3).mean(axis=1)
    standard_error = batches.std(axis=0, ddof=1) / np.sqrt(len(batches))
    assert np.all(np.abs(samples.mean(axis=0) - exact) < 5 * standard_error + .01)


def test_linked_answer_is_the_link_level_of_the_hierarchical_expert_model():
    config = SessionConfig(beta_edge=3, beta_dir=7)
    graphs = np.zeros((4, 2, 2))
    graphs[1, 0, 1] = graphs[2, 1, 0] = 0.4  # one direction or the other, same strength
    graphs[3, 0, 1] = 0.05  # a weak link
    linked = ExpertHistoryLikelihood([(0, 1, LINKED)], config)(graphs)
    both = answer_log_probabilities(graphs, 0, 1, 3, 7)
    np.testing.assert_allclose(linked, np.logaddexp(both[:, 0], both[:, 1]))
    score = np.maximum(np.log(EPSILON + np.abs(graphs[:, 0, 1]) / WEIGHT_SCALE),
                       np.log(EPSILON + np.abs(graphs[:, 1, 0]) / WEIGHT_SCALE))
    np.testing.assert_allclose(linked, -np.logaddexp(0, -3 * score))  # log sigmoid(beta_edge * score)
    assert linked[1] == pytest.approx(linked[2])  # says nothing about direction
    assert linked[1] > linked[3] > linked[0]


def test_linked_answer_raises_link_belief_without_choosing_a_direction(arrow_session):
    query = arrow_session.state()["current_query"]
    before = arrow_session.posterior.edge_marginals()
    state = arrow_session.answer(LINKED)
    after = arrow_session.posterior.edge_marginals()
    i, j = query["i"], query["j"]
    assert state["history"][-1]["answer_label"] == "linked"
    assert state["active_feedback"][0]["answer"] == LINKED
    assert after[i, j] + after[j, i] > before[i, j] + before[j, i]
    assert state["inference"]["support_after"]["probability"] == pytest.approx(after[i, j] + after[j, i])


def test_linked_answer_is_soft_only_and_keeps_its_meaning_when_the_pair_is_reversed(arrow_session, monkeypatch):
    monkeypatch.setattr(main, "session", arrow_session)
    with TestClient(main.create_app()) as client:
        client.headers[main.backend_config.password_header] = main.APP_PASSWORD
        payload = dict(source="b", target="a", answer=LINKED, run_id=arrow_session.run_id,
                       revision=0, request_id="linked")
        hard = client.post("/api/feedback", json={**payload, "mode": "hard", "request_id": "linked-hard"})
        assert hard.status_code == 400
        assert "only be saved as a suggestion" in hard.json()["detail"]
        response = client.post("/api/feedback", json=payload)
        assert response.status_code == 200, response.text
        review = response.json()["active_feedback"][0]
        assert (review["source"], review["target"], review["answer"]) == ("a", "b", LINKED)
