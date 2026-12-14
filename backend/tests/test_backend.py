import threading
from dataclasses import replace
from unittest import mock

import numpy as np
import pytest
from pydantic import ValidationError

import demo_app_backend.session as session_module
from demo_app_backend.cape.dag_ops import is_acyclic
from demo_app_backend.config import load_backend_config, validate_discovery_method
from demo_app_backend.main import DEMO_PASSWORD, ResetRequest, _password_is_valid
from demo_app_backend.session import NO_DATA_MESSAGE, CapeDemoSession, DemoConfig, DiscoveryInProgressError
from sample_data import sample_bundle


BUNDLE = sample_bundle()


def make_session():
    return CapeDemoSession(
        DemoConfig(
            particles=30,
            budget=5,
            screen_k=20,
            seed=321,
            ess_threshold=0.0,
        ),
        BUNDLE,
    )


def test_session_initialization_returns_state_with_query():
    session = make_session()
    state = session.state()

    assert state["run_started"] is True
    assert len(state["nodes"]) == len(BUNDLE.var_names)
    assert len(state["marginals"]) == len(BUNDLE.var_names)
    assert state["dataset"]["id"] == BUNDLE.dataset_id
    assert state["dataset"]["samples"] == BUNDLE.samples
    assert state["dataset"]["variables"] == len(BUNDLE.var_names)
    assert "available_datasets" not in state
    assert state["current_query"] is not None
    assert state["metrics"]["ess"] > 0


def test_without_data_there_is_no_run_until_an_upload_starts_one():
    session = CapeDemoSession(DemoConfig(particles=30, budget=5, screen_k=20, seed=321))
    state = session.state()
    assert state["run_started"] is False and state["dataset"] is None and state["current_query"] is None
    assert set(state) == set(make_session().state())  # The same fields as a running session.
    attempts = [session.reset, lambda: session.reconfigure(session.config), lambda: session.answer(0),
                lambda: session.feedback("x1", "x2", 0, run_id=state["run_id"], revision=0, request_id="r"),
                lambda: session.export_representative_dag(state["run_id"], 0)]
    for attempt in attempts:
        with pytest.raises(ValueError) as error:
            attempt()
        assert str(error.value) == NO_DATA_MESSAGE
    assert session.state() == state

    assert session.reset(bundle=BUNDLE)["run_started"] is True
    assert session.reset()["run_started"] is True  # A plain reset keeps the data.
    assert session.reconfigure(session.config)["dataset"]["id"] == BUNDLE.dataset_id


def test_answers_update_logs_for_all_labels():
    for label in (0, 1, 2):
        session = make_session()
        before = np.asarray(session.posterior.weights).copy()
        state = session.answer(label)

        assert state["round"] == 1
        assert state["history"][0]["answer"] == label
        assert not np.allclose(before, session.posterior.weights)


def test_graph_dimensions_are_fixed_constants():
    from demo_app_backend.layout import GRAPH_HEIGHT, GRAPH_WIDTH

    session = make_session()
    state = session.state()

    assert state["graph"]["width"] == GRAPH_WIDTH
    assert state["graph"]["height"] == GRAPH_HEIGHT


def test_skeleton_graph_spreads_tied_isolated_nodes_across_neighbors():
    # A very sparse marginals matrix (as e.g. ArrowFM can produce) leaves many
    # nodes with zero signal to everyone, tying for "best" fallback neighbor.
    # They must not all collapse onto the same single anchor node.
    from demo_app_backend.layout import EDGE_THRESHOLD, _skeleton_graph

    var_names = ["hub", "a", "b", "c", "d"]
    marginals = np.zeros((5, 5))
    marginals[0, 1] = 0.5  # only "hub" has a real edge (to "a"); b, c, d are isolated

    graph = _skeleton_graph(var_names, marginals, EDGE_THRESHOLD)

    for name in var_names:
        assert graph.degree(name) >= 1

    fallback_targets = {name: next(iter(graph.neighbors(name))) for name in ("b", "c", "d")}
    assert len(set(fallback_targets.values())) > 1, (
        f"tied isolated nodes all collapsed onto the same neighbor: {fallback_targets}"
    )


def test_compute_layout_packs_disconnected_components_into_separate_regions():
    # A single global spring_layout crushes each disconnected component's
    # own few nodes together while spreading the components themselves
    # arbitrarily far apart. Packing each component into its own region
    # should keep same-component nodes closer together than any pair split
    # across components.
    from demo_app_backend.layout import compute_layout

    var_names = ["a1", "a2", "b1", "b2", "c1", "c2", "c3"]
    marginals = np.zeros((7, 7))
    marginals[0, 1] = 0.5  # a1-a2
    marginals[2, 3] = 0.5  # b1-b2
    marginals[4, 5] = 0.5  # c1-c2
    marginals[5, 6] = 0.5  # c2-c3

    layout = compute_layout(var_names, marginals, previous=None, seed=0)

    def dist(n1, n2):
        (x1, y1), (x2, y2) = layout[n1], layout[n2]
        return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5

    within = [dist("a1", "a2"), dist("b1", "b2"), dist("c1", "c2"), dist("c2", "c3")]
    across = [dist("a1", "b1"), dist("a1", "c1"), dist("b1", "c1")]
    assert max(within) < min(across)


def test_layout_fills_the_canvas_and_keeps_labels_apart():
    from itertools import combinations

    from demo_app_backend.layout import GRAPH_HEIGHT, GRAPH_MARGIN, GRAPH_WIDTH, LABEL_CLEARANCE

    layout = make_session().layout
    xs, ys = np.array(list(layout.values())).T
    assert xs.min() >= GRAPH_MARGIN and xs.max() <= GRAPH_WIDTH - GRAPH_MARGIN
    assert ys.min() >= GRAPH_MARGIN and ys.max() <= GRAPH_HEIGHT - GRAPH_MARGIN
    assert np.ptp(xs) > 0.9 * (GRAPH_WIDTH - 2 * GRAPH_MARGIN)
    assert np.ptp(ys) > 0.9 * (GRAPH_HEIGHT - 2 * GRAPH_MARGIN)
    width, height = LABEL_CLEARANCE
    colliding = [(a, b) for a, b in combinations(layout, 2)
                 if abs(layout[a][0] - layout[b][0]) < 0.99 * width and abs(layout[a][1] - layout[b][1]) < 0.99 * height]
    assert colliding == []


def test_answer_relayouts_nodes_from_posterior():
    session = make_session()
    before = {node["name"]: (node["x"], node["y"]) for node in session.state()["nodes"]}

    session.answer(0)
    after = {node["name"]: (node["x"], node["y"]) for node in session.state()["nodes"]}

    assert before.keys() == after.keys()
    assert any(before[name] != after[name] for name in before)


def test_fresh_exploration_runs_after_resampling():
    # Independent proposals need not be accepted when the expert history strongly
    # disagrees. Check that valid exploration is attempted rather than forcing
    # diversity by accepting mutations outside the discovery distribution.
    session = CapeDemoSession(DemoConfig(particles=30, budget=8, screen_k=20, seed=321, ess_threshold=0.99), BUNDLE)

    for _ in range(6):
        if session.state()["current_query"] is None:
            break
        session.answer(0)

    assert sum(entry["inference"]["resamples"] for entry in session.history) > 0
    assert sum(entry["inference"]["fresh_proposals"] for entry in session.history) > 0
    assert np.isfinite(session.posterior.weights).all()
    assert np.isclose(session.posterior.weights.sum(), 1)
    assert all(is_acyclic(W) for W in session.posterior.particles)


def test_skip_does_not_relayout_nodes():
    session = make_session()
    before = {node["name"]: (node["x"], node["y"]) for node in session.state()["nodes"]}

    session.answer(-1)
    after = {node["name"]: (node["x"], node["y"]) for node in session.state()["nodes"]}

    assert before == after


def test_skip_advances_without_reweighting():
    session = make_session()
    before = np.asarray(session.posterior.weights).copy()
    state = session.answer(-1)

    assert state["round"] == 1
    assert state["history"][0]["skipped"] is True
    np.testing.assert_allclose(before, session.posterior.weights)


def test_reset_restores_round_zero_on_the_same_data():
    session = make_session()
    session.answer(2)
    state = session.reset()

    assert state["dataset"]["id"] == BUNDLE.dataset_id
    assert state["round"] == 0
    assert state["history"] == []
    assert state["current_query"] is not None


def test_no_duplicate_unordered_pairs_before_exhaustion():
    session = make_session()
    seen = set()

    for _ in range(5):
        query = session.state()["current_query"]
        assert query is not None
        key = tuple(sorted((query["i"], query["j"])))
        assert key not in seen
        seen.add(key)
        session.answer(-1)


def test_discovery_reports_progress_without_blocking_state_or_a_second_run():
    session = make_session()
    old_run = session.run_id
    fitted, release = threading.Event(), threading.Event()
    original = session_module.make_q0_particles_bootstrap

    def slow_fit(*args, **kwargs):
        particles = original(*args, **kwargs)
        fitted.set()
        release.wait(10)  # Bounds the test if state() ever blocks again.
        return particles

    with mock.patch.object(session_module, "make_q0_particles_bootstrap", side_effect=slow_fit):
        worker = threading.Thread(target=session.reset, kwargs={"config": session.config})
        worker.start()
        assert fitted.wait(60)
        state = session.state()
        with pytest.raises(DiscoveryInProgressError):
            session.reset()
        release.set()
        worker.join(60)

    particles = session.config.particles
    assert state["run_id"] == old_run
    assert state["discovery_progress"] == {
        "stage": "Fitting candidate graphs to the data", "completed": particles, "total": particles,
    }
    assert session.state()["discovery_progress"] is None
    assert session.run_id != old_run


def test_reset_request_rejects_dataset_payload():
    assert ResetRequest().model_dump(exclude_none=True) == {}

    try:
        ResetRequest(dataset="sample")
    except ValidationError as exc:
        assert "Extra inputs are not permitted" in str(exc)
    else:
        raise AssertionError("reset request should reject unknown dataset fields")


def test_demo_password_validation():
    assert _password_is_valid(DEMO_PASSWORD) is True
    assert _password_is_valid(f"{DEMO_PASSWORD}-wrong") is False
    assert _password_is_valid(None) is False


def test_map_edges_are_acyclic():
    session = make_session()
    state = session.state()

    d = len(state["nodes"])
    adjacency = np.zeros((d, d))
    for edge in state["map_edges"]:
        adjacency[edge["i"], edge["j"]] = 1.0

    assert is_acyclic(adjacency)
    assert len(state["map_edges"]) > 0


def test_map_edges_connect_every_node():
    session = make_session()
    state = session.state()

    touched = {e["source"] for e in state["map_edges"]} | {e["target"] for e in state["map_edges"]}
    # Node positions are laid out on a connectivity-guaranteed skeleton graph
    # (see layout.py::_skeleton_graph), so the drawn MAP DAG must guarantee
    # the same for every node - otherwise a node's position implies a link
    # that was never actually drawn, making the graph look fragmented.
    assert touched == {node["name"] for node in state["nodes"]}


def test_map_edges_stable_across_answers():
    session = make_session()
    before = session.state()["map_edges"]

    session.answer(2)
    after = session.state()["map_edges"]

    assert before == after


def test_reset_defaults_to_linear_discovery_method():
    session = make_session()

    assert session.config.discovery_method == "linear"


def test_validate_discovery_method_rejects_unknown_value():
    with pytest.raises(ValueError):
        validate_discovery_method("bogus", ("linear",))


def test_backend_config_exposes_discovery_method_options():
    config = load_backend_config()

    assert "linear" in config.discovery_method_options
    assert "arrowfm" in config.discovery_method_options


def test_arrowfm_discovery_method_without_package_raises_clean_value_error():
    try:
        import arrowfm  # noqa: F401
    except ImportError:
        pass
    else:
        pytest.skip("arrowfm is installed in this environment; nothing to test here")

    session = make_session()
    with pytest.raises(ValueError, match="arrowfm"):
        session.reconfigure(replace(session.config, discovery_method="arrowfm"))


def test_arrowfm_predictor_init_failure_becomes_value_error(monkeypatch):
    import sys
    import types

    fake_arrowfm = types.ModuleType("arrowfm")

    class _BoomPredictor:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("simulated Hugging Face download failure")

    fake_arrowfm.ArrowPredictor = _BoomPredictor
    monkeypatch.setitem(sys.modules, "arrowfm", fake_arrowfm)
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))  # PyTorch comes with the arrowfm extra.

    from demo_app_backend.arrowfm_prior import make_q0_particles_arrowfm

    with pytest.raises(ValueError, match="Failed to initialize ArrowFM"):
        make_q0_particles_arrowfm(np.zeros((10, 3)), S=2, seed=1)


@pytest.fixture
def stub_arrow_predictor(monkeypatch):
    # Exercise the actual adapter without model downloads or optional dependencies (ArrowFM and PyTorch).
    import types

    from demo_app_backend import arrowfm_prior

    class Predictor:
        def predict_parameters(self, X):
            d = X.shape[1]
            return None, (np.full((d, d), 0.12), np.linspace(-1, 1, d))

    fake_torch = types.SimpleNamespace(from_numpy=lambda array: array)
    monkeypatch.setattr(arrowfm_prior, "_load_predictor", lambda device: (fake_torch, Predictor()))


def test_arrowfm_discovery_method_produces_valid_particles(stub_arrow_predictor):

    session = make_session()
    state = session.reconfigure(replace(session.config, discovery_method="arrowfm"))

    assert len(session.posterior.particles) == session.config.particles
    d = len(state["nodes"])
    for W in session.posterior.particles:
        assert W.shape == (d, d)
        assert np.isfinite(W).all()
        # Each particle is built by intersecting edge probabilities with a
        # sampled topological order, which guarantees acyclicity by
        # construction - not just the aggregated MAP DAG.
        assert is_acyclic(W)
    adjacency = np.zeros((d, d))
    for edge in state["map_edges"]:
        adjacency[edge["i"], edge["j"]] = 1.0
    assert is_acyclic(adjacency)

    assert state["discovery"] == {"method": "arrowfm"}
    assert len(session.orders) == session.config.particles


def test_linear_discovery_reports_its_method():
    assert make_session().state()["discovery"] == {"method": "linear"}


def test_arrowfm_samples_are_always_acyclic():
    from demo_app_backend.arrowfm_prior import ArrowDiscovery

    rng = np.random.default_rng(1)
    d = 8
    p_hat = rng.uniform(0, 1, size=(d, d))
    p_hat = (p_hat + p_hat.T) / 2
    np.fill_diagonal(p_hat, 0.0)
    order_scores = rng.normal(size=d)

    discovery = ArrowDiscovery(p_hat, order_scores)
    for _ in range(20):
        W, _order = discovery.sample(rng)
        assert is_acyclic(W)
