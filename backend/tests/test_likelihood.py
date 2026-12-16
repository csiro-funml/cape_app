"""The expert answer model: probabilities of i -> j, j -> i and no direct link under a candidate graph."""
import numpy as np
import pytest
from scipy.special import expit

from cape_app.cape import likelihood
from cape_app.cape.likelihood import EPSILON, WEIGHT_SCALE, answer_log_probabilities, answer_probabilities
from cape_app.config import SessionConfig, load_backend_config

I_TO_J, J_TO_I, NONE = 0, 1, 2


def graph(w_ij=0.0, w_ji=0.0):
    return np.array([[0.0, w_ij], [w_ji, 0.0]])


def test_a_present_edge_scores_plus_one_and_an_absent_edge_minus_one():
    assert np.log(EPSILON + 1 / WEIGHT_SCALE) == pytest.approx(1)
    assert np.log(EPSILON) == pytest.approx(-1)


@pytest.mark.parametrize("beta_edge, beta_dir", [(2.94, 1.47), (2.2, 1.1), (0.5, 3.0)])
def test_on_0_1_graphs_the_betas_set_how_often_the_expert_is_right(beta_edge, beta_dir):
    link, direction = expit(beta_edge), expit(2 * beta_dir)  # Chances of being right about each.
    np.testing.assert_allclose(answer_probabilities(graph(1.0), 0, 1, beta_edge, beta_dir),
                               [link * direction, link * (1 - direction), 1 - link])
    np.testing.assert_allclose(answer_probabilities(graph(0.0, 1.0), 0, 1, beta_edge, beta_dir),
                               [link * (1 - direction), link * direction, 1 - link])
    np.testing.assert_allclose(answer_probabilities(graph(), 0, 1, beta_edge, beta_dir),
                               [(1 - link) / 2, (1 - link) / 2, link])


def test_the_default_settings_assume_the_expert_is_right_95_percent_of_the_time():
    defaults = load_backend_config().session
    assert expit(defaults.beta_edge) == pytest.approx(.95, abs=.001)
    assert expit(2 * defaults.beta_dir) == pytest.approx(.95, abs=.001)


def test_the_built_in_betas_match_the_config_file(monkeypatch):
    monkeypatch.delenv("CAPE_APP_CONFIG", raising=False)
    from_file = load_backend_config().session
    built_in = SessionConfig()
    assert (built_in.beta_edge, built_in.beta_dir) == (from_file.beta_edge, from_file.beta_dir)


def test_weighted_graphs_stay_graded():
    weak, strong = answer_probabilities(graph(0.05), 0, 1, 3, 3), answer_probabilities(graph(1.0), 0, 1, 3, 3)
    assert weak[NONE] > .5 > strong[NONE]  # A weak link reads as no link, a strong one as a link.
    p = answer_probabilities(graph(1.0, 0.05), 0, 1, 3, 3)
    assert p[I_TO_J] > p[J_TO_I]  # The strong direction wins.


def test_strong_links_both_ways_leave_the_direction_open():
    p = answer_probabilities(graph(1.0, 1.0), 0, 1, 3, 5)
    assert p[NONE] == pytest.approx(1 - expit(3))
    assert p[I_TO_J] == pytest.approx(p[J_TO_I])


def test_the_papers_constants_make_answers_on_0_1_graphs_near_certain(monkeypatch):
    # Why the app does not use the paper's epsilon = 1e-6 and gamma = 0.1 (see docs/reference.md).
    monkeypatch.setattr(likelihood, "EPSILON", 1e-6)
    monkeypatch.setattr(likelihood, "WEIGHT_SCALE", 0.1)
    for beta in (10, 1):
        no_link, link = answer_probabilities(graph(), 0, 1, beta, beta), answer_probabilities(graph(1.0), 0, 1, beta, beta)
        assert no_link[I_TO_J] + no_link[J_TO_I] < 1e-5  # Saying "link" when there is none: never.
        assert link[J_TO_I] < 1e-6  # Getting the direction wrong: never.


def test_probabilities_are_a_distribution_matching_the_logs_for_each_graph_in_a_stack():
    graphs = np.random.default_rng(123).normal(0, 0.2, size=(20, 3, 3))
    p = answer_probabilities(graphs, 0, 1, 5, 5)
    assert p.shape == (20, 3) and np.all(p > 0)
    np.testing.assert_allclose(p.sum(axis=-1), 1)
    np.testing.assert_allclose(np.log(p), answer_log_probabilities(graphs, 0, 1, 5, 5))
    np.testing.assert_allclose(p[7], answer_probabilities(graphs[7], 0, 1, 5, 5))
