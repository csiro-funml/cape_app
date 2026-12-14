"""The expert answer model: probabilities of i -> j, j -> i and no direct link under a weighted graph."""
import numpy as np
import pytest

from demo_app_backend.cape.likelihood import answer_log_probabilities, answer_probabilities

I_TO_J, J_TO_I, NONE = 0, 1, 2


def graph(w_ij=0.0, w_ji=0.0):
    return np.array([[0.0, w_ij], [w_ji, 0.0]])


@pytest.mark.parametrize("W, beta_edge, answer, at_least", [
    (graph(), 5, NONE, 0.99),
    (graph(0.01), 3, NONE, 0.95),  # A weak link reads as no link, even though it is one-sided.
    (graph(0.01, 0.01), 3, NONE, 0.95),
    (graph(1.0), 3, I_TO_J, 0.99),
    (graph(0.0, 1.0), 3, J_TO_I, 0.99),
    (graph(1.0, 0.05), 3, I_TO_J, 0.95),  # The strong direction wins.
])
def test_clear_graphs_give_confident_answers(W, beta_edge, answer, at_least):
    assert answer_probabilities(W, 0, 1, beta_edge, 5)[answer] > at_least


def test_strong_links_both_ways_leave_the_direction_open():
    p = answer_probabilities(graph(1.0, 1.0), 0, 1, 3, 5)
    assert p[NONE] < 1e-3
    assert p[I_TO_J] == pytest.approx(0.5, abs=0.05) and p[J_TO_I] == pytest.approx(0.5, abs=0.05)


def test_probabilities_are_a_distribution_matching_the_logs_for_each_graph_in_a_stack():
    graphs = np.random.default_rng(123).normal(0, 0.2, size=(20, 3, 3))
    p = answer_probabilities(graphs, 0, 1, 5, 5)
    assert p.shape == (20, 3) and np.all(p > 0)
    np.testing.assert_allclose(p.sum(axis=-1), 1)
    np.testing.assert_allclose(np.log(p), answer_log_probabilities(graphs, 0, 1, 5, 5))
    np.testing.assert_allclose(p[7], answer_probabilities(graphs[7], 0, 1, 5, 5))
