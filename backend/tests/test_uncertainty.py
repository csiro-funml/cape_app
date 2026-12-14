import numpy as np
import pytest

from demo_app_backend.uncertainty import UNCERTAIN_LINK_CONFIDENCE, link_uncertainty, uncertain_pairs
from test_feedback import arrow_session


def marginals_for(pairs, d=3):
    marginals = np.zeros((d, d))
    for (i, j), (forward, reverse) in pairs.items():
        marginals[i, j], marginals[j, i] = forward, reverse
    return marginals


def test_settled_pairs_have_no_uncertainty():
    marginals = marginals_for({(0, 1): (1.0, 0.0), (1, 2): (0.0, 0.0)})
    assert link_uncertainty(marginals) == {"link_uncertainty": 0.0, "uncertain_links": 0}
    assert uncertain_pairs(marginals, ["a", "b", "c"]) == []


def test_evenly_split_pair_is_maximally_uncertain_and_listed_first():
    third = 1 / 3
    marginals = marginals_for({(0, 1): (third, third), (0, 2): (0.5, 0.0)})
    summary = link_uncertainty(marginals)
    assert summary["uncertain_links"] == 2
    pairs = uncertain_pairs(marginals, ["a", "b", "c"])
    assert [(pair["source"], pair["target"]) for pair in pairs] == [("a", "b"), ("a", "c")]
    assert pairs[0]["uncertainty"] == pytest.approx(1.0)
    assert pairs[1] == pytest.approx({**pairs[1], "p_source_to_target": 0.5, "p_target_to_source": 0.0, "p_no_direct_link": 0.5})
    # Mean over all three pairs, including the settled (b, c) pair.
    assert summary["link_uncertainty"] == pytest.approx((1.0 + pairs[1]["uncertainty"]) / 3)


def test_a_pair_stops_being_uncertain_at_the_confidence_level():
    at = marginals_for({(0, 1): (UNCERTAIN_LINK_CONFIDENCE, 0.0)})
    below = marginals_for({(0, 1): (UNCERTAIN_LINK_CONFIDENCE - 1e-6, 0.0)})
    assert link_uncertainty(at)["uncertain_links"] == 0
    assert link_uncertainty(below)["uncertain_links"] == 1


def test_session_reports_uncertainty_in_metrics_history_and_state(arrow_session):
    state = arrow_session.state()
    assert state["uncertain_link_confidence"] == UNCERTAIN_LINK_CONFIDENCE
    assert state["metrics"]["uncertain_links"] == len(state["uncertain_pairs"])
    after = arrow_session.answer(0)
    baseline, latest = after["metric_history"]
    assert latest["uncertain_links"] == len(after["uncertain_pairs"])
    # This fixture starts from empty candidate graphs, so an answer changes (not necessarily lowers) it.
    assert latest["link_uncertainty"] != baseline["link_uncertainty"]
