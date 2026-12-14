from copy import deepcopy
from unittest import mock

import pytest

from test_feedback import arrow_session, submit


def assert_latest_matches_state(state):
    snapshot = state["metric_history"][-1]
    assert snapshot["guided_round"] == state["guided_round"]
    assert snapshot["manual_count"] == state["manual_count"]
    assert snapshot["active_judgments"] == len(state["active_feedback"])
    assert snapshot["revision"] == state["revision"]
    assert snapshot["current_eig"] == (state["current_query"]["eig"] if state["current_query"] else None)
    assert all(snapshot[key] == value for key, value in state["metrics"].items())


def test_history_includes_real_discovery_baseline(arrow_session):
    state = arrow_session.state()
    assert_latest_matches_state(state)
    assert len(state["metric_history"]) == 1
    baseline = state["metric_history"][0]
    assert baseline["guided_round"] == baseline["manual_count"] == baseline["event_id"] == 0
    assert baseline["selection_source"] == "initial"
    assert baseline["current_eig"] is not None


def test_manual_revisions_removals_and_skips_keep_true_query_rounds(arrow_session):
    s = arrow_session
    baseline = deepcopy(s.state()["metric_history"][0])
    snapshots = []
    snapshots.append(submit(s))
    snapshots.append(submit(s, answer=2))
    snapshots.append(submit(s, answer=None, action="remove"))
    snapshots.append(s.answer(-1))
    snapshots.append(submit(s))  # Manual feedback remains available after the budget.
    for state in snapshots:
        assert_latest_matches_state(state)
    records = s.state()["metric_history"]
    assert records[0] == baseline
    assert [p["guided_round"] for p in records] == [0, 0, 0, 0, 1, 1]
    assert [p["manual_count"] for p in records] == [0, 1, 2, 3, 3, 4]
    assert [p["active_judgments"] for p in records] == [0, 1, 1, 0, 0, 1]
    assert records[4]["skipped"] and records[4]["selection_source"] == "guided"
    assert records[4]["current_eig"] is None and records[5]["current_eig"] is None
    assert [p["event_id"] for p in records] == list(range(6))


def test_guided_snapshot_uses_next_query_eig_not_answered_pair_eig(arrow_session):
    s = arrow_session
    state = s.answer(0)
    assert_latest_matches_state(state)
    assert state["history"][-1]["eig"] is not None
    assert state["metric_history"][-1]["current_eig"] is None
    assert state["metric_history"][-1]["active_judgments"] == 1


def test_noops_duplicates_and_failed_updates_do_not_add_metric_points(arrow_session):
    s = arrow_session
    revision = s.revision
    submit(s, request_id="metrics-request")
    before = deepcopy(s.state()["metric_history"])
    submit(s, request_id="metrics-request", revision=revision)
    submit(s)
    assert s.state()["metric_history"] == before
    with mock.patch.object(s.__class__, "_metric_snapshot", side_effect=ValueError("snapshot failed")):
        with pytest.raises(ValueError, match="snapshot failed"):
            submit(s, answer=2)
    assert s.state()["metric_history"] == before
    assert len(s.history) == 1


def test_reset_starts_a_new_baseline_without_previous_run_metrics(arrow_session):
    s = arrow_session
    previous = submit(s)
    state = s.reset()
    assert state["run_id"] != previous["run_id"]
    assert len(state["metric_history"]) == 1
    assert state["metric_history"][0]["selection_source"] == "initial"
    assert state["metric_history"][0]["active_judgments"] == 0
    assert_latest_matches_state(state)
