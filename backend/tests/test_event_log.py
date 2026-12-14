"""Each workspace's event log: the expert feedback, and the runs it belongs to."""
import json
import stat
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from demo_app_backend import main
from demo_app_backend.config import (
    ADMIN_PASSWORD_HEADER, DEFAULT_WORKSPACE_ID, EVENT_LOG_DIR_ENV_VAR, WORKSPACE_ID_ENV_VAR, load_backend_config,
)
from demo_app_backend.event_log import EventLog
from demo_app_backend.session import CapeDemoSession, DemoConfig
from sample_data import sample_bundle

SMALL = {"particles": 10, "screen_k": 5, "budget": 2}


@pytest.fixture
def logged(tmp_path, monkeypatch):
    event_log = EventLog(str(tmp_path / "logs"), "ws1")
    monkeypatch.setattr(main, "event_log", event_log)
    return lambda: [json.loads(line) for line in event_log.path.read_text().splitlines()] if event_log.path.exists() else []


@pytest.fixture
def client(logged, monkeypatch):
    monkeypatch.setattr(main, "session", CapeDemoSession(DemoConfig(**SMALL), sample_bundle()))
    monkeypatch.setattr(main, "backend_config", replace(main.backend_config, admin_password="team-only"))
    with TestClient(main.create_app()) as test_client:
        test_client.headers[main.backend_config.password_header] = main.DEMO_PASSWORD
        yield test_client


def guard(state, request_id):
    return {"run_id": state["run_id"], "revision": state["revision"], "request_id": request_id}


def test_answers_are_logged_with_their_history_entry_and_next_question(client, logged):
    body = {"answer": 0, **guard(client.get("/api/state").json(), "r1")}
    state = client.post("/api/answer", json=body).json()
    client.post("/api/answer", json=body)  # a retry of the same request

    first, retry = logged()
    assert (first["event"], first["workspace"], first["run_id"]) == ("feedback", "ws1", state["run_id"])
    assert first["entry"] == state["history"][-1] and first["entry"]["answer_source"] == "human"
    assert first["submitted"] == body and first["changed"] and not first["duplicate"]
    assert first["next_query"] == state["current_query"] and first["revision"] == state["revision"]
    assert retry["event"] == "feedback" and retry["duplicate"]


def test_manual_reviews_and_removals_are_logged(client, logged):
    state = client.get("/api/state").json()
    a, b = state["nodes"][0]["name"], state["nodes"][1]["name"]
    state = client.post("/api/feedback", json={"source": a, "target": b, "answer": 0, "mode": "hard", **guard(state, "set")}).json()
    client.post("/api/feedback", json={"source": a, "target": b, "action": "remove", **guard(state, "remove")})
    assert [(record["entry"]["selection_source"], record["entry"]["action"], record["entry"]["mode"]) for record in logged()] == [
        ("manual", "set", "hard"), ("manual", "remove", "hard")]


def test_only_feedback_and_runs_are_logged(client, logged):
    admin = {ADMIN_PASSWORD_HEADER: "team-only"}
    client.get("/api/state")
    client.get("/api/state", headers={main.backend_config.password_header: "guess"})
    client.post("/api/config", json={"highlighting": {"min_link_probability": 0.05}}, headers=admin)
    assert logged() == []

    state = client.post("/api/config", json={"session": SMALL}).json()
    [run] = logged()
    assert (run["event"], run["run_id"]) == ("run_started", state["run_id"])
    assert run["dataset"] == state["dataset"] and run["settings"] == state["settings"]
    assert run["first_query"] == state["current_query"]


def test_log_files_are_private_and_append_across_restarts(tmp_path):
    for start in range(2):
        EventLog(str(tmp_path / "logs"), "ws1").write("feedback", start=start)
    path = tmp_path / "logs" / "ws1.jsonl"
    assert [json.loads(line)["start"] for line in path.read_text().splitlines()] == [0, 1]
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_write_failures_never_reach_the_user(tmp_path, capsys):
    event_log = EventLog(str(tmp_path), "ws1")
    event_log.path.mkdir()  # The log path is now a directory, so appending fails.
    event_log.write("feedback")
    assert "Could not write to the event log" in capsys.readouterr().err


def test_nothing_is_logged_without_a_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    EventLog(None, "ws1").write("feedback")
    assert list(tmp_path.iterdir()) == []


def test_log_directory_and_workspace_come_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.delenv(EVENT_LOG_DIR_ENV_VAR, raising=False)
    monkeypatch.delenv(WORKSPACE_ID_ENV_VAR, raising=False)
    config = load_backend_config()
    assert (config.event_log_dir, config.workspace_id) == (None, DEFAULT_WORKSPACE_ID)
    monkeypatch.setenv(EVENT_LOG_DIR_ENV_VAR, str(tmp_path))
    monkeypatch.setenv(WORKSPACE_ID_ENV_VAR, "3f9a1c2b")
    config = load_backend_config()
    assert (config.event_log_dir, config.workspace_id) == (str(tmp_path), "3f9a1c2b")
