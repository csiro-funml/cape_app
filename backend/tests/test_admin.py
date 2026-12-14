"""Admin is for the demo team: its controls need the admin password as well as the demo password."""
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from demo_app_backend import main
from demo_app_backend.config import ADMIN_PASSWORD_ENV_VAR, ADMIN_PASSWORD_HEADER, load_backend_config
from demo_app_backend.session import CapeDemoSession, DemoConfig
from sample_data import sample_bundle


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "session", CapeDemoSession(DemoConfig(particles=10, screen_k=5, budget=2), sample_bundle()))
    monkeypatch.setattr(main, "backend_config", replace(main.backend_config, admin_password="team-only"))
    with TestClient(main.create_app()) as test_client:
        test_client.headers[main.backend_config.password_header] = main.DEMO_PASSWORD
        yield test_client


ADMIN_REQUESTS = [
    ("get", "/api/admin", None),
    ("post", "/api/config", {"highlighting": {"min_link_probability": 0.05}}),
]


@pytest.mark.parametrize("method, path, body", ADMIN_REQUESTS)
def test_admin_controls_need_the_admin_password(client, method, path, body):
    send = lambda headers: getattr(client, method)(path, headers=headers, **({} if body is None else {"json": body}))
    assert send({}).status_code == 403
    wrong = send({ADMIN_PASSWORD_HEADER: "guess"})
    assert wrong.status_code == 403 and wrong.json()["detail"] == "Invalid admin password."
    assert send({ADMIN_PASSWORD_HEADER: "team-only"}).status_code == 200


def test_regular_users_keep_setup_expert_and_state(client):
    assert client.get("/api/state").status_code == 200
    assert client.post("/api/config", json={"session": {"particles": 10, "screen_k": 5, "budget": 2}}).status_code == 200
    assert client.post("/api/answer", json={"answer": -1}).status_code == 200


def test_admin_is_disabled_without_an_admin_password(client, monkeypatch):
    monkeypatch.setattr(main, "backend_config", replace(main.backend_config, admin_password=None))
    response = client.get("/api/admin", headers={ADMIN_PASSWORD_HEADER: ""})
    assert response.status_code == 403
    assert ADMIN_PASSWORD_ENV_VAR in response.json()["detail"]


def test_admin_password_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv(ADMIN_PASSWORD_ENV_VAR, "from-env")
    assert load_backend_config().admin_password == "from-env"
    monkeypatch.delenv(ADMIN_PASSWORD_ENV_VAR)
    assert load_backend_config().admin_password is None
