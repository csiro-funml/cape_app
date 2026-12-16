"""Backend settings: the particle limit, and what /api/state reveals about the server's configuration."""
import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from cape_app import main
from cape_app.config import CONFIG_ENV_VAR, DEFAULT_CONFIG_PATH, load_backend_config
from cape_app.session import CapeSession, SessionConfig
from sample_data import SAMPLE_CSV, sample_bundle

SMALL = {"particles": 10, "screen_k": 5, "budget": 2}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "session", CapeSession(SessionConfig(**SMALL), sample_bundle()))
    monkeypatch.setattr(main, "backend_config", replace(main.backend_config, max_particles=20))
    with TestClient(main.create_app()) as test_client:
        test_client.headers[main.backend_config.password_header] = main.APP_PASSWORD
        yield test_client


def test_session_settings_above_the_particle_limit_are_refused(client):
    limit = main.backend_config.max_particles
    assert client.post("/api/config", json={"session": {**SMALL, "particles": limit}}).status_code == 200
    for response in [
        client.post("/api/config", json={"session": {**SMALL, "particles": limit + 1}}),
        client.post("/api/reset", json={"session": {**SMALL, "particles": limit + 1}}),
        client.post("/api/datasets/upload", files={"file": ("data.csv", SAMPLE_CSV)},
                    data={"session": json.dumps({**SMALL, "particles": limit + 1})}),
    ]:
        assert response.status_code == 400
        assert response.json()["detail"] == f"particles must be at most {limit}"


def test_config_file_sets_the_particle_limit(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    monkeypatch.setenv(CONFIG_ENV_VAR, str(path))
    path.write_text(json.dumps({"max_particles": 50, "session": {"particles": 50}}))
    assert load_backend_config().max_particles == 50
    path.write_text(json.dumps({"max_particles": 50, "session": {"particles": 51}}))
    with pytest.raises(ValueError, match="particles must be at most 50"):
        load_backend_config()


def test_state_does_not_reveal_server_paths(client):
    state = client.get("/api/state").json()
    assert "config" not in state
    assert str(DEFAULT_CONFIG_PATH.parent) not in json.dumps(state)
