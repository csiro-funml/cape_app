"""The real ArrowFM model, end to end through the API. It downloads its weights from Hugging Face on first use."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from cape_wellbeing import main
from cape_wellbeing.cape.dag_ops import is_acyclic
from cape_wellbeing.session import CapeDemoSession
from sample_data import SAMPLE_CSV
from test_csv_upload import CONFIG, upload

pytestmark = pytest.mark.real_arrowfm


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "session", CapeDemoSession(CONFIG))
    with TestClient(main.create_app()) as test_client:
        test_client.headers["X-Demo-Password"] = main.DEMO_PASSWORD
        yield test_client


def test_real_arrowfm_finds_the_chain_then_takes_answers_constraints_and_exports(client):
    state = upload(client, SAMPLE_CSV).json()
    assert state["run_started"] and len(state["nodes"]) == 10
    marginals = np.array(state["marginals"])
    linked = marginals + marginals.T
    # sample_data chains each variable to the one before it, so neighbours should be clearly linked.
    assert np.mean([linked[j - 1, j] for j in range(1, 10)]) > 0.5
    assert all(is_acyclic(W) for W in main.session.posterior.particles)

    state = client.post("/api/answer", json={"answer": 0, "run_id": state["run_id"], "revision": state["revision"],
                                             "request_id": "answer-1"}).json()
    assert state["guided_round"] == 1
    state = client.post("/api/feedback", json={"source": "x3", "target": "x8", "answer": 0, "mode": "hard",
                                               "run_id": state["run_id"], "revision": state["revision"],
                                               "request_id": "require-1"}).json()
    assert len(state["hard_constraints"]) == 1
    assert all(W[2, 7] and is_acyclic(W) for W in main.session.posterior.particles)

    export = client.get("/api/export/representative-dag",
                        params={"run_id": state["run_id"], "revision": state["revision"]}).json()
    assert export["discovery_method"] == "arrowfm"
    assert export["graph"]["adjacency"][2][7] == 1
