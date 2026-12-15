from copy import deepcopy
from unittest import mock

import numpy as np
import pytest

from cape_wellbeing import main
from cape_wellbeing.csv_upload import MAX_CSV_BYTES, load_csv_dataset
from test_csv_upload import client, upload


DATA = b" a ,b,label,constant,empty\n1,2,A,7,\n2,,B,7,\n4,6,C,7,\n5,8,D,7,\n6,10,E,7,\n7,12,F,7,\n"
METADATA = b"Column,DAG node,Description\na,Exposure,Measured exposure\nb,Outcome,Measured outcome\nlabel,Excluded,Removed from the graph\n"


def preview(client, content=DATA, metadata=METADATA, filename="observations_metadata.csv"):
    files = {"file": ("observations.csv", content, "text/csv")}
    if metadata is not None:
        files["metadata"] = (filename, metadata, "text/csv")
    return client.post("/api/datasets/preview", files=files)


def test_preview_is_read_only_bounded_and_does_not_run_discovery(client):
    assert upload(client).status_code == 200  # A run whose state and randomness the preview must not touch.
    before = deepcopy(main.session.state())
    rng = deepcopy(main.session.rng.bit_generator.state)
    with mock.patch.object(main.session, "reset", side_effect=AssertionError("Preview must not start a run")), \
         mock.patch("cape_wellbeing.session.make_q0_particles_arrowfm", side_effect=AssertionError("No discovery")):
        response = preview(client)
    assert response.status_code == 200, response.text
    result = response.json()
    assert response.headers["cache-control"] == "no-store"
    assert result["dataset"]["samples"] == 6 and result["dataset"]["variables"] == 2
    assert result["columns"] == [
        {"id": "a", "label": "Exposure", "description": "Measured exposure", "missing_count": 0},
        {"id": "b", "label": "Outcome", "description": "Measured outcome", "missing_count": 1},
    ]
    assert [c["name"] for c in result["dataset"]["preprocessing"]["dropped_columns"]] == ["label", "constant", "empty"]
    assert result["sample_kind"] == "standardized" and len(result["sample_rows"]) == 5
    np.testing.assert_allclose(result["sample_rows"], load_csv_dataset(DATA, "observations.csv").X[:5])
    assert "run_id" not in result
    assert main.session.state() == before
    assert main.session.rng.bit_generator.state == rng


def test_preview_and_upload_apply_identical_preprocessing_and_labels(client):
    result = preview(client).json()
    state = upload(client, content=DATA, metadata=("observations_metadata.csv", METADATA, "text/csv")).json()
    assert result["dataset"]["preprocessing"] == state["dataset"]["preprocessing"]
    assert result["dataset"]["column_metadata"] == state["dataset"]["column_metadata"]
    assert [(c["id"], c["label"]) for c in result["columns"]] == [(n["name"], n["label"]) for n in state["nodes"]]


@pytest.mark.parametrize("content,metadata,filename,message", [
    (b"a,b\n1,2\n", None, "", "at least 3"),
    (DATA, METADATA, "wrong_metadata.csv", "Expected metadata file"),
    (DATA, b"not,metadata\n1,2\n", "observations_metadata.csv", "requires unique headers"),
])
def test_invalid_preview_keeps_current_session(client, content, metadata, filename, message):
    before = deepcopy(main.session.state())
    response = preview(client, content, metadata, filename)
    assert response.status_code == 400 and message in response.json()["detail"]
    assert main.session.state() == before


def test_preview_enforces_authentication_and_both_file_size_limits(client):
    password = client.headers.pop("X-Demo-Password")
    assert preview(client).status_code == 401
    client.headers["X-Demo-Password"] = password
    before = deepcopy(main.session.state())
    assert preview(client, content=b"x" * (MAX_CSV_BYTES + 1), metadata=None).status_code == 413
    assert preview(client, metadata=b"x" * (MAX_CSV_BYTES + 1)).status_code == 413
    assert main.session.state() == before


def test_preview_without_metadata_preserves_original_identifiers(client):
    result = preview(client, metadata=None).json()
    assert [c["label"] for c in result["columns"]] == ["a", "b"]
    assert result["dataset"]["metadata_file"] is None


def test_metadata_filters_preview_samples_and_discovery_input_identically(client):
    from test_csv_upload import MIXED_CSV, METADATA as SELECTION_METADATA
    from cape_wellbeing.session import make_q0_particles_arrowfm

    before = deepcopy(main.session.state())
    result = preview(client, content=MIXED_CSV, metadata=SELECTION_METADATA).json()
    assert [column["id"] for column in result["columns"]] == ["rain", "yield"]
    assert result["dataset"]["variables"] == 2
    assert result["dataset"]["preprocessing"]["dropped_columns"][-1] == {
        "name": "temperature", "reason": "not_in_metadata",
    }
    assert main.session.state() == before
    with mock.patch("cape_wellbeing.session.make_q0_particles_arrowfm", wraps=make_q0_particles_arrowfm) as discovery:
        response = upload(client, content=MIXED_CSV, metadata=("observations_metadata.csv", SELECTION_METADATA, "text/csv"))
    assert response.status_code == 200, response.text
    assert discovery.call_count == 1
    np.testing.assert_array_equal(discovery.call_args.args[0], result["sample_rows"])
    assert response.json()["dataset"]["preprocessing"] == result["dataset"]["preprocessing"]
    assert all(len(row) == 2 for row in result["sample_rows"])


@pytest.mark.parametrize("metadata,remaining", [
    (b"Column,DAG node,Description\n", 0),
    (b"Column,DAG node,Description\nunknown,Ignored,Absent from data\n", 0),
    (b"Column,DAG node,Description\na,A,\nconstant,Constant,\n", 1),
])
def test_metadata_with_too_few_usable_matches_rejects_preview_and_upload(client, metadata, remaining):
    before = deepcopy(main.session.state())
    with mock.patch.object(main.session, "reset", side_effect=AssertionError("Invalid selection must not replace the run")):
        for response in (
            preview(client, metadata=metadata),
            upload(client, content=DATA, metadata=("observations_metadata.csv", metadata, "text/csv")),
        ):
            assert response.status_code == 400
            assert f"Metadata selection left {remaining} usable numeric columns" in response.json()["detail"]
            assert "at least 2" in response.json()["detail"]
    assert main.session.state() == before
