from dataclasses import asdict, replace
from unittest import mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from cape_wellbeing import main
from cape_wellbeing.arrowfm_prior import _load_predictor as LOAD_PREDICTOR  # Before conftest stubs it.
from cape_wellbeing.config import DemoConfig
from cape_wellbeing.csv_upload import MAX_CSV_BYTES, load_csv_dataset
from cape_wellbeing.session import NO_DATA_MESSAGE, CapeDemoSession


CSV = b" rain , yield,temperature\n1,5,9\n2,3,8\n4,8,12\n6,11,10\n"
CONFIG = DemoConfig(particles=12, budget=5, screen_k=10, ess_threshold=0.0)


def test_csv_standardizes_population_variance_and_preserves_headers():
    bundle = load_csv_dataset(b"\xef\xbb\xbf" + CSV, "../observations.csv")
    assert bundle.var_names == ["rain", "yield", "temperature"]
    assert bundle.display_name == "observations.csv"
    assert bundle.metadata["source_type"] == "upload"
    np.testing.assert_allclose(bundle.X.mean(axis=0), 0, atol=1e-14)
    np.testing.assert_allclose(bundle.X.std(axis=0, ddof=0), 1)
    raw = np.array([[1, 5, 9], [2, 3, 8], [4, 8, 12], [6, 11, 10]])
    np.testing.assert_allclose(bundle.X, (raw - raw.mean(axis=0)) / raw.std(axis=0))


@pytest.mark.parametrize(("content", "message"), [
    (b"", "2–50"),
    (b"a\n1\n2\n3\n", "2–50"),
    (b"a,a\n1,2\n2,3\n3,4", "unique"),
    (b"a, a \n1,2\n2,3\n3,4", "unique"),
    (b"a, \n1,2\n2,3\n3,4", "empty"),
    (b"a,b\n", "at least 3"),
    (b"a,b\n1,2\n2,3", "at least 3"),
    (b"a,b\n1,2,3", "Row 2: expected 2 fields"),
    (b"a,b\n1", "Row 2: expected 2 fields"),
    (b"a,b\n\n1,2\n2,3\n3,4", "expected 2 fields"),
    (b'a,b\n1,"2\n3,4', "Malformed CSV"),
    (b"a,b\n1,\xff", "UTF-8"),
])
def test_invalid_csv_reports_actionable_error(content, message):
    with pytest.raises(ValueError, match=message):
        load_csv_dataset(content, "data.csv")


@pytest.mark.parametrize("ending", [b"\n\n", b"\r\n\r\n\r\n"])
def test_trailing_blank_lines_are_ignored(ending):
    bundle = load_csv_dataset(CSV.rstrip(b"\n") + ending, "observations.csv")
    assert bundle.var_names == ["rain", "yield", "temperature"]
    assert bundle.X.shape == (4, 3)


def test_quoted_headers_crlf_and_large_finite_numbers():
    bundle = load_csv_dataset(b'"a, b",c\r\n1e308,1\r\n-1e308,2\r\n0,3\r\n', "data.csv")
    assert bundle.var_names == ["a, b", "c"]
    assert np.isfinite(bundle.X).all()
    np.testing.assert_allclose(bundle.X.std(axis=0), 1)


def test_csv_row_and_column_limits():
    for count in (2, 50):
        text = ",".join(f"x{i}" for i in range(count)) + "\n"
        text += "\n".join(",".join(str(row + column) for column in range(count)) for row in range(3))
        assert load_csv_dataset(text.encode(), "data.csv").X.shape == (3, count)
    with pytest.raises(ValueError, match="2–50"):
        load_csv_dataset(",".join(f"x{i}" for i in range(51)).encode(), "data.csv")
    text = "a,b\n" + "\n".join(f"{i},{i + 1}" for i in range(10_000))
    assert load_csv_dataset(text.encode(), "data.csv").X.shape == (10_000, 2)
    with pytest.raises(ValueError, match="at most 10,000"):
        load_csv_dataset((text + "\n10000,10001").encode(), "data.csv")


def test_csv_byte_limit():
    rows = [f"{i},{i + 1}\n" for i in range(10_000)]
    padding = MAX_CSV_BYTES - len("a,b\n" + "".join(rows))
    width, extra = divmod(padding, len(rows))
    content = ("a,b\n" + "".join(" " * (width + (i < extra)) + row for i, row in enumerate(rows))).encode()
    assert len(content) == MAX_CSV_BYTES
    assert load_csv_dataset(content, "data.csv").X.shape == (10_000, 2)
    with pytest.raises(ValueError, match="10 MiB"):
        load_csv_dataset(content + b" ", "data.csv")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "session", CapeDemoSession(CONFIG))  # No data yet, as when the backend starts.
    with TestClient(main.create_app()) as test_client:
        test_client.headers["X-Demo-Password"] = main.DEMO_PASSWORD
        yield test_client


def upload(client, content=CSV, config=None, filename="observations.csv", metadata=None):
    import json
    files = {"file": (filename, content, "text/csv")}
    if metadata is not None:
        files["metadata"] = metadata
    return client.post(
        "/api/datasets/upload",
        files=files,
        data={"session": json.dumps(asdict(config or CONFIG))},
    )


def test_authenticated_upload_answer_reset_and_reconfigure(client):
    response = upload(client)
    assert response.status_code == 200, response.text
    state = response.json()
    dataset_id = state["dataset"]["id"]
    assert state["dataset"]["filename"] == "observations.csv"
    assert state["dataset"]["samples"] == 4
    assert state["dataset"]["variables"] == 3
    for key in ("ess", "avg_pred_entropy"):
        assert np.isfinite(state["metrics"][key])
    assert state["current_query"] is not None
    before_weights = main.session.posterior.weights.copy()
    response = client.post("/api/answer", json={"answer": 0})
    assert response.status_code == 200, response.text
    assert not np.allclose(before_weights, main.session.posterior.weights)
    assert client.get("/api/state").json()["round"] == 1
    original_X = main.session.bundle.X.copy()
    reset = client.post("/api/reset").json()
    assert reset["dataset"]["id"] == dataset_id
    assert reset["run_id"] != state["run_id"]
    assert reset["round"] == 0
    np.testing.assert_array_equal(main.session.bundle.X, original_X)
    updated = client.post("/api/config", json={"session": asdict(replace(CONFIG, particles=15))})
    assert updated.status_code == 200, updated.text
    assert updated.json()["dataset"]["id"] == dataset_id
    assert updated.json()["settings"]["particles"] == 15
    np.testing.assert_array_equal(main.session.bundle.X, original_X)


def test_upload_authentication_and_missing_fields(client):
    client.headers.pop("X-Demo-Password")
    assert upload(client).status_code == 401
    client.headers["X-Demo-Password"] = main.DEMO_PASSWORD
    assert client.post("/api/datasets/upload").status_code == 422


def test_failed_uploads_preserve_current_run(client):
    assert upload(client).status_code == 200
    client.post("/api/answer", json={"answer": 0})
    before = client.get("/api/state").json()
    assert upload(client, b"bad").status_code == 400
    assert client.get("/api/state").json() == before
    assert upload(client, b" " * (MAX_CSV_BYTES + 1)).status_code == 413
    assert client.get("/api/state").json() == before
    for settings in ("not json", "[]", '{"particles": 0}', '{"unexpected": true}'):
        response = client.post("/api/datasets/upload", files={"file": ("data.csv", CSV)}, data={"session": settings})
        assert response.status_code == 400, response.text
        assert client.get("/api/state").json() == before
    with mock.patch("cape_wellbeing.session.make_q0_particles_arrowfm", side_effect=ValueError("Discovery failed")):
        assert upload(client).status_code == 400
        assert client.post("/api/reset").status_code == 400
        assert client.post("/api/config", json={"session": asdict(replace(CONFIG, particles=20))}).status_code == 400
    assert client.get("/api/state").json() == before


def test_missing_arrowfm_preserves_previous_run(client):
    before = client.get("/api/state").json()
    with mock.patch("cape_wellbeing.arrowfm_prior._load_predictor", LOAD_PREDICTOR), \
         mock.patch.dict("sys.modules", {"arrowfm": None}):
        response = upload(client)
    assert response.status_code == 400
    assert "ArrowFM is not installed" in response.json()["detail"]
    assert client.get("/api/state").json() == before


def test_setup_needs_an_upload_before_anything_can_run(client):
    assert client.get("/api/state").json()["run_started"] is False
    for response in (client.post("/api/reset"), client.post("/api/config", json={"session": asdict(CONFIG)}),
                     client.post("/api/answer", json={"answer": 0})):
        assert response.status_code == 400 and response.json()["detail"] == NO_DATA_MESSAGE
    assert upload(client).json()["run_started"] is True


def test_small_upload_exhausts_available_pairs_cleanly():
    session = CapeDemoSession(CONFIG, load_csv_dataset(CSV, "data.csv"))
    for _ in range(3):
        assert session.current_query is not None
        session.answer(-1)
    assert session.current_query is None
    assert len(session.history) == 3


MIXED_CSV = (
    b"name,rain,yield,temperature,empty,constant,mixed\n"
    b"alice,1,5,9,NA,7,1\n"
    b"bob,,3,inf,,7,2\n"
    b"cara,4,NA,12,null,7,oops\n"
    b"dan,6,11,10,?,,4\n"
)


def test_preprocessing_drops_unusable_columns_and_imputes_medians():
    bundle = load_csv_dataset(MIXED_CSV, "mixed.csv")
    assert bundle.var_names == ["rain", "yield", "temperature"]
    assert bundle.X.shape == (4, 3)
    expected = np.array([[1, 5, 9], [4, 3, 10], [4, 5, 12], [6, 11, 10]])
    np.testing.assert_allclose(bundle.X, (expected - expected.mean(axis=0)) / expected.std(axis=0))
    report = bundle.metadata["preprocessing"]
    assert report["input_columns"] == 7
    assert report["output_columns"] == 3
    assert report["input_rows"] == report["output_rows"] == 4
    assert report["rows_dropped"] == 0
    assert report["dropped_columns"] == [
        {"name": "name", "reason": "non_numeric"},
        {"name": "empty", "reason": "all_missing"},
        {"name": "constant", "reason": "constant"},
        {"name": "mixed", "reason": "non_numeric"},
    ]
    assert report["imputed_columns"] == [
        {"name": "rain", "count": 1, "median": 4.0, "non_finite_count": 0},
        {"name": "yield", "count": 1, "median": 5.0, "non_finite_count": 0},
        {"name": "temperature", "count": 1, "median": 10.0, "non_finite_count": 1},
    ]
    assert report["standardized_columns"] == bundle.var_names


@pytest.mark.parametrize("missing", ["", " ", "NA", "n/a", "NaN", "NULL", "none", "?", "inf", "-inf", "1e999"])
def test_missing_markers_and_nonfinite_values_are_imputed(missing):
    content = f"a,b\n1,2\n{missing},3\n3,4\n".encode()
    bundle = load_csv_dataset(content, "missing.csv")
    assert np.isfinite(bundle.X).all()
    assert bundle.X[1, 0] == pytest.approx(0)
    assert bundle.metadata["preprocessing"]["imputed_columns"][0]["median"] == 2


def test_clean_data_report_lists_standardization_and_trimmed_headers():
    report = load_csv_dataset(CSV, "clean.csv").metadata["preprocessing"]
    assert report["dropped_columns"] == []
    assert report["imputed_columns"] == []
    assert report["renamed_columns"] == [{"from": " rain ", "to": "rain"}, {"from": " yield", "to": "yield"}]
    assert report["standardized_columns"] == ["rain", "yield", "temperature"]


def test_imputation_handles_large_finite_medians():
    bundle = load_csv_dataset(b"a,b\n1e308,1\n1.6e308,2\n,3\n", "large.csv")
    assert np.isfinite(bundle.X).all()
    median = bundle.metadata["preprocessing"]["imputed_columns"][0]["median"]
    assert median == pytest.approx(1.3e308)


def test_insufficient_remaining_columns_reports_drops_and_preserves_session(client):
    before = client.get("/api/state").json()
    response = upload(client, b"text,empty,constant,a\none,,7,1\ntwo,NA,7,2\nthree,null,7,3\n")
    assert response.status_code == 400
    detail = response.json()["detail"]
    assert "left 1 usable numeric columns" in detail
    assert "text (non numeric)" in detail
    assert "empty (all missing)" in detail
    assert "constant (constant)" in detail
    assert client.get("/api/state").json() == before


def test_preprocessing_report_persists_across_reset_and_reconfiguration(client):
    response = upload(client, MIXED_CSV)
    assert response.status_code == 200, response.text
    report = response.json()["dataset"]["preprocessing"]
    assert len(report["imputed_columns"]) == 3
    client.post("/api/answer", json={"answer": 0})
    assert client.get("/api/state").json()["dataset"]["preprocessing"] == report
    assert client.post("/api/reset").json()["dataset"]["preprocessing"] == report
    response = client.post("/api/config", json={"session": asdict(replace(CONFIG, particles=15))})
    assert response.json()["dataset"]["preprocessing"] == report


def test_arrowfm_receives_preprocessed_finite_numeric_data(client):
    from cape_wellbeing.arrowfm_prior import ArrowDiscovery, ArrowFmDiscoveryResult
    expected = load_csv_dataset(MIXED_CSV, "mixed.csv").X

    def fake_arrowfm(X, S, **kwargs):
        np.testing.assert_array_equal(X, expected)
        assert np.isfinite(X).all()
        return ArrowFmDiscoveryResult(
            particles=[np.zeros((3, 3)) for _ in range(S)],
            orders=[np.arange(3) for _ in range(S)],
            discovery=ArrowDiscovery(np.full((3, 3), 0.2), np.zeros(3)),
        )

    with mock.patch("cape_wellbeing.session.make_q0_particles_arrowfm", side_effect=fake_arrowfm) as discovery:
        response = upload(client, MIXED_CSV)
    assert response.status_code == 200, response.text
    discovery.assert_called_once()
    assert response.json()["dataset"]["preprocessing"]["output_columns"] == 3


METADATA = (
    b"Column,DAG node,Source sweep,Description\n"
    b'rain,Rainfall,Wave 1,"Total rain, measured in millimetres."\n'
    b"yield,Crop yield,Wave 2,Harvested crop weight.\n"
    b"name,Participant name,Wave 1,Should disappear during preprocessing.\n"
    b"unrelated,Unknown,Wave 1,Not in the data.\n"
)


def test_metadata_labels_and_descriptions_preserve_column_identity(client):
    baseline = load_csv_dataset(MIXED_CSV, "observations.csv")
    response = upload(client, MIXED_CSV, metadata=("observations_metadata.csv", METADATA, "text/csv"))
    assert response.status_code == 200, response.text
    state = response.json()
    assert [(node["name"], node["label"]) for node in state["nodes"]] == [
        ("rain", "Rainfall"), ("yield", "Crop yield"),
    ]
    assert state["nodes"][0]["description"] == "Total rain, measured in millimetres."
    assert list(state["dataset"]["column_metadata"]) == ["rain", "yield"]
    assert state["dataset"]["column_metadata"]["rain"]["source_sweep"] == "Wave 1"
    np.testing.assert_array_equal(main.session.bundle.X, baseline.X[:, :2])
    assert set(main.session.bundle.descriptions) == {"rain", "yield"}
    report = state["dataset"]["preprocessing"]
    assert report["input_columns"] == 7 and report["output_columns"] == 2
    assert report["dropped_columns"][-1] == {"name": "temperature", "reason": "not_in_metadata"}
    assert [item["name"] for item in report["imputed_columns"]] == ["rain", "yield"]
    assert report["standardized_columns"] == ["rain", "yield"]
    assert state["dataset"]["variables"] == 2 and "2 variables" in state["dataset"]["summary"]
    assert state["current_query"]["source"] in {"rain", "yield"}
    for edge in state["edges"] + state["map_edges"]:
        assert edge["source"] in {"rain", "yield"}
        assert edge["target"] in {"rain", "yield"}
    answer = client.post("/api/answer", json={"answer": 0})
    assert answer.status_code == 200
    assert answer.json()["history"][0]["source"] in {"rain", "yield"}
    for response in (
        client.get("/api/state"),
        client.post("/api/reset"),
        client.post("/api/config", json={"session": asdict(replace(CONFIG, particles=15))}),
    ):
        assert response.status_code == 200
        assert response.json()["dataset"]["column_metadata"] == state["dataset"]["column_metadata"]
        assert response.json()["nodes"][0]["label"] == "Rainfall"
        assert [node["name"] for node in response.json()["nodes"]] == ["rain", "yield"]
    assert upload(client).json()["nodes"][0]["label"] == "rain"
    assert "metadata_file" not in client.get("/api/state").json()["dataset"]


@pytest.mark.parametrize(("filename", "content", "message"), [
    ("wrong.csv", METADATA, "Expected metadata file"),
    ("observations_metadata.csv", b"Column,Description\nrain,Missing label header", "requires unique headers"),
    ("observations_metadata.csv", b"Column,DAG node,Description\nrain,Rain,one\nrain,Rain,two", "nonempty and unique"),
    ("observations_metadata.csv", b"Column,DAG node,Description\n,Rain,one", "nonempty and unique"),
    ("observations_metadata.csv", b"Column,DAG node,Description\nrain,Rain", "expected 3 fields"),
    ("observations_metadata.csv", b'Column,DAG node,Description\nrain,Rain,"unfinished', "Malformed metadata"),
    ("observations_metadata.csv", b"\xff", "UTF-8"),
])
def test_invalid_metadata_keeps_existing_session(client, filename, content, message):
    before = client.get("/api/state").json()
    response = upload(client, metadata=(filename, content))
    assert response.status_code == 400
    assert message in response.json()["detail"]
    assert client.get("/api/state").json() == before


def test_metadata_trailing_blank_lines_are_ignored(client):
    response = upload(client, metadata=("observations_metadata.csv", METADATA + b"\n\n"))
    assert response.status_code == 200, response.text
    assert response.json()["nodes"][0]["label"] == "Rainfall"


def test_metadata_size_limit(client):
    before = client.get("/api/state").json()
    response = upload(client, metadata=("observations_metadata.csv", b" " * (MAX_CSV_BYTES + 1)))
    assert response.status_code == 413
    assert client.get("/api/state").json() == before


def test_metadata_bom_whitespace_blanks_and_duplicate_display_labels(client):
    content = (
        b'\xef\xbb\xbf Column , DAG node , Description \r\n'
        b' rain , Same name ,"Long description with a comma,\nand a newline."\r\n'
        b'yield,Same name,Second variable.\r\n'
        b'temperature, , \r\n'
    )
    response = upload(client, metadata=("observations_metadata.csv", content))
    assert response.status_code == 200, response.text
    nodes = response.json()["nodes"]
    assert [node["label"] for node in nodes] == ["Same name", "Same name", "temperature"]
    assert len({node["name"] for node in nodes}) == 3
    assert nodes[0]["description"] == "Long description with a comma,\nand a newline."
    assert nodes[2]["description"] == "Observed variable: temperature."


def test_metadata_selection_keeps_data_order_and_does_not_mutate_original_bundle():
    from copy import deepcopy
    from cape_wellbeing.column_metadata import apply_column_metadata

    bundle = load_csv_dataset(CSV, "observations.csv")
    original_data = bundle.X.copy()
    original_metadata = deepcopy(bundle.metadata)
    selected = apply_column_metadata(bundle, (
        b"Column,DAG node,Description\n"
        b" temperature ,Same label,\n"
        b" rain ,Same label,\n"
        b"Yield,Wrong case,Does not match yield\n"
    ), "observations_metadata.csv")
    assert selected.var_names == ["rain", "temperature"]
    assert list(selected.metadata["column_metadata"]) == selected.var_names
    assert selected.descriptions == {name: f"Observed variable: {name}." for name in selected.var_names}
    np.testing.assert_array_equal(selected.X, original_data[:, [0, 2]])
    assert selected.metadata["preprocessing"]["dropped_columns"] == [{"name": "yield", "reason": "not_in_metadata"}]
    assert bundle.var_names == ["rain", "yield", "temperature"]
    assert bundle.metadata == original_metadata
    np.testing.assert_array_equal(bundle.X, original_data)
