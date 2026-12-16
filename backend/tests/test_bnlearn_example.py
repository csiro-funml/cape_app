"""examples/bnlearn_data.py: the example data it writes must load in the app, without a network connection."""
import csv
import importlib.util
from pathlib import Path

import numpy as np

from cape_app.column_metadata import apply_column_metadata
from cape_app.csv_upload import load_csv_dataset

SCRIPT = Path(__file__).resolve().parents[2] / "examples" / "bnlearn_data.py"
spec = importlib.util.spec_from_file_location("bnlearn_data", SCRIPT)
bnlearn_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bnlearn_data)

# bnlearn's CANCER network, as served at https://www.bnlearn.com/bnrepository/cancer/cancer.bif.gz.
CANCER_BIF = """network unknown {
}
variable Pollution {
  type discrete [ 2 ] { low, high };
}
variable Smoker {
  type discrete [ 2 ] { True, False };
}
variable Cancer {
  type discrete [ 2 ] { True, False };
}
variable Xray {
  type discrete [ 2 ] { positive, negative };
}
variable Dyspnoea {
  type discrete [ 2 ] { True, False };
}
probability ( Pollution ) {
  table 0.9, 0.1;
}
probability ( Smoker ) {
  table 0.3, 0.7;
}
probability ( Cancer | Pollution, Smoker ) {
  (low, True) 0.03, 0.97;
  (high, True) 0.05, 0.95;
  (low, False) 0.001, 0.999;
  (high, False) 0.02, 0.98;
}
probability ( Xray | Cancer ) {
  (True) 0.9, 0.1;
  (False) 0.2, 0.8;
}
probability ( Dyspnoea | Cancer ) {
  (True) 0.65, 0.35;
  (False) 0.3, 0.7;
}
"""


def test_parse_bif_reads_states_parents_and_tables():
    states, parents, tables = bnlearn_data.parse_bif(CANCER_BIF)
    assert states["Xray"] == ["positive", "negative"]
    assert parents["Cancer"] == ["Pollution", "Smoker"]
    assert tables["Cancer"][1, 0].tolist() == [0.05, 0.95]  # Pollution high, Smoker True
    assert tables["Pollution"].tolist() == [0.9, 0.1]


def test_sample_follows_the_tables():
    _, parents, tables = bnlearn_data.parse_bif(CANCER_BIF)
    values = bnlearn_data.sample(parents, tables, rows=20_000, seed=0)
    assert abs(values["Smoker"].mean() - 0.7) < 0.02  # code 1 = False, probability 0.7
    cancer = values["Cancer"] == 0
    assert abs((values["Xray"][cancer] == 0).mean() - 0.9) < 0.05


def test_written_files_load_in_the_app(tmp_path):
    data, metadata, graph = bnlearn_data.write_example("cancer", CANCER_BIF, tmp_path, rows=500, seed=1)
    bundle = apply_column_metadata(load_csv_dataset(data.read_bytes(), data.name), metadata.read_bytes(), metadata.name)
    assert bundle.var_names == ["Pollution", "Smoker", "Cancer", "Xray", "Dyspnoea"]
    assert bundle.descriptions["Pollution"] == "Coded 0 = low, 1 = high."
    assert bundle.descriptions["Smoker"] == "Coded 0 = False, 1 = True."  # Listed True, False in the BIF.
    smoker = [int(row[1]) for row in list(csv.reader(data.open()))[1:]]
    assert abs(np.mean(smoker) - 0.3) < 0.07  # P(Smoker = True) = 0.3
    rows = list(csv.reader(graph.open()))
    adjacency = {row[0]: dict(zip(rows[0][1:], map(int, row[1:]))) for row in rows[1:]}
    assert adjacency["Cancer"] == {"Pollution": 0, "Smoker": 0, "Cancer": 0, "Xray": 1, "Dyspnoea": 1}
    assert np.array([list(r.values()) for r in adjacency.values()]).sum() == 4
