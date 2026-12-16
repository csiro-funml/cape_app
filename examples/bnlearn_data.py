"""Make example data for the CaPE app from a discrete network in the bnlearn repository.

Downloads the network's BIF file from https://www.bnlearn.com/bnrepository/, draws observations from it, and
writes three files to the output folder:

- <network>.csv: the observations, each variable's state coded as its position in the BIF (0, 1, ...), except that
  yes/no and True/False variables are coded 0 = no, 1 = yes;
- <network>_metadata.csv: the metadata file to upload with it, whose descriptions give each code's state, with
  readable names and descriptions for the networks in READABLE;
- <network>_true_graph.csv: the network's graph, in the same layout as the app's DAG adjacency export.

Usage, from the repository folder with the backend's venv active:

    python examples/bnlearn_data.py asia --rows 5000
"""
from __future__ import annotations

import argparse
import csv
import gzip
import re
import urllib.request
from pathlib import Path

import numpy as np

BNLEARN_URL = "https://www.bnlearn.com/bnrepository/{name}/{name}.bif.gz"
MAX_ROWS = 10_000  # The app's upload limits.
MAX_VARIABLES = 50
NO_YES = [("no", "yes"), ("false", "true")]  # Coded 0, 1 whatever order the BIF lists them in.
# Display names and descriptions for networks whose BIF names are terse: variable -> (DAG node, description).
READABLE = {
    "asia": {  # Lauritzen and Spiegelhalter (1988), a made-up chest clinic.
        "asia": ("Visit to Asia", "Recently visited Asia."),
        "tub": ("Tuberculosis", "Has tuberculosis."),
        "smoke": ("Smoker", "Smokes."),
        "lung": ("Lung cancer", "Has lung cancer."),
        "bronc": ("Bronchitis", "Has bronchitis."),
        "either": ("TB or lung cancer", "Has tuberculosis, lung cancer or both."),
        "xray": ("Abnormal X-ray", "A chest X-ray shows an abnormality."),
        "dysp": ("Breathlessness", "Has dyspnoea (shortness of breath)."),
    },
}


def parse_bif(text: str) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, np.ndarray]]:
    """Return each variable's states, its parents, and its conditional probability table.

    A table has one axis per parent, in the order listed, then one for the variable's own states.
    """
    states = {name: [s.strip() for s in body.split(",")]
              for name, body in re.findall(r"variable\s+(\S+)\s*\{[^}]*?\{([^}]*)\}", text)}
    parents: dict[str, list[str]] = {}
    tables: dict[str, np.ndarray] = {}
    for head, body in re.findall(r"probability\s*\(([^)]*)\)\s*\{([^}]*)\}", text):
        child, _, given = head.partition("|")
        child = child.strip()
        parents[child] = [p.strip() for p in given.split(",") if p.strip()]
        shape = [len(states[p]) for p in parents[child]] + [len(states[child])]
        table = np.zeros(shape)
        if not parents[child]:
            table[:] = _numbers(re.search(r"table([^;]*);", body).group(1))
        for combo, numbers in re.findall(r"\(([^)]*)\)([^;]*);", body):
            index = tuple(states[p].index(s.strip()) for p, s in zip(parents[child], combo.split(",")))
            table[index] = _numbers(numbers)
        tables[child] = table
    if not states or set(states) != set(tables):
        raise ValueError("Not a discrete BIF network this script can read.")
    return states, parents, tables


def _numbers(text: str) -> list[float]:
    return [float(value) for value in text.replace(",", " ").split()]


def sample(parents: dict[str, list[str]], tables: dict[str, np.ndarray], rows: int, seed: int) -> dict[str, np.ndarray]:
    """Draw `rows` observations by ancestral sampling; each value is the index of the variable's state."""
    rng = np.random.default_rng(seed)
    values: dict[str, np.ndarray] = {}
    while len(values) < len(tables):
        for name in tables:
            if name in values or any(p not in values for p in parents[name]):
                continue
            probabilities = tables[name][tuple(values[p] for p in parents[name])]
            cumulative = np.cumsum(probabilities, axis=-1)
            draws = (rng.random((rows, 1)) * cumulative[..., -1:] > cumulative).sum(axis=-1)
            values[name] = np.minimum(draws, probabilities.shape[-1] - 1)
    return values


def write_example(name: str, text: str, out: Path, rows: int, seed: int) -> list[Path]:
    states, parents, tables = parse_bif(text)
    if len(states) > MAX_VARIABLES:
        raise ValueError(f"{name} has {len(states)} variables; the app accepts at most {MAX_VARIABLES}.")
    values = sample(parents, tables, rows, seed)
    names = list(states)
    for n in names:
        if tuple(s.casefold() for s in reversed(states[n])) in NO_YES:
            states[n] = states[n][::-1]
            values[n] = 1 - values[n]
    readable = READABLE.get(name, {})
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.csv", out / f"{name}_metadata.csv", out / f"{name}_true_graph.csv"]
    with paths[0].open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(names)
        writer.writerows(zip(*(values[n] for n in names)))
    with paths[1].open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Column", "DAG node", "Description"])
        for n in names:
            label, description = readable.get(n, ("", ""))
            codes = "Coded " + ", ".join(f"{code} = {state}" for code, state in enumerate(states[n])) + "."
            writer.writerow([n, label, f"{description} {codes}".strip()])
    with paths[2].open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source / target", *names])  # As in the app's DAG adjacency export.
        for cause in names:
            writer.writerow([cause, *(int(cause in parents[effect]) for effect in names)])
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("network", nargs="?", default="asia",
                        help="a discrete network's name on bnlearn.com, such as asia, sachs, child or alarm (default: asia)")
    parser.add_argument("--rows", type=int, default=5000, help=f"observations to draw, at most {MAX_ROWS} (default: 5000)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("data"),
                        help="output folder (default: examples/data)")
    args = parser.parse_args()
    if not 3 <= args.rows <= MAX_ROWS:
        parser.error(f"--rows must be between 3 and {MAX_ROWS}")
    request = urllib.request.Request(BNLEARN_URL.format(name=args.network), headers={"User-Agent": "cape-app-examples"})
    with urllib.request.urlopen(request, timeout=60) as response:
        text = gzip.decompress(response.read()).decode("utf-8")
    for path in write_example(args.network, text, args.out, args.rows, args.seed):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
