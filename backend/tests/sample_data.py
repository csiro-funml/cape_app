"""A small synthetic observational dataset for tests, uploaded the same way as a user's CSV."""
import numpy as np

from demo_app_backend.csv_upload import load_csv_dataset
from demo_app_backend.datasets import DatasetBundle


def sample_csv(rows: int = 300, variables: int = 10, seed: int = 0) -> bytes:
    """Each variable depends on the one or two before it, plus noise, so neighbours are clearly linked."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(rows, variables))
    for j in range(1, variables):
        X[:, j] += 0.8 * X[:, j - 1] + (0.4 * X[:, j - 2] if j > 1 else 0.0)
    lines = [",".join(f"x{j + 1}" for j in range(variables)), *(",".join(f"{v:.6f}" for v in row) for row in X)]
    return ("\n".join(lines) + "\n").encode()


SAMPLE_CSV = sample_csv()


def sample_bundle() -> DatasetBundle:
    return load_csv_dataset(SAMPLE_CSV, "sample.csv")
