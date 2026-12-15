from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DatasetBundle:
    dataset_id: str
    display_name: str
    X: np.ndarray
    var_names: list[str]
    descriptions: dict[str, str]
    metadata: dict[str, Any]

    @property
    def samples(self) -> int:
        return int(self.X.shape[0])
