"""Validate, preprocess and load observational CSV files in memory."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from uuid import uuid4

import numpy as np

from demo_app_backend.datasets import DatasetBundle

MAX_CSV_BYTES = 10 * 1024 * 1024
MAX_CSV_ROWS = 10_000
MAX_CSV_COLUMNS = 50
MISSING_VALUES = {"", "na", "n/a", "nan", "null", "none", "?"}


def read_csv_table(content: bytes) -> tuple[list[str], list[str], list[list[str]]]:
    """Return the original header, the trimmed column names and the data rows."""
    if len(content) > MAX_CSV_BYTES:
        raise ValueError("CSV files must be at most 10 MiB.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("CSV must use UTF-8 encoding.") from exc

    # Trailing blank lines are common in exported files; blank lines between rows still fail.
    reader = csv.reader(io.StringIO(text.rstrip("\r\n"), newline=""), strict=True)
    rows = []
    try:
        original_names = next(reader, [])
        names = [name.strip() for name in original_names]
        if not 2 <= len(names) <= MAX_CSV_COLUMNS:
            raise ValueError("CSV must have a header with 2–50 variable columns.")
        if any(not name for name in names):
            raise ValueError("CSV column names must not be empty.")
        if len(set(names)) != len(names):
            raise ValueError("CSV column names must be unique after trimming whitespace.")
        for row_number, row in enumerate(reader, start=2):
            if len(rows) >= MAX_CSV_ROWS:
                raise ValueError("CSV must have at most 10,000 observations.")
            if len(row) != len(names):
                raise ValueError(f"Row {row_number}: expected {len(names)} fields, got {len(row)}.")
            rows.append(row)
    except csv.Error as exc:
        raise ValueError(f"Malformed CSV near line {reader.line_num}: {exc}.") from exc
    if len(rows) < 3:
        raise ValueError("CSV must have at least 3 observations.")
    return original_names, names, rows


def parse_numeric_column(cells: list[str]) -> tuple[np.ndarray, int] | None:
    """Parse one column, with missing and non-finite cells as NaN. None if any cell is nonnumeric.

    Also returns how many cells were non-finite.
    """
    values = []
    non_finite_count = 0
    for cell in cells:
        cell = cell.strip()
        if cell.casefold() in MISSING_VALUES:
            values.append(np.nan)
            continue
        try:
            value = float(cell)
        except ValueError:
            return None
        if not np.isfinite(value):
            non_finite_count += 1
            value = np.nan
        values.append(value)
    return np.asarray(values, dtype=float), non_finite_count


def load_csv_dataset(content: bytes, filename: str) -> DatasetBundle:
    original_names, names, rows = read_csv_table(content)
    kept_names = []
    columns = []
    dropped = []
    imputed = []
    for index, column_name in enumerate(names):
        parsed = parse_numeric_column([row[index] for row in rows])
        if parsed is None:
            dropped.append({"name": column_name, "reason": "non_numeric"})
            continue
        numeric, non_finite_count = parsed
        missing = np.isnan(numeric)
        observed = numeric[~missing]
        if observed.size == 0:
            dropped.append({"name": column_name, "reason": "all_missing"})
            continue
        if np.all(observed == observed[0]):
            dropped.append({"name": column_name, "reason": "constant"})
            continue
        # Compute the median without overflowing when two large values are averaged.
        ordered = np.sort(observed)
        middle = len(ordered) // 2
        median = ordered[middle]
        if len(ordered) % 2 == 0:
            lower, upper = ordered[middle - 1], ordered[middle]
            median = lower + (upper - lower) / 2 if np.signbit(lower) == np.signbit(upper) else lower / 2 + upper / 2
        numeric[missing] = median
        # Scaling first avoids overflow for large but finite numeric inputs.
        scaled = numeric / np.max(np.abs(numeric))
        std = scaled.std(ddof=0)
        if std == 0:
            dropped.append({"name": column_name, "reason": "insufficient_variation"})
            continue
        columns.append((scaled - scaled.mean()) / std)
        kept_names.append(column_name)
        if missing.any():
            imputed.append({
                "name": column_name,
                "count": int(missing.sum()),
                "median": float(median),
                "non_finite_count": non_finite_count,
            })
    if len(kept_names) < 2:
        removed = "; ".join(f"{item['name']} ({item['reason'].replace('_', ' ')})" for item in dropped)
        raise ValueError(
            f"Preprocessing left {len(kept_names)} usable numeric columns; at least 2 are required. "
            f"Dropped columns: {removed}."
        )
    X = np.column_stack(columns)
    preprocessing = {
        "input_rows": len(rows),
        "input_columns": len(names),
        "output_rows": len(rows),
        "output_columns": len(kept_names),
        "rows_dropped": 0,
        "dropped_columns": dropped,
        "imputed_columns": imputed,
        "imputation_method": "median",
        "standardized_columns": kept_names,
        "standardization": "zero_mean_unit_population_std",
        "renamed_columns": [
            {"from": old, "to": new}
            for old, new in zip(original_names, names) if old != new
        ],
    }
    names = kept_names
    name = Path(filename.replace("\\", "/")).name or "Uploaded observations.csv"
    return DatasetBundle(
        dataset_id=f"csv_{uuid4().hex}",
        display_name=name,
        X=X,
        var_names=names,
        descriptions={column: f"Observed variable: {column}." for column in names},
        metadata={
            "source_type": "upload",
            "filename": name,
            "summary": f"Uploaded observational data with {len(rows):,} samples and {len(names)} variables.",
            "source": "User-uploaded CSV",
            "standardized": True,
            "preprocessing": preprocessing,
            "task": "Human-in-the-loop causal discovery from observational data.",
        },
    )
