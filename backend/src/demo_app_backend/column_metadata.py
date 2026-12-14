"""Select CSV variables and apply companion labels using original column names."""

from __future__ import annotations

import csv
import io
from dataclasses import replace
from pathlib import Path

from demo_app_backend.csv_upload import MAX_CSV_BYTES
from demo_app_backend.datasets import DatasetBundle


def apply_column_metadata(bundle: DatasetBundle, content: bytes, filename: str) -> DatasetBundle:
    expected = f"{Path(bundle.display_name).stem}_metadata.csv"
    name = Path(filename.replace("\\", "/")).name
    if name != expected:
        raise ValueError(f"Expected metadata file '{expected}', got '{name}'.")
    if len(content) > MAX_CSV_BYTES:
        raise ValueError("Metadata CSV files must be at most 10 MiB.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Metadata CSV must use UTF-8 encoding.") from exc
    reader = csv.reader(io.StringIO(text.rstrip("\r\n"), newline=""), strict=True)
    metadata = {}
    seen = set()
    try:
        headers = [header.strip() for header in next(reader, [])]
        required = {"Column", "DAG node", "Description"}
        if not required.issubset(headers) or len(headers) != len(set(headers)):
            raise ValueError("Metadata CSV requires unique headers: Column, DAG node, Description (Source sweep is optional).")
        for row_number, row in enumerate(reader, start=2):
            if len(row) != len(headers):
                raise ValueError(f"Metadata row {row_number}: expected {len(headers)} fields, got {len(row)}.")
            entry = dict(zip(headers, (value.strip() for value in row)))
            column = entry["Column"]
            if not column or column in seen:
                raise ValueError(f"Metadata row {row_number}: Column must be nonempty and unique ('{column}').")
            seen.add(column)
            # Removed and unrelated columns cannot become graph nodes via metadata.
            if column in bundle.var_names:
                metadata[column] = {
                    "dag_node": entry["DAG node"] or column,
                    "description": entry["Description"] or bundle.descriptions[column],
                    "source_sweep": entry.get("Source sweep", ""),
                }
    except csv.Error as exc:
        raise ValueError(f"Malformed metadata CSV near line {reader.line_num}: {exc}.") from exc

    # Keep data-column order: metadata row order and display labels never reorder X.
    indices = [index for index, column in enumerate(bundle.var_names) if column in metadata]
    names = [bundle.var_names[index] for index in indices]
    excluded = [{"name": column, "reason": "not_in_metadata"}
                for column in bundle.var_names if column not in metadata]
    report = bundle.metadata["preprocessing"]
    dropped = [*report["dropped_columns"], *excluded]
    if len(names) < 2:
        removed = "; ".join(f"{item['name']} ({item['reason'].replace('_', ' ')})" for item in dropped)
        raise ValueError(
            f"Metadata selection left {len(names)} usable numeric columns; at least 2 are required. "
            "List at least two usable data columns in the metadata Column field. "
            f"Dropped columns: {removed}."
        )
    metadata = {column: metadata[column] for column in names}
    return replace(
        bundle,
        X=bundle.X[:, indices].copy(),
        var_names=names,
        descriptions={column: entry["description"] for column, entry in metadata.items()},
        metadata={
            **bundle.metadata,
            "summary": f"Uploaded observational data with {bundle.X.shape[0]:,} samples and {len(names)} variables.",
            "preprocessing": {
                **report,
                "output_columns": len(names),
                "dropped_columns": dropped,
                "imputed_columns": [item for item in report["imputed_columns"] if item["name"] in metadata],
                "standardized_columns": names,
            },
            "metadata_file": name,
            "column_metadata": metadata,
        },
    )
