"""A bounded, public preview of a dataset, without discovery: a few standardized rows."""
from demo_app_backend.datasets import DatasetBundle


def dataset_preview(bundle: DatasetBundle) -> dict:
    metadata = bundle.metadata.get("column_metadata", {})
    report = bundle.metadata.get("preprocessing", {})
    missing = {item["name"]: item["count"] for item in report.get("imputed_columns", [])}
    return {
        "dataset": {
            "name": bundle.display_name,
            "samples": bundle.samples, "variables": len(bundle.var_names),
            "source_type": bundle.metadata.get("source_type"),
            "preprocessing": report or None,
            "metadata_file": bundle.metadata.get("metadata_file"),
            "column_metadata": metadata,
        },
        "columns": [{
            "id": name, "label": metadata.get(name, {}).get("dag_node", name),
            "description": bundle.descriptions.get(name, ""),
            "missing_count": missing.get(name, 0),
        } for name in bundle.var_names],
        "sample_rows": bundle.X[:5].tolist(),
        "sample_kind": "standardized",
    }
