import datetime
import json
import os
from typing import Any


def build_manifest(
    candidate_id: str,
    model_id: str,
    model_revision: str,
    dataset_id: str,
    plugin_id: str,
    hyperparameters: dict[str, Any],
    export_format: str,
    artifact_checksums: list[str],
    metrics: dict[str, Any],
    runtime_backend: str,
    hardware_info: dict[str, Any],
) -> dict[str, Any]:
    manifest = {
        "autoopt_version": "0.1.0",
        "candidate_id": candidate_id,
        "model": {
            "hf_model_id": model_id,
            "revision": model_revision,
        },
        "dataset": {
            "id": dataset_id,
        },
        "plugin": {
            "id": plugin_id,
            "hyperparameters": hyperparameters,
        },
        "export": {
            "format": export_format,
            "runtime_backend": runtime_backend,
        },
        "artifacts": {
            "checksums_sha256": artifact_checksums,
        },
        "metrics": metrics,
        "environment": {
            "python_version": __import__("platform").python_version(),
            "os": __import__("platform").system(),
            "cpu_model": __import__("platform").processor(),
        },
        "hardware": hardware_info,
        "generated_at": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    return manifest


def save_manifest(manifest: dict[str, Any], output_path: str) -> str:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    return output_path
