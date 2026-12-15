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
    artifact_checksums: list[str | dict[str, Any]],
    metrics: dict[str, Any],
    runtime_backend: str,
    hardware_info: dict[str, Any],
) -> dict[str, Any]:
    try:
        from importlib.metadata import version

        autoopt_version = version("autoopt-ml")
    except Exception:  # noqa: BLE001
        autoopt_version = "0.1.0"
    artifacts = [
        entry if isinstance(entry, dict) else {"sha256": entry}
        for entry in artifact_checksums
    ]
    manifest = {
        "autoopt_version": autoopt_version,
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
        "artifacts": artifacts,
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
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    return output_path
