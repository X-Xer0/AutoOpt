"""API tests: health, auth, validation, upload safety, job lifecycle guards."""

import io
import json

import pytest


def test_health(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_auth_required_when_key_set(client, monkeypatch):
    from autoopt_api.config import settings

    monkeypatch.setattr(settings, "autoopt_api_key", "test-secret-key")
    assert client.get("/api/v1/health").status_code == 200  # exempt
    assert client.get("/api/v1/models").status_code == 401
    assert client.get("/api/v1/models", headers={"X-API-Key": "wrong"}).status_code == 401
    r = client.get("/api/v1/models", headers={"X-API-Key": "test-secret-key"})
    assert r.status_code == 200


def test_register_model_rejects_local_path(client):
    r = client.post("/api/v1/models", json={"hf_model_id": "/etc/passwd"})
    assert r.status_code == 422


def test_dataset_validation(client):
    r = client.post(
        "/api/v1/datasets",
        json={"hf_dataset_id": "glue", "max_sequence_length": -5},
    )
    assert r.status_code == 422

    r = client.post(
        "/api/v1/datasets",
        json={"hf_dataset_id": "glue", "hf_config": "sst2", "text_column": "sentence"},
    )
    assert r.status_code == 201
    assert r.json()["text_column"] == "sentence"


def _tiny_safetensors_bytes() -> bytes:
    import tempfile

    import torch
    from safetensors.torch import save_file

    with tempfile.NamedTemporaryFile(suffix=".safetensors") as f:
        save_file({"w": torch.zeros(2, 2)}, f.name)
        return open(f.name, "rb").read()


def test_upload_traversal_filename_neutralized(client, tmp_path):
    data = _tiny_safetensors_bytes()
    cfg = json.dumps({"model_type": "bert", "architectures": ["BertForSequenceClassification"]}).encode()
    r = client.post(
        "/api/v1/models/upload",
        files={
            "file": ("../../evil.safetensors", io.BytesIO(data), "application/octet-stream"),
            "config_file": ("config.json", io.BytesIO(cfg), "application/json"),
        },
        data={"name": "evil-test"},
    )
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["architecture"] == "BertForSequenceClassification"
    # Nothing escaped the artifact store.
    escaped = tmp_path.parent / "evil.safetensors"
    assert not escaped.exists()
    assert not (tmp_path / "evil.safetensors").exists()


def test_upload_rejects_disallowed_architecture(client):
    data = _tiny_safetensors_bytes()
    cfg = json.dumps({"model_type": "gpt2", "architectures": ["GPT2LMHeadModel"]}).encode()
    r = client.post(
        "/api/v1/models/upload",
        files={
            "file": ("model.safetensors", io.BytesIO(data), "application/octet-stream"),
            "config_file": ("config.json", io.BytesIO(cfg), "application/json"),
        },
        data={"name": "bad-arch"},
    )
    assert r.status_code == 400


def test_upload_rejects_garbage_safetensors(client):
    r = client.post(
        "/api/v1/models/upload",
        files={"file": ("model.safetensors", io.BytesIO(b"not safetensors"), "application/octet-stream")},
        data={"name": "garbage"},
    )
    assert r.status_code == 400


def _seed_job_prereqs(client):
    hw = client.post("/api/v1/hardware-profiles", json={"name": "test-hw"}).json()
    ds = client.post(
        "/api/v1/datasets", json={"hf_dataset_id": "glue", "hf_config": "sst2"}
    ).json()
    return hw, ds


def test_create_job_missing_fk_404(client):
    hw, ds = _seed_job_prereqs(client)
    r = client.post(
        "/api/v1/jobs",
        json={
            "model_id": "nonexistent-model",
            "dataset_id": ds["id"],
            "hardware_profile_id": hw["id"],
        },
    )
    assert r.status_code == 404


def test_create_job_and_cancel_guards(client):
    from sqlmodel import Session

    from autoopt_api.db import engine
    from autoopt_api.models.model import Model, OptimizationJob

    hw, ds = _seed_job_prereqs(client)
    with Session(engine) as s:
        m = Model(hf_model_id="bert-base-uncased", status="VALID")
        s.add(m)
        s.commit()
        s.refresh(m)
        model_id = m.id

    r = client.post(
        "/api/v1/jobs",
        json={
            "model_id": model_id,
            "dataset_id": ds["id"],
            "hardware_profile_id": hw["id"],
            "objective": "smallest",
            "experiment_budget": {"max_candidates": 3, "max_wallclock_minutes": 10},
        },
    )
    assert r.status_code == 201, r.text
    job = r.json()
    assert job["status"] == "QUEUED"

    detail = client.get(f"/api/v1/jobs/{job['id']}").json()
    assert len(detail["candidates"]) == 3

    # First cancel works; second is a409 (already cancelling).
    assert client.post(f"/api/v1/jobs/{job['id']}/cancel").status_code == 202
    assert client.post(f"/api/v1/jobs/{job['id']}/cancel").status_code == 409

    # A completed job cannot be cancelled.
    with Session(engine) as s:
        j = s.get(OptimizationJob, job["id"])
        j.status = "COMPLETED"
        s.commit()
    assert client.post(f"/api/v1/jobs/{job['id']}/cancel").status_code == 409


def test_metrics_unknown_job_404(client):
    assert client.get("/api/v1/jobs/nope/metrics").status_code == 404
    assert client.get("/api/v1/jobs/nope/logs").status_code == 404


@pytest.mark.parametrize("path", ["/api/v1/models", "/api/v1/datasets", "/api/v1/jobs"])
def test_list_endpoints_ok(client, path):
    r = client.get(path)
    assert r.status_code == 200
    assert isinstance(r.json(), list)
