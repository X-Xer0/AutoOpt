"""Security unit tests: artifact-store traversal, allowlist, manifest."""

import os

import pytest


def test_local_store_traversal_rejected():
    from autoopt_ml.export.artifact_store import LocalFSBackend

    backend = LocalFSBackend("/tmp/autoopt-test-store")
    with pytest.raises(ValueError):
        backend.store("/etc/hosts", "../../evil.txt")
    with pytest.raises(ValueError):
        backend.retrieve_path("../autoopt-test-store_evil/secret")
    with pytest.raises(ValueError):
        backend.delete("../../etc")
    with pytest.raises(ValueError):
        backend.exists("/absolute/path")


def test_local_store_roundtrip(tmp_path):
    from autoopt_ml.export.artifact_store import LocalFSBackend

    backend = LocalFSBackend(str(tmp_path))
    src = tmp_path / "src.txt"
    src.write_text("hello")
    stored = backend.store(str(src), "a/b.txt")
    assert os.path.exists(stored)
    assert backend.retrieve_bytes("a/b.txt") == b"hello"
    assert backend.exists("a/b.txt")
    backend.delete("a/b.txt")
    assert not backend.exists("a/b.txt")


def test_allowlist_exact_match():
    from autoopt_ml.security.model_allowlist import is_architecture_allowed

    assert is_architecture_allowed("bert")
    assert is_architecture_allowed("distilbert")
    assert not is_architecture_allowed("gpt2")
    assert not is_architecture_allowed("bert-evil")
    assert not is_architecture_allowed("BERT")  # fail-closed on case
    assert not is_architecture_allowed("")


def test_manifest_bare_filename(tmp_path, monkeypatch):
    from autoopt_ml.export.manifest import save_manifest

    monkeypatch.chdir(tmp_path)
    save_manifest({"candidate_id": "x"}, "manifest.json")
    assert (tmp_path / "manifest.json").exists()
