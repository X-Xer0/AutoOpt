"""Artifact storage - local filesystem only (local-host deployment)."""

import os
import shutil
from pathlib import Path
from typing import Protocol


class ArtifactBackend(Protocol):
    def store(self, source_path: str, destination_key: str) -> str:
        ...
    def retrieve_path(self, key: str) -> str:
        ...
    def retrieve_bytes(self, key: str) -> bytes:
        ...
    def delete(self, key: str) -> None:
        ...
    def exists(self, key: str) -> bool:
        ...
    def generate_download_url(self, key: str, expires_in: int = 3600) -> str:
        ...


class LocalFSBackend:
    def __init__(self, base_path: str):
        self.base_path = Path(base_path).resolve()
        self.base_path.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        """Resolve a key inside the base dir or raise (traversal-proof)."""
        if not key or Path(key).is_absolute():
            raise ValueError(f"Invalid artifact key: {key!r}")
        resolved = (self.base_path / key).resolve()
        if not resolved.is_relative_to(self.base_path):
            raise ValueError(f"Path traversal detected: {key}")
        return resolved

    def store(self, source_path: str, destination_key: str) -> str:
        dest = self._resolve(destination_key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if os.path.isdir(source_path):
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(source_path, dest)
        else:
            shutil.copy2(source_path, dest)
        return str(dest)

    def retrieve_path(self, key: str) -> str:
        return str(self._resolve(key))

    def retrieve_bytes(self, key: str) -> bytes:
        path = self.retrieve_path(key)
        with open(path, "rb") as f:
            return f.read()

    def delete(self, key: str) -> None:
        path = self._resolve(key)
        if path.exists():
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()

    def exists(self, key: str) -> bool:
        return self._resolve(key).exists()

    def generate_download_url(self, key: str, expires_in: int = 3600) -> str:
        return key


