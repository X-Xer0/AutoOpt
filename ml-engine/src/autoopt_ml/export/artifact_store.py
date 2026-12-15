"""ArtifactStore - local filesystem + S3/R2 cloud backends."""

import io
import os
import shutil
import threading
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


class S3Backend:
    def __init__(
        self,
        endpoint_url: str,
        access_key: str,
        secret_key: str,
        bucket: str,
        region: str = "auto",
    ):
        self.endpoint_url = endpoint_url
        self.access_key = access_key
        self.secret_key = secret_key
        self.bucket = bucket
        self.region = region
        self._client = None
        self._lock = threading.Lock()

    @property
    def client(self):
        if self._client is None:
            with self._lock:
                if self._client is None:
                    import boto3

                    self._client = boto3.client(
                        "s3",
                        endpoint_url=self.endpoint_url,
                        aws_access_key_id=self.access_key,
                        aws_secret_access_key=self.secret_key,
                        region_name=self.region,
                    )
        return self._client

    def store(self, source_path: str, destination_key: str) -> str:
        if os.path.isdir(source_path):
            for root, _, files in os.walk(source_path):
                for fname in files:
                    fpath = os.path.join(root, fname)
                    rel = Path(os.path.relpath(fpath, source_path)).as_posix()
                    self.client.upload_file(
                        fpath, self.bucket, f"{destination_key}/{rel}"
                    )
        else:
            self.client.upload_file(source_path, self.bucket, destination_key)
        return f"s3://{self.bucket}/{destination_key}"

    def retrieve_path(self, key: str) -> str:
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.basename(key)) as tmp:
            self.client.download_file(self.bucket, key, tmp.name)
            return tmp.name

    def retrieve_bytes(self, key: str) -> bytes:
        buf = io.BytesIO()
        self.client.download_fileobj(self.bucket, key, buf)
        return buf.getvalue()

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key)

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
            return True
        except Exception:  # noqa: BLE001
            return False

    def generate_download_url(self, key: str, expires_in: int = 3600) -> str:
        return self.client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self.bucket, "Key": key},
            ExpiresIn=expires_in,
        )


class ArtifactStore:
    def __init__(self, backend: ArtifactBackend):
        self.backend = backend

    def store(self, source_path: str, destination_key: str) -> str:
        return self.backend.store(source_path, destination_key)

    def get_path(self, key: str) -> str:
        return self.backend.retrieve_path(key)

    def get_bytes(self, key: str) -> bytes:
        return self.backend.retrieve_bytes(key)

    def delete(self, key: str) -> None:
        self.backend.delete(key)

    def exists(self, key: str) -> bool:
        return self.backend.exists(key)

    def download_url(self, key: str, expires_in: int = 3600) -> str:
        return self.backend.generate_download_url(key, expires_in)
