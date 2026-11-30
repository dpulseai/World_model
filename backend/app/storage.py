"""
backend.app.storage
~~~~~~~~~~~~~~~~~~~

Storage client abstraction for local filesystem and S3/Cloudflare R2:
  - LocalStorageClient: writes artifacts to ./artifacts/{project_id}/...
  - S3StorageClient: writes to S3/R2 bucket using boto3.
"""

from __future__ import annotations

import logging
import shutil
from abc import ABC, abstractmethod
from pathlib import Path

from backend.app.config import settings

logger = logging.getLogger(__name__)


class StorageClient(ABC):
    """Abstract interface for asset and file persistence."""

    @abstractmethod
    def save_bytes(self, project_id: str, relative_path: str, data: bytes) -> str:
        """Save raw bytes and return the access URI/URL."""
        ...

    @abstractmethod
    def save_file(self, project_id: str, relative_path: str, src_path: str | Path) -> str:
        """Copy/upload an existing file on disk and return the access URI/URL."""
        ...

    @abstractmethod
    def get_file_bytes(self, uri: str) -> bytes:
        """Retrieve raw file bytes from URI."""
        ...

    @abstractmethod
    def get_local_path(self, uri: str) -> Path:
        """Return a local Path to the resource (downloading if remote)."""
        ...

    @abstractmethod
    def exists(self, uri: str) -> bool:
        """Check if URI exists."""
        ...


class LocalStorageClient(StorageClient):
    """
    Local filesystem storage client.
    Serves files out of `settings.ARTIFACTS_DIR` (mounted to `/artifacts` in FastAPI).
    """

    def __init__(self, base_dir: Path | str | None = None):
        self.base_dir = Path(base_dir or settings.ARTIFACTS_DIR).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_target(self, project_id: str, relative_path: str) -> Path:
        clean_rel = relative_path.lstrip("/\\")
        target = self.base_dir / project_id / clean_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def save_bytes(self, project_id: str, relative_path: str, data: bytes) -> str:
        clean_rel = relative_path.lstrip("/\\")
        target = self._resolve_target(project_id, relative_path)
        with open(target, "wb") as f:
            f.write(data)
        uri = f"/artifacts/{project_id}/{clean_rel}"
        logger.info(f"Saved {len(data):,} bytes -> {target} ({uri})")
        return uri

    def save_file(self, project_id: str, relative_path: str, src_path: str | Path) -> str:
        clean_rel = relative_path.lstrip("/\\")
        src = Path(src_path)
        target = self._resolve_target(project_id, relative_path)
        shutil.copy2(src, target)
        uri = f"/artifacts/{project_id}/{clean_rel}"
        logger.info(f"Copied file {src.name} -> {target} ({uri})")
        return uri

    def get_file_bytes(self, uri: str) -> bytes:
        path = self.get_local_path(uri)
        with open(path, "rb") as f:
            return f.read()

    def get_local_path(self, uri: str) -> Path:
        # If uri starts with /artifacts/
        if uri.startswith("/artifacts/"):
            rel = uri[len("/artifacts/"):]
            return self.base_dir / rel
        # If absolute path
        p = Path(uri)
        if p.is_absolute():
            return p
        clean_uri = uri.lstrip("/\\")
        return self.base_dir / clean_uri

    def exists(self, uri: str) -> bool:
        try:
            return self.get_local_path(uri).exists()
        except Exception:
            return False


class S3StorageClient(StorageClient):
    """
    Boto3-compatible S3 / Cloudflare R2 storage client.
    """

    def __init__(
        self,
        bucket: str = settings.S3_BUCKET,
        endpoint_url: str | None = settings.S3_ENDPOINT_URL,
        access_key: str | None = settings.S3_ACCESS_KEY_ID,
        secret_key: str | None = settings.S3_SECRET_ACCESS_KEY,
        region: str = settings.S3_REGION_NAME,
        local_cache_dir: Path | str = "./artifacts/s3_cache",
    ):
        self.bucket = bucket
        self.local_cache = Path(local_cache_dir)
        self.local_cache.mkdir(parents=True, exist_ok=True)
        import boto3

        self.s3 = boto3.client(
            "s3",
            endpoint_url=endpoint_url,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region,
        )

    def save_bytes(self, project_id: str, relative_path: str, data: bytes) -> str:
        clean_rel = relative_path.lstrip("/\\")
        key = f"{project_id}/{clean_rel}"
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data)
        return f"s3://{self.bucket}/{key}"

    def save_file(self, project_id: str, relative_path: str, src_path: str | Path) -> str:
        clean_rel = relative_path.lstrip("/\\")
        key = f"{project_id}/{clean_rel}"
        self.s3.upload_file(str(src_path), self.bucket, key)
        return f"s3://{self.bucket}/{key}"

    def get_file_bytes(self, uri: str) -> bytes:
        key = uri.replace(f"s3://{self.bucket}/", "")
        obj = self.s3.get_object(Bucket=self.bucket, Key=key)
        return obj["Body"].read()

    def get_local_path(self, uri: str) -> Path:
        key = uri.replace(f"s3://{self.bucket}/", "")
        local_target = self.local_cache / key
        local_target.parent.mkdir(parents=True, exist_ok=True)
        if not local_target.exists():
            self.s3.download_file(self.bucket, key, str(local_target))
        return local_target

    def exists(self, uri: str) -> bool:
        key = uri.replace(f"s3://{self.bucket}/", "")
        try:
            self.s3.head_object(Bucket=self.bucket, Key=key)
            return True
        except Exception:
            return False


def get_storage_client() -> StorageClient:
    """Factory function returning the configured storage client."""
    if settings.STORAGE_BACKEND == "s3":
        return S3StorageClient()
    return LocalStorageClient()
