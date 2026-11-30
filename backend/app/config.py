"""
backend.app.config
~~~~~~~~~~~~~~~~~~

Central environment-driven configuration using Pydantic Settings.
"""

from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Storage ─────────────────────────────────────────────────────────
    STORAGE_BACKEND: str = "local"  # 'local' or 's3'
    ARTIFACTS_DIR: Path = Path("./artifacts")

    # Cloudflare R2 / AWS S3 settings
    S3_BUCKET: str = "interior-model-assets"
    S3_ENDPOINT_URL: str | None = None  # e.g. https://<account_id>.r2.cloudflarestorage.com
    S3_ACCESS_KEY_ID: str | None = None
    S3_SECRET_ACCESS_KEY: str | None = None
    S3_REGION_NAME: str = "auto"

    # ── Database ────────────────────────────────────────────────────────
    DATABASE_URL: str = "sqlite:///./data/interior_studio.db"

    # ── Celery / Redis ──────────────────────────────────────────────────
    REDIS_URL: str = "redis://localhost:6379/0"
    CELERY_TASK_ALWAYS_EAGER: bool = True  # True for sync/CI testing, False for worker daemon

    # ── AI Model Configuration ──────────────────────────────────────────
    USE_MOCK_BACKENDS: bool = True  # True for CPU/CI testing without GPU
    BFL_API_KEY: str = ""
    OPENAI_API_BASE: str = "http://localhost:8000/v1"

    # ── Web Gateway ─────────────────────────────────────────────────────
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "*",
    ]


settings = Settings()
