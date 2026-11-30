"""
backend.app.main
~~~~~~~~~~~~~~~~

FastAPI Gateway entrypoint for Interior Studio B2B SaaS platform.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.config import settings
from backend.app.db import init_db
from backend.app.routers import jobs, projects, styles, worlds

logger = logging.getLogger("backend.app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: ensure artifacts directory exists and DB tables are created
    artifacts_dir = Path(settings.ARTIFACTS_DIR).resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    init_db()
    logger.info(f"Interior Studio API initialized. Artifacts directory: {artifacts_dir}")
    yield
    # Shutdown
    logger.info("Interior Studio API shutting down.")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Interior Studio 3D AI Gateway",
        description=(
            "B2B SaaS Backend Gateway for Smartphone Video-to-3D Interior Design, "
            "Neuro-Symbolic Layout Verification, and 4K Photorealistic FLUX Renders."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount static artifacts directory
    artifacts_dir = Path(settings.ARTIFACTS_DIR).resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/artifacts", StaticFiles(directory=str(artifacts_dir)), name="artifacts")

    # Include API Routers
    app.include_router(projects.router)
    app.include_router(jobs.router)
    app.include_router(styles.router)
    app.include_router(worlds.router)

    @app.get("/health", tags=["system"])
    def health_check():
        return {
            "status": "healthy",
            "storage_backend": settings.STORAGE_BACKEND,
            "mock_backends": settings.USE_MOCK_BACKENDS,
            "celery_eager": settings.CELERY_TASK_ALWAYS_EAGER,
        }

    @app.get("/gpu-health", tags=["system"])
    def gpu_health_check():
        import urllib.request
        try:
            with urllib.request.urlopen("http://127.0.0.1:30000/health", timeout=1.5) as r:
                return {"online": r.status == 200}
        except Exception:
            return {"online": False}

    return app


app = create_app()
