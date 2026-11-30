"""
backend.tests.test_api
~~~~~~~~~~~~~~~~~~~~~~

Integration and unit test suite for the FastAPI Orchestration Gateway:
  - System health check & style LoRA registry listing
  - Full E2E asynchronous pipeline (Video/Shell -> Layout -> Assembly) with Celery eager mode
  - Layout update endpoint:
      * Deterministic rejection of overlapping furniture collisions
      * Acceptance of valid moves + UserEditLog telemetry recording
  - Photorealistic render endpoint:
      * Uploading depth & normal buffers
      * Executing mock FLUX render and verifying SSIM >= 0.75
  - WebSocket job status streaming
  - 404 error handling for non-existent projects/jobs
"""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path
from typing import Generator

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import backend.app.db as app_db
import backend.app.routers.jobs as jobs_router
import backend.app.tasks as app_tasks
from backend.app.config import settings
from backend.app.main import app
from backend.app.models import Project, Job, UserEditLog
from shared.schemas import FurnitureCategory, FurnitureItem, RoomShell, SceneGraph


@pytest.fixture(scope="session")
def test_setup():
    """
    Configure isolated test environment with temporary SQLite DB and artifacts dir.
    """
    temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    temp_path = Path(temp_dir.name)

    db_path = temp_path / "test_studio.db"
    artifacts_path = temp_path / "artifacts"
    artifacts_path.mkdir(parents=True, exist_ok=True)

    # Override settings
    settings.DATABASE_URL = f"sqlite:///{db_path}"
    settings.ARTIFACTS_DIR = artifacts_path
    settings.STORAGE_BACKEND = "local"
    settings.USE_MOCK_BACKENDS = True
    settings.CELERY_TASK_ALWAYS_EAGER = True

    # Rebind SQLAlchemy engine and sessionmakers to the test DB
    test_engine = create_engine(
        settings.DATABASE_URL,
        connect_args={"check_same_thread": False},
    )
    test_session = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    app_db.engine = test_engine
    app_db.SessionLocal = test_session
    app_tasks.SessionLocal = test_session
    jobs_router.SessionLocal = test_session

    # Initialize all database tables
    app_db.init_db()

    # Reset worker singletons
    app_tasks._RECONSTRUCTOR = None
    app_tasks._LAYOUT_AGENT = None
    app_tasks._ASSET_RETRIEVER = None
    app_tasks._RENDER_BACKEND = None
    app_tasks._FIDELITY_VERIFIER = None

    yield {
        "temp_path": temp_path,
        "db_path": db_path,
        "artifacts_path": artifacts_path,
        "session_maker": test_session,
    }

    test_engine.dispose()
    temp_dir.cleanup()


@pytest.fixture
def client(test_setup) -> Generator[TestClient, None, None]:
    """Yield a FastAPI TestClient configured for the test DB."""
    with TestClient(app) as c:
        yield c


def _create_synthetic_buffers() -> tuple[io.BytesIO, io.BytesIO]:
    """Create 1024x1024 depth and normal PNG images with high-contrast features."""
    w, h = 1024, 1024

    # 1. Depth image (near = bright, far = dark)
    depth_img = Image.new("L", (w, h), color=80)
    d_draw = ImageDraw.Draw(depth_img)
    # Draw floor and room walls
    d_draw.rectangle([100, 100, 924, 924], fill=180, outline=240, width=4)
    d_draw.rectangle([300, 300, 700, 700], fill=220, outline=255, width=4)

    depth_buf = io.BytesIO()
    depth_img.save(depth_buf, format="PNG")
    depth_buf.seek(0)

    # 2. Normal image (RGB representation of surface normals)
    norm_img = Image.new("RGB", (w, h), color=(128, 128, 255))
    n_draw = ImageDraw.Draw(norm_img)
    # Distinct colored panels for wall faces
    n_draw.rectangle([100, 100, 924, 924], fill=(255, 128, 128), outline=(0, 255, 128), width=4)
    n_draw.rectangle([300, 300, 700, 700], fill=(128, 255, 128), outline=(255, 0, 128), width=4)

    norm_buf = io.BytesIO()
    norm_img.save(norm_buf, format="PNG")
    norm_buf.seek(0)

    return depth_buf, norm_buf


# ── System / Health Tests ─────────────────────────────────────────────────

def test_health_check(client: TestClient):
    """Verify system health endpoint returns 200 and correct configuration."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["storage_backend"] == "local"
    assert data["mock_backends"] is True
    assert data["celery_eager"] is True


def test_list_styles(client: TestClient):
    """Verify available Style LoRA models endpoint."""
    response = client.get("/api/v1/styles")
    assert response.status_code == 200
    styles = response.json().get("styles", [])
    assert len(styles) >= 4

    style_ids = [s["style_id"] for s in styles]
    assert "japandi" in style_ids
    assert "contemporary_indian" in style_ids
    assert "minimalist_modern" in style_ids
    assert "industrial" in style_ids

    for s in styles:
        assert s["recommended_scale"] <= 0.75
        assert len(s["trigger_token"]) > 0


# ── End-to-End Project Creation & Full Pipeline ────────────────────────────

def test_full_e2e_pipeline_flow(client: TestClient, test_setup):
    """
    Test complete lifecycle:
      1. POST /api/v1/projects triggers full pipeline (Stages 1->2->3) synchronously.
      2. Verify Job and Project rows reach 'completed' state.
      3. Verify 3D assets (room_shell.glb, assembled_room.glb, scene_manifest.json) exist.
      4. Verify GET /api/v1/projects/{id} returns the full scene graph.
    """
    resp = client.post(
        "/api/v1/projects",
        data={
            "name": "Luxury Penthouse Living Room",
            "ceiling_height_m": 2.8,
            "style_prompt": "Warm minimalist interior with natural oak and neutral linen",
        },
    )
    assert resp.status_code == 202
    body = resp.json()
    project_id = body["project_id"]
    job_id = body["job_id"]
    assert project_id.startswith("proj_")
    assert job_id.startswith("job_")

    # In eager mode, Celery task has already completed
    # Verify job status via GET /api/v1/jobs/{id}
    job_resp = client.get(f"/api/v1/jobs/{job_id}")
    assert job_resp.status_code == 200
    job_data = job_resp.json()
    assert job_data["status"] == "completed"
    assert job_data["progress_pct"] == 100
    assert job_data["result_uri"].endswith(".glb")
    assert job_data["metadata"]["num_furniture"] >= 1
    assert job_data["metadata"]["total_triangles"] > 0

    # Verify project status via GET /api/v1/projects/{id}
    proj_resp = client.get(f"/api/v1/projects/{project_id}")
    assert proj_resp.status_code == 200
    proj_data = proj_resp.json()
    assert proj_data["status"] == "completed"
    assert proj_data["room_shell_uri"].endswith(".glb")
    assert proj_data["assembled_glb_uri"].endswith(".glb")
    assert proj_data["manifest_uri"].endswith("_manifest.json")

    # Verify scene graph
    scene_graph = proj_data["scene_graph"]
    assert scene_graph is not None
    assert len(scene_graph["furniture"]) >= 1
    assert abs(scene_graph["room"]["ceiling_height"] - 2.8) < 0.1

    # Verify generated physical files exist in artifacts directory
    artifacts_dir = test_setup["artifacts_path"]
    proj_artifacts = artifacts_dir / project_id
    assert proj_artifacts.exists()
    assert any(proj_artifacts.glob("*.glb"))
    assert any(proj_artifacts.glob("*_manifest.json"))


# ── Interactive 3D Viewer Layout Updates (Stage 2 Re-verification) ────────

def test_layout_update_collision_rejection(client: TestClient):
    """
    Ensure the gateway rejects furniture edits that introduce geometric collisions,
    returning detailed violation diagnostics without modifying the database.
    """
    # 1. Create a project
    create_resp = client.post(
        "/api/v1/projects",
        data={
            "name": "Collision Test Room",
            "ceiling_height_m": 2.8,
            "style_prompt": "Contemporary style",
        },
    )
    assert create_resp.status_code == 202
    project_id = create_resp.json()["project_id"]

    # 2. Get the valid scene graph
    proj_resp = client.get(f"/api/v1/projects/{project_id}")
    scene_graph = proj_resp.json()["scene_graph"]
    furniture = scene_graph["furniture"]
    assert len(furniture) >= 2

    # 3. Deliberately move item 1 directly on top of item 0 (collision!)
    colliding_furniture = list(furniture)
    colliding_furniture[1]["x"] = colliding_furniture[0]["x"]
    colliding_furniture[1]["z"] = colliding_furniture[0]["z"]

    patch_resp = client.patch(
        f"/api/v1/projects/{project_id}/layout",
        json={"furniture": colliding_furniture},
    )
    assert patch_resp.status_code == 200
    patch_data = patch_resp.json()
    assert patch_data["verified"] is False
    assert "rejected" in patch_data["message"].lower()
    assert len(patch_data["violations"]) > 0

    rules_violated = [v["rule"] for v in patch_data["violations"]]
    assert "pairwise_collision" in rules_violated


def test_layout_update_valid_move_and_flywheel_telemetry(client: TestClient, test_setup):
    """
    Ensure valid layout adjustments:
      1. Pass Stage 2 verification (verified = True).
      2. Record diffs to the UserEditLog table (for Stage 2 fine-tuning flywheel).
      3. Trigger re-assembly of assembled_room.glb and scene_manifest.json.
    """
    create_resp = client.post(
        "/api/v1/projects",
        data={
            "name": "Flywheel Test Room",
            "ceiling_height_m": 2.8,
            "style_prompt": "Minimalist style",
        },
    )
    project_id = create_resp.json()["project_id"]

    # Get current scene graph
    proj_resp = client.get(f"/api/v1/projects/{project_id}")
    scene_graph = proj_resp.json()["scene_graph"]
    furniture = scene_graph["furniture"]

    # Nudge the bed slightly along X (e.g. 2.5 -> 2.6) while maintaining bounds and clearance
    updated_furniture = [dict(item) for item in furniture]
    bed_item = next(item for item in updated_furniture if item["category"] == "bed")
    old_x = bed_item["x"]
    new_x = round(old_x + 0.02, 2)
    bed_item["x"] = new_x

    patch_resp = client.patch(
        f"/api/v1/projects/{project_id}/layout",
        json={"furniture": updated_furniture},
    )
    assert patch_resp.status_code == 200
    patch_data = patch_resp.json()
    assert patch_data["verified"] is True
    assert patch_data["assembled_glb_uri"] is not None
    assert patch_data["manifest_uri"] is not None

    # Verify UserEditLog has recorded the edit
    session_maker = test_setup["session_maker"]
    with session_maker() as db:
        logs = db.query(UserEditLog).filter(UserEditLog.project_id == project_id).all()
        assert len(logs) == 1
        log = logs[0]
        assert log.item_id == bed_item["id"]
        old_tf = json.loads(log.old_transform)
        new_tf = json.loads(log.new_transform)
        assert old_tf["x"] == old_x
        assert new_tf["x"] == new_x


# ── Photorealistic Render Pipeline (Stage 4) ──────────────────────────────

def test_photoreal_render_pipeline(client: TestClient):
    """
    Test Stage 4 photorealistic render dispatch:
      1. Upload synthetic depth & normal camera buffers from React Three Fiber.
      2. Process mock FLUX rendering.
      3. Verify SSIM structural fidelity check passes (SSIM >= 0.75).
      4. Inspect completed job and result URI.
    """
    # 1. Create a project
    create_resp = client.post(
        "/api/v1/projects",
        data={"name": "Render Test Room", "ceiling_height_m": 2.8},
    )
    project_id = create_resp.json()["project_id"]

    # 2. Upload synthetic depth and normal buffers
    depth_buf, norm_buf = _create_synthetic_buffers()

    render_resp = client.post(
        f"/api/v1/projects/{project_id}/render",
        files={
            "depth_map": ("depth_buffer.png", depth_buf, "image/png"),
            "normal_map": ("normal_buffer.png", norm_buf, "image/png"),
        },
        data={
            "style_id": "japandi",
            "prompt": "Morning sunlight entering through tall windows onto light wooden floor",
            "width": 1024,
            "height": 1024,
        },
    )
    assert render_resp.status_code == 202
    body = render_resp.json()
    render_job_id = body["job_id"]
    assert render_job_id.startswith("render_")

    # In eager mode, render job completes synchronously
    job_resp = client.get(f"/api/v1/jobs/{render_job_id}")
    assert job_resp.status_code == 200
    job_data = job_resp.json()
    assert job_data["status"] == "completed"
    assert job_data["progress_pct"] == 100
    assert job_data["result_uri"].endswith(".png")

    # Verify structural fidelity verification metadata
    meta = job_data["metadata"]
    assert meta["fidelity_passed"] is True
    assert meta["ssim_score"] >= 0.75
    assert meta["render_time_sec"] >= 0.0


# ── WebSocket Job Status Updates ──────────────────────────────────────────

def test_websocket_job_updates_completed_job(client: TestClient):
    """
    Verify WebSocket pushes status messages for a completed job and closes cleanly.
    """
    create_resp = client.post(
        "/api/v1/projects",
        data={"name": "WebSocket Test Room", "ceiling_height_m": 2.8},
    )
    job_id = create_resp.json()["job_id"]

    with client.websocket_connect(f"/ws/jobs/{job_id}") as ws:
        msg = ws.receive_json()
        assert msg["job_id"] == job_id
        assert msg["status"] == "completed"
        assert msg["progress_pct"] == 100


def test_websocket_job_updates_nonexistent_job(client: TestClient):
    """
    Verify WebSocket for an unknown job ID returns an error and closes.
    """
    with client.websocket_connect("/ws/jobs/job_nonexistent_999") as ws:
        msg = ws.receive_json()
        assert "error" in msg
        assert "not found" in msg["error"].lower()


# ── Error Handling Tests ──────────────────────────────────────────────────

def test_project_not_found(client: TestClient):
    """Verify 404 responses for non-existent project queries."""
    resp = client.get("/api/v1/projects/proj_nonexistent_123")
    assert resp.status_code == 404

    patch_resp = client.patch(
        "/api/v1/projects/proj_nonexistent_123/layout",
        json={"furniture": []},
    )
    assert patch_resp.status_code == 404

    depth_buf, norm_buf = _create_synthetic_buffers()
    render_resp = client.post(
        "/api/v1/projects/proj_nonexistent_123/render",
        files={
            "depth_map": ("depth.png", depth_buf, "image/png"),
            "normal_map": ("normal.png", norm_buf, "image/png"),
        },
        data={"style_id": "japandi"},
    )
    assert render_resp.status_code == 404


def test_job_not_found(client: TestClient):
    """Verify 404 response for non-existent job queries."""
    resp = client.get("/api/v1/jobs/job_nonexistent_123")
    assert resp.status_code == 404
