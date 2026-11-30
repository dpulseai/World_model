"""
backend.app.routers.projects
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

FastAPI endpoints for interior design projects:
  - POST /api/v1/projects: create project & enqueue reconstruction + layout pipeline.
  - GET /api/v1/projects/{id}: retrieve project status, scene graph, and 3D assets.
  - PATCH /api/v1/projects/{id}/layout: interactive 3D viewer updates with real-time
    Stage 2 geometry re-verification + UserEditLog telemetry for AI flywheel.
  - POST /api/v1/projects/{id}/render: enqueue Stage 4 photorealistic render.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
    status,
)
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.db import get_db
from backend.app.models import Job, Project, UserEditLog
from backend.app.storage import get_storage_client
from backend.app.tasks import run_full_room_pipeline, run_photoreal_render
from shared.schemas import FurnitureItem, SceneGraph
from pipelines.stage2_layout.geometry_verifier import verify_scene
from pipelines.stage3_assets.scene_assembler import SceneAssembler

router = APIRouter(prefix="/api/v1/projects", tags=["projects"])


# ── Request / Response Schemas ─────────────────────────────────────────────

class ProjectCreateResponse(BaseModel):
    project_id: str
    job_id: str
    status: str
    message: str


class LayoutUpdateRequest(BaseModel):
    furniture: list[FurnitureItem] = Field(..., description="Updated furniture list with new coordinates/rotations.")


class LayoutUpdateResponse(BaseModel):
    verified: bool
    message: str
    assembled_glb_uri: str | None = None
    manifest_uri: str | None = None
    violations: list[dict[str, Any]] = Field(default_factory=list)


# ── Endpoints ──────────────────────────────────────────────────────────────

@router.post("", response_model=ProjectCreateResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_project(
    name: str = Form("Downtown Apartment Living Room"),
    ceiling_height_m: float = Form(2.8),
    style_prompt: str = Form("Modern warm minimalist interior with oak finishes"),
    video: UploadFile | None = File(None),
    db: Session = Depends(get_db),
):
    """
    Create a new project and enqueue the end-to-end 3D reconstruction and layout pipeline.
    """
    project_id = f"proj_{uuid.uuid4().hex[:10]}"
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    storage = get_storage_client()

    # Save uploaded video if present
    video_uri: str | None = None
    if video and video.filename:
        video_bytes = await video.read()
        ext = Path(video.filename).suffix or ".mp4"
        video_uri = storage.save_bytes(project_id, f"walkthrough{ext}", video_bytes)

    # 1. Create durable Project row
    project = Project(
        project_id=project_id,
        name=name,
        status="processing",
        ceiling_height_m=ceiling_height_m,
        style_prompt=style_prompt,
        video_uri=video_uri,
    )
    db.add(project)

    # 2. Create durable Job row
    job = Job(
        job_id=job_id,
        project_id=project_id,
        job_type="full_pipeline",
        status="queued",
        progress_pct=0,
        stage_message="Job queued for processing",
    )
    db.add(job)
    db.commit()

    # 3. Enqueue Celery task (runs synchronously in eager/CI mode)
    run_full_room_pipeline.delay(
        project_id=project_id,
        video_uri=video_uri,
        ceiling_height_m=ceiling_height_m,
        style_prompt=style_prompt,
        job_id=job_id,
    )

    return ProjectCreateResponse(
        project_id=project_id,
        job_id=job_id,
        status="queued",
        message="Room pipeline enqueued successfully",
    )


@router.get("/{project_id}")
def get_project(project_id: str, db: Session = Depends(get_db)):
    """
    Retrieve project details, scene graph, and 3D asset URIs.
    """
    project = db.query(Project).filter(Project.project_id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found")

    scene_data = None
    if project.scene_graph_json:
        try:
            scene_data = json.loads(project.scene_graph_json)
        except Exception:
            scene_data = None

    return {
        "project_id": project.project_id,
        "name": project.name,
        "status": project.status,
        "ceiling_height_m": project.ceiling_height_m,
        "style_prompt": project.style_prompt,
        "room_shell_uri": project.room_shell_uri,
        "room_shell_json_uri": project.room_shell_json_uri,
        "assembled_glb_uri": project.assembled_glb_uri,
        "manifest_uri": project.manifest_uri,
        "scene_graph": scene_data,
        "created_at": project.created_at.isoformat() if project.created_at else None,
        "updated_at": project.updated_at.isoformat() if project.updated_at else None,
    }


@router.patch("/{project_id}/layout", response_model=LayoutUpdateResponse)
def update_layout(
    project_id: str,
    update_req: LayoutUpdateRequest,
    db: Session = Depends(get_db),
):
    """
    Update furniture positions from the React Three Fiber 3D viewer:
      1. Re-validates layout using Stage 2 deterministic geometry verifier.
      2. Rejects collisions or clearance violations (returning human-readable errors).
      3. If verified, logs the diff to UserEditLog for Stage 2 fine-tuning flywheel.
      4. Re-assembles assembled_room.glb & scene_manifest.json with updated transforms.
    """
    project = db.query(Project).filter(Project.project_id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found")

    if not project.scene_graph_json:
        raise HTTPException(status_code=400, detail="Project does not have an initial scene graph to update.")

    current_scene_dict = json.loads(project.scene_graph_json)
    current_scene = SceneGraph(**current_scene_dict)

    # Build candidate scene with updated furniture
    candidate_scene = SceneGraph(
        room=current_scene.room,
        furniture=update_req.furniture,
        style_prompt=current_scene.style_prompt,
        version=current_scene.version + 1,
    )

    # 1. Geometry verification check
    v_res = verify_scene(candidate_scene)
    if not v_res.passed:
        violations_data = [
            {"rule": v.rule, "item_ids": v.item_ids, "message": v.message}
            for v in v_res.violations
        ]
        return LayoutUpdateResponse(
            verified=False,
            message=f"Layout rejected: {len(v_res.violations)} geometric rule violations.",
            violations=violations_data,
        )

    # 2. Log diffs to UserEditLog (Stage 2 flywheel)
    old_items_map = {f.id: f for f in current_scene.furniture}
    for new_item in update_req.furniture:
        old_item = old_items_map.get(new_item.id)
        if old_item:
            old_tf = {
                "x": old_item.x, "y": old_item.y, "z": old_item.z,
                "width": old_item.width, "depth": old_item.depth, "height": old_item.height,
                "yaw_deg": old_item.yaw_deg,
            }
            new_tf = {
                "x": new_item.x, "y": new_item.y, "z": new_item.z,
                "width": new_item.width, "depth": new_item.depth, "height": new_item.height,
                "yaw_deg": new_item.yaw_deg,
            }
            if old_tf != new_tf:
                edit_log = UserEditLog(
                    project_id=project_id,
                    item_id=new_item.id,
                    old_transform=json.dumps(old_tf),
                    new_transform=json.dumps(new_tf),
                )
                db.add(edit_log)

    # 3. Update Project scene graph in DB
    candidate_scene.verified = True
    project.scene_graph_json = candidate_scene.model_dump_json()

    # 4. Re-assemble scene GLB and manifest
    storage = get_storage_client()
    local_proj_dir = storage.get_local_path(f"/artifacts/{project_id}/")
    shell_path = storage.get_local_path(project.room_shell_uri) if project.room_shell_uri else None

    assembled_glb_uri = project.assembled_glb_uri
    manifest_uri = project.manifest_uri

    if shell_path and shell_path.exists():
        resolved_map = {
            item.id: storage.get_local_path(item.glb_url) if item.glb_url else None
            for item in candidate_scene.furniture
        }
        resolved_map = {k: v for k, v in resolved_map.items() if v and v.exists()}

        assembler = SceneAssembler(output_dir=local_proj_dir)
        assembly_out = assembler.assemble(
            scene=candidate_scene,
            room_shell_glb_path=shell_path,
            resolved_furniture=resolved_map,
            scene_name=f"assembled_{project_id}",
        )
        assembled_glb_uri = f"/artifacts/{project_id}/{assembly_out.assembled_glb_path.name}"
        manifest_uri = f"/artifacts/{project_id}/{assembly_out.manifest_path.name}"
        project.assembled_glb_uri = assembled_glb_uri
        project.manifest_uri = manifest_uri

    db.commit()

    return LayoutUpdateResponse(
        verified=True,
        message="Layout verified and updated successfully.",
        assembled_glb_uri=assembled_glb_uri,
        manifest_uri=manifest_uri,
    )


@router.post("/{project_id}/render", status_code=status.HTTP_202_ACCEPTED)
async def create_render(
    project_id: str,
    depth_map: UploadFile = File(...),
    normal_map: UploadFile = File(...),
    style_id: str = Form("japandi"),
    prompt: str = Form("Photorealistic view of furnished room with natural morning light"),
    width: int = Form(1024),
    height: int = Form(1024),
    db: Session = Depends(get_db),
):
    """
    Enqueue Stage 4 photorealistic render from React Three Fiber depth + normal buffers.
    """
    project = db.query(Project).filter(Project.project_id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found")

    job_id = f"render_{uuid.uuid4().hex[:10]}"
    storage = get_storage_client()

    # Save uploaded buffers
    depth_bytes = await depth_map.read()
    normal_bytes = await normal_map.read()

    depth_uri = storage.save_bytes(project_id, f"buffers/depth_{job_id}.png", depth_bytes)
    normal_uri = storage.save_bytes(project_id, f"buffers/normal_{job_id}.png", normal_bytes)

    # Create Job record
    job = Job(
        job_id=job_id,
        project_id=project_id,
        job_type="render",
        status="queued",
        progress_pct=0,
        stage_message="Render job queued",
    )
    db.add(job)
    db.commit()

    # Dispatch Celery task
    depth_path = str(storage.get_local_path(depth_uri))
    normal_path = str(storage.get_local_path(normal_uri))

    run_photoreal_render.delay(
        project_id=project_id,
        depth_file_path=depth_path,
        normal_file_path=normal_path,
        style_id=style_id,
        prompt=prompt,
        width=width,
        height=height,
        job_id=job_id,
    )

    return {
        "job_id": job_id,
        "project_id": project_id,
        "status": "queued",
        "message": "Render job dispatched successfully",
    }
