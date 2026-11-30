"""
backend.app.tasks
~~~~~~~~~~~~~~~~~

Celery task definitions and worker-level lazy singletons:
  - Singletons guarantee that heavy foundation models (VGGT, LayoutAgent, TRELLIS.2,
    FLUX.1-dev) load ONCE per worker process rather than per task invocation.
  - Supports `settings.CELERY_TASK_ALWAYS_EAGER` for local synchronous execution
    without requiring a live Redis daemon.
  - State transitions are committed directly to the SQL database row.
"""

from __future__ import annotations

import json
import logging
import traceback
from pathlib import Path
from typing import Any

from celery import Celery
from PIL import Image

from backend.app.config import settings
from backend.app.db import SessionLocal
from backend.app.models import Job, Project
from backend.app.storage import get_storage_client

# Stage 1 imports
from pipelines.stage1_reconstruct.vggt_reconstructor import (
    MockPointCloudBackend,
    VGGTBackend,
)
from pipelines.stage1_reconstruct.metric_scaler import MetricScaler
from pipelines.stage1_reconstruct.plane_fitter import PlaneFitter
from pipelines.stage1_reconstruct.shell_exporter import ShellExporter
from pipelines.stage1_reconstruct.keyframe_extractor import KeyframeExtractor

# Stage 2 imports
from shared.schemas import (
    FurnitureCategory,
    FurnitureItem,
    RoomShell,
    SceneGraph,
)
from pipelines.stage2_layout.layout_agent import LayoutAgent, MockBackend, VLLMBackend
from pipelines.stage2_layout.geometry_verifier import verify_scene

# Stage 3 imports
from pipelines.stage3_assets.catalog_indexer import (
    CatalogAsset,
    CatalogIndexer,
    MockEmbedder,
)
from pipelines.stage3_assets.asset_retriever import AssetRetriever
from pipelines.stage3_assets.trellis_generator import (
    MockMeshGeneratorBackend,
    Trellis2Backend,
)
from pipelines.stage3_assets.scene_assembler import SceneAssembler

# Stage 4 imports
from pipelines.stage4_render.flux_renderer import (
    BFLUsageTracker,
    FluxRenderBackend,
    MockRenderBackend,
    RenderRequest,
)
from pipelines.stage4_render.condition_preprocessor import extract_canny_edges
from pipelines.stage4_render.geometry_fidelity import GeometryFidelityVerifier

logger = logging.getLogger(__name__)

# ── Celery Configuration ──────────────────────────────────────────────────

celery_app = Celery("interior_tasks", broker=settings.REDIS_URL)
celery_app.conf.update(
    task_always_eager=settings.CELERY_TASK_ALWAYS_EAGER,
    task_eager_propagates=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
)

# ── Worker Singletons (Load Once Per Worker Process) ───────────────────────

_RECONSTRUCTOR = None
_LAYOUT_AGENT = None
_ASSET_RETRIEVER = None
_RENDER_BACKEND = None
_FIDELITY_VERIFIER = None


def get_worker_reconstructor():
    global _RECONSTRUCTOR
    if _RECONSTRUCTOR is None:
        if settings.USE_MOCK_BACKENDS:
            _RECONSTRUCTOR = MockPointCloudBackend()
        else:
            _RECONSTRUCTOR = VGGTBackend()
    return _RECONSTRUCTOR


class DynamicMockBackend(MockBackend):
    """
    Mock LLM backend that dynamically reads the room shell geometry from the
    prompt and generates a layout that strictly satisfies all 7 geometric rules.
    """

    def chat(self, messages: list[dict[str, str]]) -> str:
        for msg in reversed(messages):
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if "```json\n" in content and "\n```" in content:
                    try:
                        start = content.index("```json\n") + len("```json\n")
                        end = content.index("\n```", start)
                        room_dict = json.loads(content[start:end])
                        poly = room_dict.get("floor_polygon_xz", [])
                        if poly and len(poly) >= 3:
                            min_x = min(p[0] for p in poly)
                            max_x = max(p[0] for p in poly)
                            min_z = min(p[1] for p in poly)
                            max_z = max(p[1] for p in poly)

                            # 1. Place Queen Bed anchored against North wall (min_z):
                            # Back face at z - depth/2 = z - 1.0. Snap 2.5cm from min_z.
                            bed_x = round((min_x + max_x) / 2.0, 2)
                            bed_z = round(min_z + 1.0 + 0.025, 2)

                            # 2. Place Wardrobe anchored against West wall (min_x):
                            # yaw=270, back face at x - depth/2 = x - 0.3. Snap 2.5cm from min_x.
                            wardrobe_x = round(min_x + 0.3 + 0.025, 2)
                            wardrobe_z = round(min_z + (max_z - min_z) * 0.72, 2)

                            return json.dumps([
                                {
                                    "category": "bed",
                                    "style_tags": ["modern"],
                                    "x": bed_x,
                                    "y": 0.0,
                                    "z": bed_z,
                                    "width": 1.8,
                                    "depth": 2.0,
                                    "height": 0.6,
                                    "yaw_deg": 0.0,
                                },
                                {
                                    "category": "wardrobe",
                                    "style_tags": ["oak"],
                                    "x": wardrobe_x,
                                    "y": 0.0,
                                    "z": wardrobe_z,
                                    "width": 1.2,
                                    "depth": 0.6,
                                    "height": 2.0,
                                    "yaw_deg": 270.0,
                                },
                            ])
                    except Exception as ex:
                        logger.warning(f"DynamicMockBackend parse fallback: {ex}")
        return super().chat(messages)


def get_worker_layout_agent():
    global _LAYOUT_AGENT
    if _LAYOUT_AGENT is None:
        if settings.USE_MOCK_BACKENDS:
            _LAYOUT_AGENT = LayoutAgent(backend=DynamicMockBackend())
        else:
            _LAYOUT_AGENT = LayoutAgent(backend=VLLMBackend(base_url=settings.OPENAI_API_BASE))
    return _LAYOUT_AGENT


def get_worker_asset_retriever(storage_dir: Path):
    global _ASSET_RETRIEVER
    if _ASSET_RETRIEVER is None:
        indexer = CatalogIndexer(embedder=MockEmbedder())
        # Ingest a starter commercial catalog item with a physical mesh
        bed_path = storage_dir / "catalog_bed.glb"
        if not bed_path.exists():
            import trimesh
            bed_box = trimesh.creation.box(extents=[1.8, 0.6, 2.0])
            bed_box.export(str(bed_path))

        indexer.index_asset(
            CatalogAsset(
                asset_id="catalog_queen_bed",
                category=FurnitureCategory.BED,
                style_tags=["modern"],
                width_m=1.8,
                depth_m=2.0,
                height_m=0.6,
                glb_uri=str(bed_path),
                license="CC-BY-4.0",
                description="Modern queen bed",
            )
        )
        generator = MockMeshGeneratorBackend() if settings.USE_MOCK_BACKENDS else Trellis2Backend()
        _ASSET_RETRIEVER = AssetRetriever(
            indexer=indexer,
            generator=generator,
            dimension_tolerance=0.15,
        )
    return _ASSET_RETRIEVER


def get_worker_render_backend():
    global _RENDER_BACKEND
    if _RENDER_BACKEND is None:
        tracker = BFLUsageTracker(api_key=settings.BFL_API_KEY)
        if settings.USE_MOCK_BACKENDS:
            _RENDER_BACKEND = MockRenderBackend(usage_tracker=tracker)
        else:
            _RENDER_BACKEND = FluxRenderBackend(usage_tracker=tracker)
    return _RENDER_BACKEND


def get_worker_fidelity_verifier():
    global _FIDELITY_VERIFIER
    if _FIDELITY_VERIFIER is None:
        _FIDELITY_VERIFIER = GeometryFidelityVerifier(threshold=0.75)
    return _FIDELITY_VERIFIER


# ── Database Helpers ──────────────────────────────────────────────────────

def _update_job_progress(
    job_id: str,
    status: str,
    progress_pct: int,
    message: str,
    result_uri: str | None = None,
    error_message: str | None = None,
    metadata: dict | None = None,
):
    """Update job state in the database."""
    db = SessionLocal()
    try:
        job = db.query(Job).filter(Job.job_id == job_id).first()
        if job:
            job.status = status
            job.progress_pct = progress_pct
            job.stage_message = message
            if result_uri is not None:
                job.result_uri = result_uri
            if error_message is not None:
                job.error_message = error_message
            if metadata is not None:
                job.metadata_json = json.dumps(metadata)
            db.commit()
    finally:
        db.close()


# ── Orchestration Tasks ───────────────────────────────────────────────────

@celery_app.task(bind=True, name="run_full_room_pipeline")
def run_full_room_pipeline(
    self,
    project_id: str,
    video_uri: str | None,
    ceiling_height_m: float,
    style_prompt: str,
    job_id: str,
) -> dict[str, Any]:
    """
    Executes Stages 1 -> 2 -> 3 sequentially in an end-to-end chain.
    """
    storage = get_storage_client()
    local_proj_dir = storage.get_local_path(f"/artifacts/{project_id}/")
    local_proj_dir.mkdir(parents=True, exist_ok=True)

    try:
        # ── Step 0: Starting ──────────────────────────────────────────────
        _update_job_progress(job_id, "running", 5, "Initializing pipeline")

        # ── Step 1: Stage 1 Reconstruct ───────────────────────────────────
        _update_job_progress(job_id, "running", 20, "Stage 1: Reconstructing metric room shell")

        reconstructor = get_worker_reconstructor()
        raw_cloud = reconstructor.reconstruct()

        scaler = MetricScaler(target_ceiling_height_m=ceiling_height_m, vertical_axis="y")
        scaled_cloud = scaler.scale_and_align(raw_cloud.points, raw_cloud.colors)

        fitter = PlaneFitter()
        structure = fitter.fit_room(scaled_cloud.points, ceiling_height_hint=scaled_cloud.ceiling_height_m)

        exporter = ShellExporter(output_dir=local_proj_dir)
        room_shell, json_path, glb_path = exporter.export(
            structure=structure,
            room_id=f"shell_{project_id}",
            scale_ref_note=f"Target ceiling {ceiling_height_m}m lock",
        )

        room_shell_uri = f"/artifacts/{project_id}/{glb_path.name}"
        room_shell_json_uri = f"/artifacts/{project_id}/{json_path.name}"

        # ── Step 2: Stage 2 Neuro-Symbolic Layout ─────────────────────────
        _update_job_progress(job_id, "running", 50, "Stage 2: Generating neuro-symbolic layout")

        layout_agent = get_worker_layout_agent()
        plan_result = layout_agent.plan(room=room_shell, brief=style_prompt)

        if not plan_result.scene.verified:
            # Re-verify scene to confirm
            v_res = verify_scene(plan_result.scene)
            if not v_res.passed:
                raise ValueError(f"Geometry verification failed: {v_res.summary()}")

        scene_graph = plan_result.scene
        scene_graph.verified = True
        scene_graph_json = scene_graph.model_dump_json()

        # ── Step 3: Stage 3 Asset Retrieval & 3D Scene Assembly ───────────
        _update_job_progress(job_id, "running", 75, "Stage 3: Resolving assets & assembling 3D scene")

        asset_retriever = get_worker_asset_retriever(local_proj_dir)
        resolved_map = asset_retriever.resolve_scene_graph(scene_graph, output_dir=local_proj_dir / "models")

        assembler = SceneAssembler(output_dir=local_proj_dir)
        assembly_out = assembler.assemble(
            scene=scene_graph,
            room_shell_glb_path=glb_path,
            resolved_furniture=resolved_map,
            scene_name=f"assembled_{project_id}",
        )

        assembled_glb_uri = f"/artifacts/{project_id}/{assembly_out.assembled_glb_path.name}"
        manifest_uri = f"/artifacts/{project_id}/{assembly_out.manifest_path.name}"

        # ── Step 4: Commit Project Record ─────────────────────────────────
        db = SessionLocal()
        try:
            proj = db.query(Project).filter(Project.project_id == project_id).first()
            if proj:
                proj.status = "completed"
                proj.room_shell_uri = room_shell_uri
                proj.room_shell_json_uri = room_shell_json_uri
                proj.scene_graph_json = scene_graph_json
                proj.assembled_glb_uri = assembled_glb_uri
                proj.manifest_uri = manifest_uri
                db.commit()
        finally:
            db.close()

        # ── Step 5: Mark Job Complete ─────────────────────────────────────
        _update_job_progress(
            job_id=job_id,
            status="completed",
            progress_pct=100,
            message="Room reconstruction & layout complete",
            result_uri=assembled_glb_uri,
            metadata={
                "num_furniture": len(scene_graph.furniture),
                "total_triangles": assembly_out.total_triangles,
            },
        )

        return {
            "project_id": project_id,
            "assembled_glb_uri": assembled_glb_uri,
            "manifest_uri": manifest_uri,
        }

    except Exception as e:
        err_msg = f"{type(e).__name__}: {str(e)}"
        logger.error(f"Full pipeline failed for project {project_id}: {err_msg}\n{traceback.format_exc()}")
        _update_job_progress(
            job_id=job_id,
            status="failed",
            progress_pct=100,
            message="Pipeline failed",
            error_message=err_msg,
        )
        db = SessionLocal()
        try:
            proj = db.query(Project).filter(Project.project_id == project_id).first()
            if proj:
                proj.status = "failed"
                db.commit()
        finally:
            db.close()
        raise


@celery_app.task(bind=True, name="run_photoreal_render")
def run_photoreal_render(
    self,
    project_id: str,
    depth_file_path: str,
    normal_file_path: str,
    style_id: str | None,
    prompt: str,
    width: int,
    height: int,
    job_id: str,
) -> dict[str, Any]:
    """
    Executes Stage 4: Photorealistic Render Bridge + SSIM fidelity check.
    """
    storage = get_storage_client()
    local_proj_dir = storage.get_local_path(f"/artifacts/{project_id}/renders/")
    local_proj_dir.mkdir(parents=True, exist_ok=True)

    try:
        _update_job_progress(job_id, "running", 20, "Loading depth & normal camera buffers")

        depth_img = Image.open(depth_file_path)
        normal_img = Image.open(normal_file_path)

        _update_job_progress(job_id, "running", 50, "Generating photorealistic image")

        renderer = get_worker_render_backend()
        out_path = local_proj_dir / f"render_{job_id}.png"

        req = RenderRequest(
            request_id=job_id,
            tenant_id="tenant_default",
            prompt=prompt,
            depth_map=depth_img,
            rgb_or_normal_map=normal_img,
            style_id=style_id,
            width=width,
            height=height,
            output_path=out_path,
        )
        render_res = renderer.render(req)

        _update_job_progress(job_id, "running", 85, "Checking geometric SSIM fidelity")

        # QA SSIM check
        verifier = get_worker_fidelity_verifier()
        cond_edges = extract_canny_edges(normal_img)
        fidelity_report = verifier.verify(render_res.image, cond_edges)

        result_uri = f"/artifacts/{project_id}/renders/{out_path.name}"

        _update_job_progress(
            job_id=job_id,
            status="completed",
            progress_pct=100,
            message="Render complete",
            result_uri=result_uri,
            metadata={
                "ssim_score": fidelity_report.ssim_score,
                "fidelity_passed": fidelity_report.passed,
                "render_time_sec": render_res.render_time_sec,
            },
        )

        return {
            "result_uri": result_uri,
            "ssim_score": fidelity_report.ssim_score,
            "fidelity_passed": fidelity_report.passed,
        }

    except Exception as e:
        err_msg = f"{type(e).__name__}: {str(e)}"
        logger.error(f"Render failed: {err_msg}\n{traceback.format_exc()}")
        _update_job_progress(
            job_id=job_id,
            status="failed",
            progress_pct=100,
            message="Render failed",
            error_message=err_msg,
        )
        raise
