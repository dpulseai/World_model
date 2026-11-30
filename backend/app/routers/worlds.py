"""
backend.app.routers.worlds
~~~~~~~~~~~~~~~~~~~~~~~~~~

World Labs Atlas-style API router for multi-modal 3D World generation:
  - 2D Plan + Prompt -> Full Multi-Room Apartment World (customizable interior)
  - Image + Prompt   -> RGB-D 3D World
  - Panorama + Prompt -> 360° RGB-D 3D World
  - Video + Prompt   -> Keyframe 3D World
  - Text Prompt      -> 3D World
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Body, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from pipelines.world_model.atlas_engine import STYLE_PRESETS, AtlasWorldEngine

router = APIRouter(prefix="/api/worlds", tags=["worlds"])
engine = AtlasWorldEngine(sessions_dir="data/worlds")


@router.get("")
def list_world_sessions():
    """List all generated 3D World sessions and available interior style presets."""
    sessions = engine.list_sessions()
    if not sessions:
        # Seed default full-apartment 2D-plan world on first boot
        res = engine.generate(
            mode="plan_2d_prompt",
            prompt="Modern Luxury 2BHK Apartment Ground Floor",
            style_preset="modern_luxury",
            upload_path="assets/reference/2D-Plans-Intro.jpg" if Path("assets/reference/2D-Plans-Intro.jpg").exists() else None,
            session_id="apartment_demo_default",
        )
        sessions = [res["metadata"]]
    return {
        "sessions": sessions,
        "styles": {k: v["label"] for k, v in STYLE_PRESETS.items()},
    }


@router.post("/generate")
async def generate_world(
    mode: str = Form("plan_2d_prompt"),
    prompt: str = Form(""),
    style_preset: str = Form("modern_luxury"),
    file: Optional[UploadFile] = File(None),
):
    """Generate a new 3D World from 2D Plan, Image, Panorama, Video, or Text Prompt."""
    upload_dest: Path | None = None
    if file is not None and file.filename:
        uploads_dir = Path("data/worlds/_uploads")
        uploads_dir.mkdir(parents=True, exist_ok=True)
        upload_dest = uploads_dir / file.filename
        with open(upload_dest, "wb") as f:
            shutil.copyfileobj(file.file, f)

    try:
        result = engine.generate(
            mode=mode,
            prompt=prompt,
            style_preset=style_preset,
            upload_path=upload_dest,
        )
        # If MI300X neural render server is online, automatically synthesize photorealistic
        # textures for CAD/plan-based worlds (while keeping uploaded real photos/panos/videos faithful by default)
        sid = result["metadata"]["session_id"]
        if mode in ("plan_2d_prompt", "text_only"):
            try:
                import urllib.request
                with urllib.request.urlopen("http://127.0.0.1:30000/health", timeout=1.5) as r:
                    if r.status == 200:
                        rendered = engine.render_photoreal(sid, custom_prompt=prompt)
                        if rendered is not None:
                            result = rendered
            except Exception:
                pass
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{session_id}/customize")
def customize_world_interior(
    session_id: str,
    style_preset: str = Form("japandi"),
    prompt: str = Form(""),
):
    """Customize the interior style/palette of an existing 3D World session and re-render."""
    existing = engine.get_session(session_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="World session not found")
    meta = existing["metadata"]
    engine.generate(
        mode=meta.get("mode", "plan_2d_prompt"),
        prompt=prompt or meta.get("prompt", ""),
        style_preset=style_preset,
        upload_path=meta.get("upload_path"),
        session_id=session_id,
    )
    # Immediately apply MI300X / PBR photorealistic styling so walls & interior change visibly
    rendered = engine.render_photoreal(session_id, custom_prompt=prompt or meta.get("prompt", ""))
    return rendered or engine.get_session(session_id)


@router.get("/{session_id}")
def get_world_session(session_id: str):
    """Retrieve a saved 3D World session (point cloud, cameras, frames, rooms)."""
    data = engine.get_session(session_id)
    if data is None:
        raise HTTPException(status_code=404, detail="World session not found")
    return data


@router.get("/{session_id}/export")
def export_world_zip(session_id: str):
    """Download Viewfinder-compatible .zip (scene.json, cameras.json, .exr, world.ply)."""
    zip_path = Path("data/worlds") / session_id / "world.zip"
    if not zip_path.exists():
        raise HTTPException(status_code=404, detail="World export zip not found")
    return FileResponse(
        path=str(zip_path),
        filename=f"{session_id}_viewfinder.zip",
        media_type="application/zip",
    )


@router.get("/{session_id}/export_glb")
def export_world_glb(session_id: str):
    """Download textured 3D proxy mesh (.glb) built from verified architectural layout JSON."""
    glb_path = Path("data/worlds") / session_id / "world_proxy.glb"
    if not glb_path.exists():
        # Lazily materialize GLB for pre-existing sessions
        from pipelines.world_model.proxy_builder import export_proxy_glb_and_json
        from pipelines.world_model.world_schema import WorldBundle
        zip_path = Path("data/worlds") / session_id / "world.zip"
        if not zip_path.exists():
            raise HTTPException(status_code=404, detail="World session not found")
        bundle = WorldBundle.from_viewfinder_zip(zip_path)
        export_proxy_glb_and_json(bundle, glb_path, Path("data/worlds") / session_id / "layout.json")
    return FileResponse(
        path=str(glb_path),
        filename=f"{session_id}_proxy.glb",
        media_type="model/gltf-binary",
    )


@router.get("/{session_id}/layout.json")
def export_world_layout_json(session_id: str):
    """Download structured layout JSON (rooms, metric areas, openings, furniture poses)."""
    json_path = Path("data/worlds") / session_id / "layout.json"
    if not json_path.exists():
        raise HTTPException(status_code=404, detail="Layout JSON not found")
    return FileResponse(
        path=str(json_path),
        filename=f"{session_id}_layout.json",
        media_type="application/json",
    )


@router.post("/{session_id}/edit")
def edit_world_layout(
    session_id: str,
    item_category: str = Body("sofa"),
    dx: float = Body(0.0),
    dz: float = Body(0.0),
    dyaw_deg: float = Body(0.0),
    room_name: Optional[str] = Body(None),
):
    """Edit furniture placement in verified layout JSON, re-verify physics, and re-render."""
    res = engine.edit_layout(
        session_id=session_id,
        item_category=item_category,
        dx=dx,
        dz=dz,
        dyaw_deg=dyaw_deg,
        room_name=room_name,
    )
    if res is None:
        raise HTTPException(status_code=404, detail="World session not found")
    if res.get("ok") is False:
        raise HTTPException(status_code=422, detail=res)
    return res


@router.get("/{session_id}/flythrough.gif")
def export_world_flythrough(session_id: str):
    """Generate and download a smooth Chisel-style multi-room flythrough GIF."""
    gif_path = engine.export_flythrough_gif(session_id)
    if gif_path is None or not gif_path.exists():
        raise HTTPException(status_code=404, detail="Could not generate flythrough GIF")
    return FileResponse(path=str(gif_path), filename=f"{session_id}_flythrough.gif", media_type="image/gif")


@router.post("/{session_id}/render_path_gif")
def render_custom_path_flythrough(session_id: str, keys: list[dict] = Body(...)):
    """Render a smooth flythrough GIF along user-inserted Chisel camera path keyframes."""
    gif_path = engine.export_flythrough_gif(session_id, steps_per_segment=10, custom_keys=keys)
    if gif_path is None or not gif_path.exists():
        raise HTTPException(status_code=404, detail="Could not render custom camera path")
    return FileResponse(path=str(gif_path), filename=f"{session_id}_custom_path.gif", media_type="image/gif")


@router.post("/{session_id}/render_photoreal")
def render_world_photoreal(
    session_id: str,
    prompt: str = Form(""),
):
    """Render photorealistic textures onto all 3D room views using the AMD MI300X GPU."""
    try:
        res = engine.render_photoreal(session_id, custom_prompt=prompt)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"MI300X render server error: {e}")
    if res is None:
        raise HTTPException(status_code=404, detail="World session not found")
    return res
