"""
pipelines.world_model.atlas_engine
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Unified Atlas-style World Model Backend Engine.
Supports 5 omni-modal generation modes:
  1. `plan_2d_prompt`  : 2D Floor Plan + Customizable Interior Style/Prompt -> Full Multi-Room 3D World
  2. `image_prompt`    : Reference Image + Prompt -> Multi-view RGB-D 3D World
  3. `panorama_prompt` : 360° Equirectangular Panorama + Prompt -> Multi-view RGB-D 3D World
  4. `video_prompt`    : Video Walkthrough + Prompt -> Keyframe Extraction + Metric RGB-D 3D World
  5. `text_only`       : Text Prompt -> Multi-Room 3D World

Persists sessions under `data/worlds/<session_id>/` with Viewfinder-compatible
`.zip` exports and compact Three.js studio JSON payloads.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from pipelines.stage2_layout.geometry_verifier import verify_scene
from pipelines.world_model.plan_to_world import (
    _build_scene_primitives_detailed,
    compute_viewpoints_from_rooms,
    parse_2d_plan_to_apartment_rooms,
    render_rgbd_raycast,
)
from pipelines.world_model.proxy_builder import (
    bake_projective_atlas,
    build_panorama_proxy_mesh,
    build_single_image_proxy_mesh,
    export_proxy_glb_and_json,
    render_textured_proxy_frame,
)
from pipelines.world_model.viewfinder_studio import _bundle_to_studio_payload
from pipelines.world_model.world_schema import (
    ApartmentRoomZone,
    CameraExtrinsics,
    CameraIntrinsics,
    WorldBundle,
    WorldFrame,
    look_at_quaternion_rub,
)
from shared.schemas import SceneGraph

logger = logging.getLogger(__name__)

STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "modern_luxury": {
        "label": "Modern Luxury",
        "floor_rgb": [175, 132, 82],
        "wall_rgb": [235, 233, 228],
        "accent_rgb": [194, 96, 58],
        "sofa_rgb": [238, 234, 226],
        "prompt_desc": "warm veined marble feature wall, brushed brass fixtures, recessed LED ceiling cove, walnut joinery, cream boucle seating, warm oak parquet floor",
    },
    "japandi": {
        "label": "Japandi Zen",
        "floor_rgb": [202, 174, 132],
        "wall_rgb": [228, 220, 206],
        "accent_rgb": [104, 122, 98],
        "sofa_rgb": [218, 210, 194],
        "prompt_desc": "Japandi zenith minimalist interior, vertical slatted natural bamboo oak wall paneling, warm plaster walls, low-profile beige linen furniture, soft paper lantern pendant",
    },
    "scandinavian": {
        "label": "Scandinavian Light",
        "floor_rgb": [222, 202, 168],
        "wall_rgb": [248, 250, 252],
        "accent_rgb": [62, 112, 156],
        "sofa_rgb": [210, 220, 232],
        "prompt_desc": "Scandinavian Nordic bright daylight interior, crisp matte white walls, pale birch hardwood plank floor, pastel blue-grey wool sofa, indoor potted monstera plants",
    },
    "industrial": {
        "label": "Industrial Loft",
        "floor_rgb": [102, 84, 72],
        "wall_rgb": [146, 134, 128],
        "accent_rgb": [168, 72, 42],
        "sofa_rgb": [132, 76, 48],
        "prompt_desc": "Industrial Brooklyn loft interior, exposed red terracotta brick and dark concrete walls, cognac tan leather sofa, black steel pendant lamps, dark smoked oak floor",
    },
    "budget_3bhk": {
        "label": "Contemporary 3BHK",
        "floor_rgb": [192, 166, 132],
        "wall_rgb": [240, 238, 232],
        "accent_rgb": [184, 94, 54],
        "sofa_rgb": [228, 222, 212],
        "prompt_desc": "warm middle-class contemporary 3BHK flat, glossy beige porcelain floor tiles, cream walls, white laminate cabinetry, rust throw pillows, six-globe chandelier",
    },
}


def _estimate_planar_interior_depth(rgb: np.ndarray, mi300x_depth_url: str = "http://127.0.0.1:30000/estimate_depth") -> np.ndarray:
    """
    Estimates crisp metric depth for single-image / panorama / video frames.
    Tries the live MI300X Depth-Anything-V2 endpoint first, falling back to
    a smooth Gaussian-filtered planar perspective field if offline.
    """
    import urllib.request
    h, w = rgb.shape[:2]
    try:
        buf = io.BytesIO()
        Image.fromarray(rgb).resize((640, 360), Image.BILINEAR).save(buf, format="JPEG", quality=88)
        req_body = json.dumps({"image_b64": base64.b64encode(buf.getvalue()).decode("ascii")}).encode("utf-8")
        req = urllib.request.Request(mi300x_depth_url, data=req_body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            d_b64 = json.loads(resp.read().decode("utf-8"))["depth_u16_b64"]
        d_u16 = np.array(Image.open(io.BytesIO(base64.b64decode(d_b64))), dtype=np.float32)
        metric = (d_u16 / 65535.0) * 12.0
        metric = cv2.resize(metric, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(metric, 1.2, 8.5).astype(np.float32)
    except Exception:
        pass

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    y_norm = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    x_norm = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    radial = np.sqrt((x_norm * 0.55) ** 2 + (y_norm * 0.85) ** 2)
    base_depth = 6.2 - 3.2 * np.clip(radial, 0.0, 1.1)
    smooth_luma = cv2.GaussianBlur(gray, (51, 51), 0)
    depth = base_depth + 0.8 * (smooth_luma - 0.5)
    depth = cv2.GaussianBlur(depth, (21, 21), 0)
    return np.clip(depth, 1.6, 8.0).astype(np.float32)


def _warp_novel_view(rgb: np.ndarray, depth: np.ndarray, shift_x_px: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a neighboring viewpoint via horizontal parallax shift + inpainting."""
    h, w = rgb.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    parallax = shift_x_px * (2.5 / np.maximum(depth, 1.0))
    map_x = np.clip(grid_x + parallax, 0, w - 1).astype(np.float32)
    map_y = grid_y.astype(np.float32)

    warped_rgb = cv2.remap(rgb, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    warped_depth = cv2.remap(depth, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    conf = np.full((h, w), 220, dtype=np.uint8)
    return warped_rgb, warped_depth, conf


class AtlasWorldEngine:
    """Unified multi-modal backend engine for World Labs Atlas-style generation."""

    def __init__(self, sessions_dir: str | Path = "data/worlds"):
        self.sessions_dir = Path(sessions_dir)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)

    def list_sessions(self) -> list[dict[str, Any]]:
        sessions: list[dict[str, Any]] = []
        for meta_file in sorted(self.sessions_dir.glob("*/metadata.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                sessions.append(json.loads(meta_file.read_text(encoding="utf-8")))
            except Exception:
                continue
        return sessions

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        sdir = self.sessions_dir / session_id
        payload_path = sdir / "studio_payload.json"
        meta_path = sdir / "metadata.json"
        if not payload_path.exists() or not meta_path.exists():
            return None
        return {
            "metadata": json.loads(meta_path.read_text(encoding="utf-8")),
            "world": json.loads(payload_path.read_text(encoding="utf-8")),
        }

    def generate(
        self,
        mode: str,
        prompt: str = "",
        style_preset: str = "modern_luxury",
        upload_path: str | Path | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        sid = session_id or f"world_{uuid.uuid4().hex[:10]}"
        sdir = self.sessions_dir / sid
        sdir.mkdir(parents=True, exist_ok=True)

        preset = STYLE_PRESETS.get(style_preset, STYLE_PRESETS["modern_luxury"])
        width, height = 1280, 720
        intrinsics = CameraIntrinsics(fx=578.76593, fy=578.76593, cx=640.0, cy=360.0, width=width, height=height)

        bundle: WorldBundle
        proxy_override: dict[str, Any] | None = None
        if mode in ("plan_2d_prompt", "text_only"):
            bundle = self._generate_from_plan_or_text(sid, prompt, preset, upload_path, intrinsics)
        elif mode == "image_prompt":
            bundle = self._generate_from_image(sid, prompt, preset, upload_path, intrinsics)
            primary = next((f for f in bundle.frames if "primary" in f.frame_id), bundle.frames[0])
            proxy_override, _ = build_single_image_proxy_mesh(
                primary.rgb, primary.depth, primary.intrinsics, primary.extrinsics
            )
        elif mode == "panorama_prompt":
            bundle, pano_rgb, eq_depth = self._generate_from_panorama_with_eq(sid, prompt, preset, upload_path, intrinsics)
            np.save(sdir / "pano_depth.npy", eq_depth.astype(np.float32))
            Image.fromarray(pano_rgb).save(sdir / "pano_equirect.jpg", quality=92)
            proxy_override, _ = build_panorama_proxy_mesh(pano_rgb, eq_depth)
        elif mode == "video_prompt":
            bundle = self._generate_from_video(sid, prompt, preset, upload_path, intrinsics)
        else:
            raise ValueError(f"Unsupported generation mode: {mode}")

        zip_path = sdir / "world.zip"
        bundle.export_viewfinder_zip(zip_path)

        payload = _bundle_to_studio_payload(bundle, stride=5, max_points=140_000, proxy_override=proxy_override)
        (sdir / "studio_payload.json").write_text(json.dumps(payload), encoding="utf-8")
        export_proxy_glb_and_json(
            bundle,
            sdir / "world_proxy.glb",
            sdir / "layout.json",
            proxy_payload=payload.get("proxyMesh"),
        )

        thumb_b64 = payload["frames"][0]["thumb"] if payload["frames"] else ""
        meta = {
            "session_id": sid,
            "mode": mode,
            "prompt": prompt or f"{preset['label']} Full Apartment World",
            "style_preset": style_preset,
            "style_label": preset["label"],
            "upload_path": str(upload_path) if upload_path else None,
            "title": bundle.title,
            "num_frames": len(bundle.frames),
            "num_rooms": len(bundle.rooms),
            "num_points": payload["numPoints"],
            "has_proxy": bool(payload.get("proxyMesh")),
            "thumb": thumb_b64,
            "created_at": time.time(),
            "zip_url": f"/api/worlds/{sid}/export",
            "glb_url": f"/api/worlds/{sid}/export_glb",
        }
        (sdir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {"metadata": meta, "world": payload}

    def render_photoreal(self, session_id: str, custom_prompt: str = "", mi300x_url: str = "http://127.0.0.1:30000/render") -> dict[str, Any] | None:
        """
        Upgrade every keyframe in a session to photorealistic architectural quality
        using the live AMD Instinct MI300X GPU render server (SDXL-Turbo + atlas-world-lora-mi300x),
        then rebuild world.zip and studio_payload.json so the 3D meshes display real textures.
        """
        import urllib.request
        sdir = self.sessions_dir / session_id
        zip_path = sdir / "world.zip"
        meta_path = sdir / "metadata.json"
        if not zip_path.exists() or not meta_path.exists():
            return None

        bundle = WorldBundle.from_viewfinder_zip(zip_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        style_key = meta.get("style_preset", "modern_luxury")
        preset = STYLE_PRESETS.get(style_key, STYLE_PRESETS["modern_luxury"])
        style_lbl = preset["label"]
        style_desc = preset.get("prompt_desc", "")
        base_prompt = custom_prompt or meta.get("prompt", "")

        mi300x_online = False
        for fr in bundle.frames:
            buf = io.BytesIO()
            Image.fromarray(fr.rgb).resize((768, 432), Image.BILINEAR).save(buf, format="JPEG", quality=90)
            img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

            # Encode normalized depth control map (near=white, far=black) for ControlNet-Depth
            d_norm = np.clip(1.0 - (fr.depth / 11.0), 0.0, 1.0)
            d_u8 = (d_norm * 255.0).astype(np.uint8)
            dbuf = io.BytesIO()
            Image.fromarray(np.stack([d_u8, d_u8, d_u8], axis=-1)).resize((768, 432), Image.BILINEAR).save(dbuf, format="PNG")
            depth_b64 = base64.b64encode(dbuf.getvalue()).decode("ascii")

            prompt = (
                f"Photorealistic {style_lbl} interior photograph of {fr.room_name}, {style_desc}, "
                f"natural daylight shadows, lush sunlit trees outside window, architectural digest, 8k"
            )
            try:
                req_body = json.dumps({
                    "image_b64": img_b64,
                    "depth_b64": depth_b64,
                    "prompt": prompt,
                    "strength": 0.80,
                    "controlnet_scale": 0.66,
                    "steps": 8,
                    "seed": 42,
                }).encode("utf-8")
                req = urllib.request.Request(mi300x_url, data=req_body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=45) as resp:
                    res_data = json.loads(resp.read().decode("utf-8"))
                raw_out = base64.b64decode(res_data["image_b64"])
                fr.rgb = np.array(Image.open(io.BytesIO(raw_out)).convert("RGB").resize((fr.intrinsics.width, fr.intrinsics.height), Image.BILINEAR))
                mi300x_online = True
            except Exception as e:
                logger.warning(f"MI300X offline ({e}); applying local photorealistic PBR shading pass.")
                # Local architectural PBR enhancement: soft bloom, warm sunlight gradient, crisp contrast
                arr = fr.rgb.astype(np.float32)
                h, w = arr.shape[:2]
                vignette = 1.0 - 0.14 * (((np.linspace(-1, 1, w)[None, :]) ** 2 + (np.linspace(-1, 1, h)[:, None]) ** 2) * 0.5)
                warmth = np.array([1.03, 1.01, 0.96], dtype=np.float32)
                arr = np.clip(arr * vignette[:, :, None] * warmth[None, None, :], 0, 255).astype(np.uint8)
                fr.rgb = cv2.detailEnhance(arr, sigma_s=10, sigma_r=0.15)

        bundle.export_viewfinder_zip(zip_path)
        proxy_override = None
        if meta.get("mode") == "panorama_prompt" and (sdir / "pano_depth.npy").exists():
            # Blend MI300X stylized views back onto closed 360° equirectangular sphere
            eq_depth = np.load(sdir / "pano_depth.npy")
            stitched = self._stitch_perspective_to_equirectangular(bundle.frames, out_w=1536, out_h=768)
            Image.fromarray(stitched).save(sdir / "pano_equirect.jpg", quality=92)
            proxy_override, _ = build_panorama_proxy_mesh(stitched, eq_depth)

        payload = _bundle_to_studio_payload(bundle, stride=5, max_points=140_000, proxy_override=proxy_override)
        (sdir / "studio_payload.json").write_text(json.dumps(payload), encoding="utf-8")
        export_proxy_glb_and_json(
            bundle,
            sdir / "world_proxy.glb",
            sdir / "layout.json",
            proxy_payload=payload.get("proxyMesh"),
        )

        if payload["frames"]:
            meta["thumb"] = payload["frames"][0]["thumb"]
        meta["photoreal_rendered"] = True
        meta["has_proxy"] = bool(payload.get("proxyMesh"))
        meta["render_backend"] = "mi300x_sdxl_lora" if mi300x_online else "local_pbr_enhance"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {"metadata": meta, "world": payload}

    def export_flythrough_gif(self, session_id: str, steps_per_segment: int = 5, custom_keys: list[dict[str, Any]] | None = None) -> Path | None:
        """
        Render a smooth Chisel-style multi-room flythrough GIF by z-buffer reprojecting
        the photorealistic MI300X RGB-D keyframes along the camera path (falls back to
        crossfade if single-frame).
        """
        sdir = self.sessions_dir / session_id
        zip_path = sdir / "world.zip"
        if not zip_path.exists():
            return None
        gif_path = sdir / "flythrough.gif"
        bundle = WorldBundle.from_viewfinder_zip(zip_path)
        if not bundle.frames:
            return None

        # Precompute world point clouds for every photorealistic frame
        out_w, out_h = 640, 360
        fx = fy = 578.76593 * 0.5
        cx, cy = out_w * 0.5, out_h * 0.5

        frame_clouds: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for fr in bundle.frames:
            pts, cols = fr.unproject_points(stride=1, min_conf=64, max_depth=12.0)
            frame_clouds.append((pts, cols, np.array(fr.extrinsics.position, dtype=np.float32)))

        path_poses: list[tuple[np.ndarray, np.ndarray]] = []
        if custom_keys and len(custom_keys) >= 2:
            for k in custom_keys:
                path_poses.append((np.array(k["position"], dtype=np.float32), np.array(k["quaternion"], dtype=np.float32)))
        else:
            for fr in bundle.frames:
                path_poses.append((np.array(fr.extrinsics.position, dtype=np.float32), np.array(fr.extrinsics.quaternion, dtype=np.float32)))

        if len(path_poses) >= 2:
            pil_frames: list[Image.Image] = []
            # When structured layout rooms exist, render directly from the baked UV proxy geometry
            # (texture-once-then-render: zero pinhole gaps, zero Z-fighting, consistent across all angles).
            use_proxy = bool(bundle.rooms)
            if use_proxy:
                atlas_img, patches, bmin, bmax, _, _ = bake_projective_atlas(bundle, atlas_size=1024)
                atlas_arr = np.array(atlas_img, dtype=np.uint8)
                gif_intr = CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy, width=out_w, height=out_h)

            for i in range(len(path_poses) - 1):
                p0, q0 = path_poses[i]
                p1, q1 = path_poses[i + 1]
                if np.dot(q0, q1) < 0:
                    q1 = -q1
                for s in range(steps_per_segment):
                    t = s / float(steps_per_segment)
                    pos = (1.0 - t) * p0 + t * p1
                    quat = (1.0 - t) * q0 + t * q1
                    quat = quat / (np.linalg.norm(quat) + 1e-12)
                    extr = CameraExtrinsics(position=pos.tolist(), quaternion=quat.tolist())

                    if use_proxy:
                        img_arr = render_textured_proxy_frame(bmin, bmax, patches, atlas_arr, gif_intr, extr)
                        pil_frames.append(Image.fromarray(img_arr))
                        continue

                    R_wc = extr.rotation_matrix().T  # world-to-cam
                    dists = [float(np.linalg.norm(pos - cp)) for _, _, cp in frame_clouds]
                    nearest = np.argsort(dists)[:3]
                    zbuf = np.full(out_h * out_w, 1e6, dtype=np.float32)
                    cbuf = np.zeros((out_h * out_w, 3), dtype=np.uint8)
                    cbuf[:] = np.array([24, 28, 36], dtype=np.uint8)

                    for k_idx in nearest:
                        pts, cols, _ = frame_clouds[int(k_idx)]
                        if len(pts) == 0:
                            continue
                        pc = (pts - pos) @ R_wc.T
                        z = -pc[:, 2]
                        vis = (z > 0.25) & (z < 12.0)
                        if not np.any(vis):
                            continue
                        pc = pc[vis]
                        zv = z[vis]
                        cv = cols[vis]
                        u = np.round(pc[:, 0] * fx / zv + cx).astype(np.int32)
                        v = np.round(-pc[:, 1] * fy / zv + cy).astype(np.int32)
                        inb = (u >= 0) & (u < out_w) & (v >= 0) & (v < out_h)
                        if not np.any(inb):
                            continue
                        pix = v[inb] * out_w + u[inb]
                        zv_in = zv[inb]
                        cv_in = cv[inb]
                        order = np.argsort(-zv_in)
                        pix = pix[order]
                        zv_in = zv_in[order]
                        cv_in = cv_in[order]
                        for du in (0, 1):
                            for dv in (0, out_w):
                                p_off = np.clip(pix + du + dv, 0, out_h * out_w - 1)
                                upd = zv_in <= zbuf[p_off] + 0.05
                                zbuf[p_off[upd]] = zv_in[upd]
                                cbuf[p_off[upd]] = cv_in[upd]

                    img_arr = cbuf.reshape(out_h, out_w, 3)
                    hole_mask = (zbuf.reshape(out_h, out_w) > 1e5).astype(np.uint8)
                    if np.any(hole_mask):
                        img_arr = cv2.inpaint(img_arr, hole_mask, 3, cv2.INPAINT_TELEA)
                    pil_frames.append(Image.fromarray(img_arr))

            if pil_frames:
                pil_frames[0].save(gif_path, save_all=True, append_images=pil_frames[1:], duration=65, loop=0)
                return gif_path

        pil_frames = [Image.fromarray(fr.rgb).resize((640, 360), Image.BILINEAR) for fr in bundle.frames]
        pil_frames[0].save(gif_path, save_all=True, append_images=pil_frames[1:], duration=250, loop=0)
        return gif_path

    def _render_rooms_to_bundle(
        self,
        sid: str,
        rooms: list[ApartmentRoomZone],
        prompt: str,
        preset: dict[str, Any],
        intrinsics: CameraIntrinsics,
    ) -> WorldBundle:
        bmin, bmax, bcol, blbls = _build_scene_primitives_detailed(rooms)
        for i, lbl in enumerate(blbls):
            if lbl == "floor":
                bcol[i] = np.array(preset["floor_rgb"], dtype=np.float32)
            elif lbl == "wall":
                bcol[i] = np.array(preset["wall_rgb"], dtype=np.float32)
            elif lbl == "furniture:sofa":
                bcol[i] = np.array(preset["sofa_rgb"], dtype=np.float32)
            elif lbl == "furniture:chair":
                bcol[i] = np.array(preset["accent_rgb"], dtype=np.float32)

        viewpoints = compute_viewpoints_from_rooms(rooms)
        frames: list[WorldFrame] = []
        for fid, rname, eye_l, tgt_l in viewpoints:
            quat = look_at_quaternion_rub(np.array(eye_l, np.float32), np.array(tgt_l, np.float32))
            extr = CameraExtrinsics(position=eye_l, quaternion=quat, coordinate_system="rub")
            rgb, depth, conf = render_rgbd_raycast(bmin, bmax, bcol, intrinsics, extr, render_scale=0.5)
            frames.append(WorldFrame(fid, rname, rgb, depth, conf, intrinsics, extr))

        title = f"{preset['label']} Apartment World" if not prompt else f"{prompt[:48]} ({preset['label']})"
        return WorldBundle(scene_id=sid, title=title, frames=frames, rooms=rooms)

    def edit_layout(
        self,
        session_id: str,
        item_category: str = "sofa",
        dx: float = 0.0,
        dz: float = 0.0,
        dyaw_deg: float = 0.0,
        room_name: str | None = None,
    ) -> dict[str, Any] | None:
        """
        Interactive Layout JSON Edit Demo:
        Move or rotate an object in verified layout JSON, re-run physics/clearance verification,
        rebuild proxy geometry + UV atlas + GLB, and optionally re-run MI300X photoreal rendering.
        """
        sdir = self.sessions_dir / session_id
        zip_path = sdir / "world.zip"
        meta_path = sdir / "metadata.json"
        if not zip_path.exists() or not meta_path.exists():
            return None

        bundle = WorldBundle.from_viewfinder_zip(zip_path)
        if not bundle.rooms:
            return {"ok": False, "detail": "This session has no parametric room layout JSON to edit."}

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        preset = STYLE_PRESETS.get(meta.get("style_preset", "modern_luxury"), STYLE_PRESETS["modern_luxury"])

        target_room = None
        target_item = None
        cat_norm = item_category.lower().strip()
        for rm in bundle.rooms:
            if room_name and rm.name.lower() != room_name.lower():
                continue
            for it in rm.furniture:
                if it.category.value.lower() == cat_norm:
                    target_room = rm
                    target_item = it
                    break
            if target_item is not None:
                break

        if target_room is None or target_item is None:
            return {"ok": False, "detail": f"Furniture item '{item_category}' not found in apartment layout."}

        old_pose = (target_item.x, target_item.z, target_item.yaw_deg)
        target_item.x = round(target_item.x + dx, 3)
        target_item.z = round(target_item.z + dz, 3)
        target_item.yaw_deg = round((target_item.yaw_deg + dyaw_deg) % 360.0, 1)

        vres = verify_scene(SceneGraph(room=target_room.room_shell, furniture=target_room.furniture))
        if not vres.passed:
            # Revert so layout remains 100% physically valid
            target_item.x, target_item.z, target_item.yaw_deg = old_pose
            return {
                "ok": False,
                "detail": "Edit rejected by geometry verifier (collision / wall clearance / out-of-bounds).",
                "violations": [asdict(v) for v in vres.violations],
            }

        target_room.verified = True
        intr = bundle.frames[0].intrinsics if bundle.frames else CameraIntrinsics(578.76593, 578.76593, 640.0, 360.0, 1280, 720)
        new_bundle = self._render_rooms_to_bundle(session_id, bundle.rooms, meta.get("prompt", ""), preset, intr)

        if meta.get("photoreal_rendered") and len(new_bundle.frames) == len(bundle.frames):
            # Selective room re-render: only re-synthesize frames viewing the edited room on MI300X;
            # unaffected rooms retain their existing MI300X renders for speed & cross-room stability.
            import re as _re
            def _norm_id(fid: str) -> str:
                return _re.sub(r"^(?:\d{2}-)+", "", fid)

            room_token = target_room.name.split()[0].lower()
            old_by_id = {_norm_id(f.frame_id): f for f in bundle.frames}
            affected_ids = {_norm_id(f.frame_id) for f in new_bundle.frames if room_token in f.room_name.lower()}
            if not affected_ids:
                affected_ids = {_norm_id(f.frame_id) for f in new_bundle.frames}
            kept_frames = [f for f in new_bundle.frames if _norm_id(f.frame_id) in affected_ids]
            tmp_bundle = WorldBundle(scene_id=session_id, title=new_bundle.title, frames=kept_frames, rooms=bundle.rooms)
            tmp_bundle.export_viewfinder_zip(zip_path)
            rendered = self.render_photoreal(session_id, custom_prompt=meta.get("prompt", ""))
            # Merge back unaffected photorealistic frames
            if rendered is not None:
                upd_bundle = WorldBundle.from_viewfinder_zip(zip_path)
                upd_by_id = {_norm_id(f.frame_id): f for f in upd_bundle.frames}
                merged = [upd_by_id.get(_norm_id(f.frame_id)) or old_by_id.get(_norm_id(f.frame_id)) or f for f in new_bundle.frames]
                # Ensure canonical normalized frame_ids on merged frames
                for orig_f, mf in zip(new_bundle.frames, merged):
                    mf.frame_id = _norm_id(orig_f.frame_id)
                new_bundle = WorldBundle(scene_id=session_id, title=new_bundle.title, frames=merged, rooms=bundle.rooms)

        new_bundle.export_viewfinder_zip(zip_path)
        payload = _bundle_to_studio_payload(new_bundle, stride=5, max_points=140_000)
        (sdir / "studio_payload.json").write_text(json.dumps(payload), encoding="utf-8")
        export_proxy_glb_and_json(new_bundle, sdir / "world_proxy.glb", sdir / "layout.json")
        if payload["frames"]:
            meta["thumb"] = payload["frames"][0]["thumb"]
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return {
            "ok": True,
            "metadata": meta,
            "world": payload,
            "edited_item": {
                "room": target_room.name,
                "category": item_category,
                "x": target_item.x,
                "z": target_item.z,
                "yaw_deg": target_item.yaw_deg,
            },
        }

    def _generate_from_plan_or_text(
        self,
        sid: str,
        prompt: str,
        preset: dict[str, Any],
        upload_path: str | Path | None,
        intrinsics: CameraIntrinsics,
    ) -> WorldBundle:
        plan_path = Path(upload_path) if (upload_path and Path(upload_path).exists()) else Path("assets/reference/2D-Plans-Intro.jpg")
        rooms = parse_2d_plan_to_apartment_rooms(plan_path if plan_path.exists() else None)
        return self._render_rooms_to_bundle(sid, rooms, prompt, preset, intrinsics)

    @staticmethod
    def _rot_mat_to_quat_rub(R: np.ndarray) -> list[float]:
        """Convert 3x3 rotation matrix to [x, y, z, w] quaternion."""
        tr = float(np.trace(R))
        if tr > 0.0:
            s = np.sqrt(tr + 1.0) * 2.0
            w = 0.25 * s
            x = (R[2, 1] - R[1, 2]) / s
            y = (R[0, 2] - R[2, 0]) / s
            z = (R[1, 0] - R[0, 1]) / s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
        q = np.array([x, y, z, w], dtype=np.float32)
        q /= np.linalg.norm(q) + 1e-12
        return [float(q[0]), float(q[1]), float(q[2]), float(q[3])]

    @staticmethod
    def _warp_frame_zbuffer(
        rgb: np.ndarray,
        depth: np.ndarray,
        intrinsics: CameraIntrinsics,
        src_extr: CameraExtrinsics,
        dst_extr: CameraExtrinsics,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """True 3D Z-buffer reprojection with disocclusion inpainting for parallax novel views."""
        H, W = rgb.shape[:2]
        src_fr = WorldFrame("src", "src", rgb, depth, np.full((H, W), 240, dtype=np.uint8), intrinsics, src_extr)
        pts, cols = src_fr.unproject_points(stride=1, min_conf=10, max_depth=11.5)
        pos = np.array(dst_extr.position, dtype=np.float32)
        R_wc = dst_extr.rotation_matrix().T
        pc = (pts - pos[None, :]) @ R_wc.T
        z = -pc[:, 2]
        vis = (z > 0.2) & (z < 12.0)
        pc, zv, cv = pc[vis], z[vis], cols[vis]
        u = np.round(pc[:, 0] * intrinsics.fx / zv + intrinsics.cx).astype(np.int32)
        v = np.round(-pc[:, 1] * intrinsics.fy / zv + intrinsics.cy).astype(np.int32)
        inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        pix = v[inb] * W + u[inb]
        zv_in, cv_in = zv[inb], cv[inb]
        order = np.argsort(-zv_in)
        pix, zv_in, cv_in = pix[order], zv_in[order], cv_in[order]

        zbuf = np.full(H * W, 1e6, dtype=np.float32)
        cbuf = np.zeros((H * W, 3), dtype=np.uint8)
        for du in (0, 1):
            for dv in (0, W):
                p_off = np.clip(pix + du + dv, 0, H * W - 1)
                upd = zv_in <= zbuf[p_off] + 0.04
                zbuf[p_off[upd]] = zv_in[upd]
                cbuf[p_off[upd]] = cv_in[upd]

        z_img = zbuf.reshape(H, W)
        c_img = cbuf.reshape(H, W, 3)
        hole = (z_img > 1e5).astype(np.uint8)
        if np.any(hole):
            c_img = cv2.inpaint(c_img, hole, 5, cv2.INPAINT_TELEA)
            d_tmp = np.where(z_img > 1e5, float(np.median(depth)), z_img).astype(np.float32)
            z_img = cv2.GaussianBlur(d_tmp, (7, 7), 0)
        conf = np.where(hole > 0, 150, 230).astype(np.uint8)
        return c_img, np.clip(z_img, 0.5, 11.5).astype(np.float32), conf

    def _generate_from_image(
        self,
        sid: str,
        prompt: str,
        preset: dict[str, Any],
        upload_path: str | Path | None,
        intrinsics: CameraIntrinsics,
    ) -> WorldBundle:
        if upload_path and Path(upload_path).exists():
            img = np.array(Image.open(upload_path).convert("RGB").resize((intrinsics.width, intrinsics.height), Image.BILINEAR))
        else:
            img = np.array(Image.open("data/renders/living_dining_photorealistic.png").convert("RGB").resize((intrinsics.width, intrinsics.height), Image.BILINEAR))

        raw_d = _estimate_planar_interior_depth(img)
        depth = cv2.bilateralFilter(raw_d.astype(np.float32), d=9, sigmaColor=0.65, sigmaSpace=9.0)
        conf = np.full((intrinsics.height, intrinsics.width), 235, dtype=np.uint8)

        pivot = np.array([0.0, 1.5, -3.4], dtype=np.float32)
        c_pos = np.array([0.0, 1.65, 0.0], dtype=np.float32)
        c_extr = CameraExtrinsics(c_pos.tolist(), look_at_quaternion_rub(c_pos, pivot))

        l_pos = np.array([-0.55, 1.65, 0.12], dtype=np.float32)
        l_extr = CameraExtrinsics(l_pos.tolist(), look_at_quaternion_rub(l_pos, pivot))
        l_rgb, l_d, l_conf = self._warp_frame_zbuffer(img, depth, intrinsics, c_extr, l_extr)

        r_pos = np.array([0.55, 1.65, 0.12], dtype=np.float32)
        r_extr = CameraExtrinsics(r_pos.tolist(), look_at_quaternion_rub(r_pos, pivot))
        r_rgb, r_d, r_conf = self._warp_frame_zbuffer(img, depth, intrinsics, c_extr, r_extr)

        frames = [
            WorldFrame("orbit_left", "Left Orbit", l_rgb, l_d, l_conf, intrinsics, l_extr),
            WorldFrame("primary_view", "Primary View", img, depth, conf, intrinsics, c_extr),
            WorldFrame("orbit_right", "Right Orbit", r_rgb, r_d, r_conf, intrinsics, r_extr),
        ]
        return WorldBundle(scene_id=sid, title=prompt[:55] or f"Image World ({preset['label']})", frames=frames, rooms=[])

    @staticmethod
    def _equirectangular_to_perspective(
        equirect: np.ndarray,
        yaw_deg: float,
        pitch_deg: float = 0.0,
        fov_deg: float = 76.0,
        out_w: int = 1280,
        out_h: int = 720,
        is_depth: bool = False,
    ) -> np.ndarray:
        """Exact rectilinear perspective projection from a 360° equirectangular panorama."""
        eh, ew = equirect.shape[:2]
        f = 0.5 * out_w / np.tan(np.radians(fov_deg * 0.5))
        xs = np.arange(out_w, dtype=np.float32) - 0.5 * out_w
        ys = 0.5 * out_h - np.arange(out_h, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        dirs = np.stack([gx, gy, -np.full_like(gx, f)], axis=-1)
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True) + 1e-12

        yr = np.radians(yaw_deg)
        pr = np.radians(pitch_deg)
        Rx = np.array([[1, 0, 0], [0, np.cos(pr), -np.sin(pr)], [0, np.sin(pr), np.cos(pr)]], dtype=np.float32)
        Ry = np.array([[np.cos(yr), 0, -np.sin(yr)], [0, 1, 0], [np.sin(yr), 0, np.cos(yr)]], dtype=np.float32)
        world_dirs = dirs @ (Ry @ Rx).T

        theta = np.arctan2(world_dirs[..., 0], -world_dirs[..., 2])
        phi = np.arcsin(np.clip(world_dirs[..., 1], -0.9999, 0.9999))

        map_x = ((theta / (2.0 * np.pi) + 0.5) * ew).astype(np.float32)
        map_x = (map_x - 0.5 * ew) % ew
        map_y = np.clip((0.5 - phi / np.pi) * eh, 0, eh - 1).astype(np.float32)

        proj = cv2.remap(equirect, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        if is_depth:
            cos_cam = -dirs[..., 2]
            proj = np.clip(proj.astype(np.float32) * cos_cam, 0.8, 10.5).astype(np.float32)
        return proj

    @staticmethod
    def _stitch_perspective_to_equirectangular(
        frames: list[WorldFrame],
        out_w: int = 1536,
        out_h: int = 768,
    ) -> np.ndarray:
        """Blend rendered perspective views back onto an equirectangular sphere seamlessly."""
        u_grid, v_grid = np.meshgrid(np.arange(out_w, dtype=np.float32), np.arange(out_h, dtype=np.float32))
        theta = (u_grid / float(out_w)) * 2.0 * np.pi
        phi = (0.5 - v_grid / float(out_h)) * np.pi
        world_dirs = np.stack([
            np.cos(phi) * np.sin(theta),
            np.sin(phi),
            -np.cos(phi) * np.cos(theta),
        ], axis=-1)

        acc = np.zeros((out_h, out_w, 3), dtype=np.float32)
        wsum = np.zeros((out_h, out_w, 1), dtype=np.float32)

        for fr in frames:
            R_wc = fr.extrinsics.rotation_matrix().T
            c_dirs = world_dirs @ R_wc.T
            z = -c_dirs[..., 2]
            valid = z > 0.15
            intr = fr.intrinsics
            H, W = fr.rgb.shape[:2]
            fx_px = np.where(valid, c_dirs[..., 0] * intr.fx / np.maximum(z, 1e-4) + intr.cx, -1.0)
            fy_px = np.where(valid, -c_dirs[..., 1] * intr.fy / np.maximum(z, 1e-4) + intr.cy, -1.0)
            inb = valid & (fx_px >= 0) & (fx_px < W - 1) & (fy_px >= 0) & (fy_px < H - 1)
            if not np.any(inb):
                continue
            sampled = cv2.remap(fr.rgb, fx_px.astype(np.float32), fy_px.astype(np.float32), cv2.INTER_LINEAR)
            wx = np.minimum(fx_px / (W * 0.18), (W - 1 - fx_px) / (W * 0.18))
            wy = np.minimum(fy_px / (H * 0.18), (H - 1 - fy_px) / (H * 0.18))
            wt = np.where(inb, np.clip(np.minimum(wx, wy), 0.02, 1.0), 0.0)[..., None].astype(np.float32)
            acc += sampled.astype(np.float32) * wt
            wsum += wt

        res = np.where(wsum > 1e-4, acc / np.maximum(wsum, 1e-4), 180.0)
        return np.clip(res, 0, 255).astype(np.uint8)

    def _generate_from_panorama_with_eq(
        self,
        sid: str,
        prompt: str,
        preset: dict[str, Any],
        upload_path: str | Path | None,
        intrinsics: CameraIntrinsics,
    ) -> tuple[WorldBundle, np.ndarray, np.ndarray]:
        if upload_path and Path(upload_path).exists():
            pano = np.array(Image.open(upload_path).convert("RGB"))
        else:
            pano = np.array(Image.open("data/renders/master_bedroom_photorealistic.png").convert("RGB"))

        ph, pw = pano.shape[:2]
        pad_px = pw // 8
        pano_wrap = np.concatenate([pano[:, -pad_px:], pano, pano[:, :pad_px]], axis=1)
        eq_depth_wrap = _estimate_planar_interior_depth(pano_wrap)
        eq_depth = eq_depth_wrap[:, pad_px:pad_px + pw].astype(np.float32)
        blend_w = min(24, pw // 16)
        alpha = np.linspace(0.0, 1.0, blend_w, dtype=np.float32)[None, :]
        left_d = eq_depth[:, :blend_w].copy()
        right_d = eq_depth[:, -blend_w:].copy()
        mid_d = 0.5 * (left_d + right_d)
        eq_depth[:, :blend_w] = alpha * left_d + (1.0 - alpha) * mid_d
        eq_depth[:, -blend_w:] = (1.0 - alpha) * right_d + alpha * mid_d

        pano_f = 0.5 * intrinsics.width / np.tan(np.radians(76.0 * 0.5))
        pano_intr = CameraIntrinsics(fx=float(pano_f), fy=float(pano_f), cx=intrinsics.cx, cy=intrinsics.cy, width=intrinsics.width, height=intrinsics.height)
        frames: list[WorldFrame] = []
        for idx in range(6):
            yaw_deg = idx * 60.0
            rgb = self._equirectangular_to_perspective(pano, yaw_deg=yaw_deg, fov_deg=76.0, out_w=intrinsics.width, out_h=intrinsics.height, is_depth=False)
            depth = self._equirectangular_to_perspective(eq_depth, yaw_deg=yaw_deg, fov_deg=76.0, out_w=intrinsics.width, out_h=intrinsics.height, is_depth=True)
            conf = np.full((intrinsics.height, intrinsics.width), 232, dtype=np.uint8)
            rad = np.radians(yaw_deg)
            tgt = np.array([np.sin(rad) * 3.0, 1.65, -np.cos(rad) * 3.0], dtype=np.float32)
            extr = CameraExtrinsics([0.0, 1.65, 0.0], look_at_quaternion_rub(np.array([0.0, 1.65, 0.0]), tgt))
            frames.append(WorldFrame(f"pano_{idx+1}", f"360° View {int(yaw_deg)}°", rgb, depth, conf, pano_intr, extr))

        bundle = WorldBundle(scene_id=sid, title=prompt[:55] or f"360° Panorama ({preset['label']})", frames=frames, rooms=[])
        return bundle, pano, eq_depth

    def _generate_from_panorama(
        self,
        sid: str,
        prompt: str,
        preset: dict[str, Any],
        upload_path: str | Path | None,
        intrinsics: CameraIntrinsics,
    ) -> WorldBundle:
        bundle, _, _ = self._generate_from_panorama_with_eq(sid, prompt, preset, upload_path, intrinsics)
        return bundle

    def _estimate_video_poses(
        self,
        rgb_frames: list[np.ndarray],
        depths: list[np.ndarray],
        intrinsics: CameraIntrinsics,
    ) -> list[CameraExtrinsics]:
        """
        Estimate real relative camera motion across consecutive keyframes using ORB +
        RANSAC Essential-Matrix visual odometry & aligned depth scale ratios.
        """
        pos = np.array([0.0, 1.65, 0.0], dtype=np.float64)
        R_cw = np.eye(3, dtype=np.float64)
        extrinsics_list: list[CameraExtrinsics] = [
            CameraExtrinsics(pos.astype(np.float32).tolist(), self._rot_mat_to_quat_rub(R_cw.astype(np.float32)))
        ]

        orb = cv2.ORB_create(800)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        K = np.array([[intrinsics.fx, 0, intrinsics.cx], [0, intrinsics.fy, intrinsics.cy], [0, 0, 1]], dtype=np.float64)

        g_prev = cv2.cvtColor(rgb_frames[0], cv2.COLOR_RGB2GRAY)
        kp_prev, des_prev = orb.detectAndCompute(g_prev, None)

        for i in range(1, len(rgb_frames)):
            g_cur = cv2.cvtColor(rgb_frames[i], cv2.COLOR_RGB2GRAY)
            kp_cur, des_cur = orb.detectAndCompute(g_cur, None)

            R_step = np.eye(3, dtype=np.float64)
            t_step = np.array([0.0, 0.0, -0.55], dtype=np.float64)

            if des_prev is not None and des_cur is not None and len(des_prev) >= 20 and len(des_cur) >= 20:
                matches = sorted(bf.match(des_prev, des_cur), key=lambda m: m.distance)[:120]
                if len(matches) >= 14:
                    pts1 = np.float32([kp_prev[m.queryIdx].pt for m in matches])
                    pts2 = np.float32([kp_cur[m.trainIdx].pt for m in matches])

                    u1 = np.clip(pts1[:, 0].astype(np.int32), 0, intrinsics.width - 1)
                    v1 = np.clip(pts1[:, 1].astype(np.int32), 0, intrinsics.height - 1)
                    u2 = np.clip(pts2[:, 0].astype(np.int32), 0, intrinsics.width - 1)
                    v2 = np.clip(pts2[:, 1].astype(np.int32), 0, intrinsics.height - 1)
                    ratios = depths[i - 1][v1, u1] / np.maximum(depths[i][v2, u2], 0.4)
                    med_ratio = float(np.clip(np.median(ratios), 0.72, 1.38))
                    depths[i] = np.clip(depths[i] * med_ratio, 0.8, 11.0).astype(np.float32)

                    E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.99, threshold=1.5)
                    if E is not None and E.shape == (3, 3):
                        inliers, R_rel, t_rel, _ = cv2.recoverPose(E, pts1, pts2, K, mask=mask)
                        if inliers >= 10:
                            C_cv_to_rub = np.diag([1.0, -1.0, -1.0])
                            R_rub = C_cv_to_rub @ R_rel.T @ C_cv_to_rub
                            ang = float(np.arccos(np.clip((np.trace(R_rub) - 1.0) * 0.5, -1.0, 1.0)))
                            if ang < np.radians(40.0):
                                R_step = R_rub
                            t_rub = C_cv_to_rub @ (-R_rel.T @ t_rel.flatten())
                            nrm = float(np.linalg.norm(t_rub))
                            if nrm > 1e-4:
                                t_step = (t_rub / nrm) * 0.55

            pos = pos + R_cw @ t_step
            R_cw = R_cw @ R_step
            extrinsics_list.append(
                CameraExtrinsics(pos.astype(np.float32).tolist(), self._rot_mat_to_quat_rub(R_cw.astype(np.float32)))
            )
            kp_prev, des_prev = kp_cur, des_cur

        return extrinsics_list

    def _generate_from_video(
        self,
        sid: str,
        prompt: str,
        preset: dict[str, Any],
        upload_path: str | Path | None,
        intrinsics: CameraIntrinsics,
    ) -> WorldBundle:
        extracted_rgb: list[np.ndarray] = []
        if upload_path and Path(upload_path).exists():
            cap = cv2.VideoCapture(str(upload_path))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 60
            sample_indices = np.linspace(0, max(0, total - 1), 8, dtype=int)
            for idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, bgr = cap.read()
                if ok:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    rgb = cv2.resize(rgb, (intrinsics.width, intrinsics.height), interpolation=cv2.INTER_LINEAR)
                    if not extracted_rgb or float(np.mean(np.abs(rgb.astype(np.float32) - extracted_rgb[-1].astype(np.float32)))) > 2.0:
                        extracted_rgb.append(rgb)
            cap.release()

        if not extracted_rgb:
            return self._generate_from_image(sid, prompt or "Video Walkthrough World", preset, None, intrinsics)

        depths = [
            cv2.bilateralFilter(_estimate_planar_interior_depth(rgb).astype(np.float32), d=9, sigmaColor=0.65, sigmaSpace=9.0)
            for rgb in extracted_rgb
        ]
        poses = self._estimate_video_poses(extracted_rgb, depths, intrinsics)

        frames: list[WorldFrame] = []
        for idx, (rgb, depth, extr) in enumerate(zip(extracted_rgb, depths, poses)):
            conf = np.full((intrinsics.height, intrinsics.width), 228, dtype=np.uint8)
            frames.append(WorldFrame(f"vid_{idx+1}", f"Keyframe {idx+1}", rgb, depth, conf, intrinsics, extr))

        return WorldBundle(scene_id=sid, title=prompt[:55] or "Video Walkthrough World", frames=frames, rooms=[])
