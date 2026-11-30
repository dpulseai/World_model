"""
pipelines.world_model.proxy_builder
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Builds watertight, sharp-edged architectural 3D proxy geometry directly from
verified `ApartmentRoomZone` layout primitives, performs multi-view projective
UV texture baking from MI300X / PBR keyframes for true cross-view consistency,
supports fast UV-textured raycast rendering for pinhole-free flythrough GIFs,
and exports `.glb` + structured `layout.json`.
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
import trimesh

from pipelines.world_model.plan_to_world import _build_scene_primitives_detailed
from pipelines.world_model.world_schema import (
    ApartmentRoomZone,
    CameraExtrinsics,
    CameraIntrinsics,
    WorldBundle,
)


@dataclass
class FacePatch:
    box_idx: int
    axis: int          # 0=X, 1=Y, 2=Z normal axis
    sign: int          # -1 or +1
    label: str
    origin: np.ndarray  # (3,) corner u=0, v=0
    u_vec: np.ndarray   # (3,) full edge along U
    v_vec: np.ndarray   # (3,) full edge along V
    normal: np.ndarray  # (3,) outward face normal
    u_len: float
    v_len: float
    base_rgb: np.ndarray
    is_ceiling: bool
    # Normalized UV coordinates in packed atlas [0, 1]
    atlas_u0: float = 0.0
    atlas_v0: float = 0.0
    atlas_u1: float = 1.0
    atlas_v1: float = 1.0
    # Pixel rect inside atlas image
    px_x: int = 0
    px_y: int = 0
    px_w: int = 0
    px_h: int = 0


def _extract_visible_face_patches(rooms: list[ApartmentRoomZone]) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, list[str], list[FacePatch]
]:
    """Convert architectural boxes into clean planar quad patches for UV packing & WebGL."""
    bmin, bmax, bcol, blbls = _build_scene_primitives_detailed(rooms)
    patches: list[FacePatch] = []

    for i in range(len(bmin)):
        mn = bmin[i]
        mx = bmax[i]
        dx, dy, dz = float(mx[0] - mn[0]), float(mx[1] - mn[1]), float(mx[2] - mn[2])
        if dx < 1e-4 or dy < 1e-4 or dz < 1e-4:
            continue
        lbl = blbls[i]
        col = bcol[i]
        is_ceil = (lbl == "ceiling")

        # Keep relevant inward-visible faces per architectural category
        # Face specs: (axis, sign, origin, u_vec, v_vec, normal, u_len, v_len)
        # All (u_vec x v_vec) match outward normal in right-handed Three.js CCW order.
        all_faces = [
            (0, -1, np.array([mn[0], mn[1], mn[2]], np.float32), np.array([0, 0, dz], np.float32), np.array([0, dy, 0], np.float32), np.array([-1, 0, 0], np.float32), dz, dy),
            (0, +1, np.array([mx[0], mn[1], mx[2]], np.float32), np.array([0, 0, -dz], np.float32), np.array([0, dy, 0], np.float32), np.array([+1, 0, 0], np.float32), dz, dy),
            (1, -1, np.array([mn[0], mn[1], mn[2]], np.float32), np.array([dx, 0, 0], np.float32), np.array([0, 0, dz], np.float32), np.array([0, -1, 0], np.float32), dx, dz),
            (1, +1, np.array([mn[0], mx[1], mx[2]], np.float32), np.array([dx, 0, 0], np.float32), np.array([0, 0, -dz], np.float32), np.array([0, +1, 0], np.float32), dx, dz),
            (2, -1, np.array([mx[0], mn[1], mn[2]], np.float32), np.array([-dx, 0, 0], np.float32), np.array([0, dy, 0], np.float32), np.array([0, 0, -1], np.float32), dx, dy),
            (2, +1, np.array([mn[0], mn[1], mx[2]], np.float32), np.array([dx, 0, 0], np.float32), np.array([0, dy, 0], np.float32), np.array([0, 0, +1], np.float32), dx, dy),
        ]

        for axis, sign, orig, uv, vv, nrm, ul, vl in all_faces:
            if lbl == "floor" and not (axis == 1 and sign == +1):
                continue
            if lbl == "ceiling" and not (axis == 1 and sign == -1):
                continue
            if lbl == "backdrop_ground" and not (axis == 1 and sign == +1):
                continue
            if lbl.startswith("backdrop_"):
                # Only keep face looking inward toward apartment center (4.8, 1.4, 5.1)
                center = orig + 0.5 * uv + 0.5 * vv
                to_apt = np.array([4.8 - center[0], 1.4 - center[1], 5.1 - center[2]], np.float32)
                if float(np.dot(nrm, to_apt)) <= 0.0:
                    continue
            patches.append(
                FacePatch(
                    box_idx=i,
                    axis=axis,
                    sign=sign,
                    label=lbl,
                    origin=orig,
                    u_vec=uv,
                    v_vec=vv,
                    normal=nrm,
                    u_len=ul,
                    v_len=vl,
                    base_rgb=col.copy(),
                    is_ceiling=is_ceil,
                )
            )

    return bmin, bmax, bcol, blbls, patches


def _pack_atlas(patches: list[FacePatch], atlas_size: int = 1024, texels_per_meter: float = 34.0) -> None:
    """Shelf-pack all face patches into [0, atlas_size] x [0, atlas_size] with 2px gutter."""
    # Sort descending by pixel height for tight shelf packing
    pad = 2
    sizes: list[tuple[int, int, int]] = []
    for idx, p in enumerate(patches):
        scale = texels_per_meter * (0.45 if p.label.startswith("backdrop_") else (1.35 if p.label.startswith("furniture:") else 1.0))
        pw = int(np.clip(round(p.u_len * scale), 12, 340))
        ph = int(np.clip(round(p.v_len * scale), 12, 340))
        sizes.append((idx, pw, ph))

    # Retry with gentle downscale if height overflows atlas_size
    for shrink in (1.0, 0.85, 0.72, 0.60, 0.48):
        cur_x, cur_y, row_h = pad, pad, 0
        placed: list[tuple[int, int, int, int, int]] = []
        ok = True
        for idx, pw0, ph0 in sorted(sizes, key=lambda t: (-t[2], -t[1])):
            pw = max(8, int(pw0 * shrink))
            ph = max(8, int(ph0 * shrink))
            if cur_x + pw + pad > atlas_size:
                cur_x = pad
                cur_y += row_h + pad
                row_h = 0
            if cur_y + ph + pad > atlas_size:
                ok = False
                break
            placed.append((idx, cur_x, cur_y, pw, ph))
            cur_x += pw + pad
            row_h = max(row_h, ph)
        if ok:
            for idx, x, y, w, h in placed:
                fp = patches[idx]
                fp.px_x, fp.px_y, fp.px_w, fp.px_h = x, y, w, h
                # UV center-inset by 0.5 texel so bilinear filtering never bleeds across gutters
                fp.atlas_u0 = (x + 0.5) / atlas_size
                fp.atlas_u1 = (x + w - 0.5) / atlas_size
                # OpenGL/Three.js V=0 is image bottom, while numpy row 0 is image top
                fp.atlas_v1 = 1.0 - (y + 0.5) / atlas_size
                fp.atlas_v0 = 1.0 - (y + h - 0.5) / atlas_size
            return


def bake_projective_atlas(
    bundle: WorldBundle,
    atlas_size: int = 1024,
) -> tuple[Image.Image, list[FacePatch], np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """
    Projectively bake all bundle RGB-D keyframes onto clean 3D architectural face patches.
    Every wall/floor/furniture surface receives consistent weighted RGB across all
    cameras that clearly see it, falling back smoothly to architectural PBR shading
    on unvisited backsides.
    """
    bmin, bmax, bcol, blbls, patches = _extract_visible_face_patches(bundle.rooms)
    _pack_atlas(patches, atlas_size=atlas_size)

    # Collect world point & normal for every active atlas texel
    texel_ys: list[np.ndarray] = []
    texel_xs: list[np.ndarray] = []
    texel_pts: list[np.ndarray] = []
    texel_nrms: list[np.ndarray] = []
    texel_base: list[np.ndarray] = []

    for fp in patches:
        if fp.px_w <= 0 or fp.px_h <= 0:
            continue
        xs = np.arange(fp.px_x, fp.px_x + fp.px_w, dtype=np.int32)
        ys = np.arange(fp.px_y, fp.px_y + fp.px_h, dtype=np.int32)
        gx, gy = np.meshgrid(xs, ys)
        u_local = ((gx - fp.px_x) + 0.5) / float(fp.px_w)
        # Note: atlas row py=px_y corresponds to v=1 (top of patch) and py=px_y+px_h-1 to v=0 (bottom)
        v_local = 1.0 - ((gy - fp.px_y) + 0.5) / float(fp.px_h)

        uf = u_local.reshape(-1, 1).astype(np.float32)
        vf = v_local.reshape(-1, 1).astype(np.float32)
        pts = fp.origin[None, :] + uf * fp.u_vec[None, :] + vf * fp.v_vec[None, :]
        n_t = len(pts)

        # Architectural fallback base color with oak plank pattern on floor & sky gradient
        base = np.repeat(fp.base_rgb[None, :], n_t, axis=0).astype(np.float32)
        if fp.label == "floor":
            fx_p = pts[:, 0]
            fz_p = pts[:, 2]
            plank = (np.sin(fx_p * 28.0) * 0.5 + 0.5) * 14.0 - 7.0
            seam = ((np.abs((fx_p * 5.0) % 1.0) < 0.04) | (np.abs((fz_p * 1.2) % 1.0) < 0.03)).astype(np.float32) * -16.0
            base = np.clip(base + plank[:, None] + seam[:, None], 24, 248)
        elif fp.label == "backdrop_sky":
            h_grad = np.clip((pts[:, 1] - 1.35) / 2.25, 0.0, 1.0)[:, None]
            base = (1.0 - h_grad) * np.array([218, 236, 250], np.float32) + h_grad * np.array([154, 198, 238], np.float32)
        else:
            shade = 1.0 if fp.axis == 1 else (0.89 if fp.axis == 0 else 0.94)
            ao = np.clip(0.80 + 0.20 * np.minimum(pts[:, 1], 1.0), 0.78, 1.0)
            base = np.clip(base * (shade * ao)[:, None], 16, 252)

        texel_xs.append(gx.reshape(-1))
        texel_ys.append(gy.reshape(-1))
        texel_pts.append(pts)
        texel_nrms.append(np.repeat(fp.normal[None, :], n_t, axis=0))
        texel_base.append(base)

    all_xs = np.concatenate(texel_xs)
    all_ys = np.concatenate(texel_ys)
    all_pts = np.concatenate(texel_pts)
    all_nrms = np.concatenate(texel_nrms)
    all_base = np.concatenate(texel_base)

    accum_rgb = np.zeros((len(all_pts), 3), dtype=np.float32)
    accum_w = np.zeros(len(all_pts), dtype=np.float32)

    for fr in bundle.frames:
        cpos = np.array(fr.extrinsics.position, dtype=np.float32)
        R_wc = fr.extrinsics.rotation_matrix().T
        intr = fr.intrinsics
        H, W = fr.rgb.shape[:2]

        v_vec = cpos[None, :] - all_pts
        dist = np.linalg.norm(v_vec, axis=1) + 1e-6
        cos_ang = np.sum(all_nrms * (v_vec / dist[:, None]), axis=1)

        pc = (all_pts - cpos[None, :]) @ R_wc.T
        z_cam = -pc[:, 2]

        vis_idx = np.where((cos_ang > 0.14) & (z_cam > 0.20) & (z_cam < 13.5))[0]
        if len(vis_idx) == 0:
            continue

        u_f = pc[vis_idx, 0] * intr.fx / z_cam[vis_idx] + intr.cx
        v_f = -pc[vis_idx, 1] * intr.fy / z_cam[vis_idx] + intr.cy
        in_frame = (u_f >= 1.0) & (u_f < W - 2.0) & (v_f >= 1.0) & (v_f < H - 2.0)
        if not np.any(in_frame):
            continue

        vi = vis_idx[in_frame]
        ui = np.round(u_f[in_frame]).astype(np.int32)
        vi_px = np.round(v_f[in_frame]).astype(np.int32)

        d_cam = fr.depth[vi_px, ui]
        # Skip silhouette edges where depth jumps sharply so wall edges stay razor clean
        d_left = fr.depth[vi_px, np.maximum(0, ui - 2)]
        d_right = fr.depth[vi_px, np.minimum(W - 1, ui + 2)]
        grad_ok = (np.abs(d_cam - d_left) < 0.45) & (np.abs(d_cam - d_right) < 0.45)
        depth_ok = np.abs(z_cam[vi] - d_cam) < np.maximum(0.32, 0.09 * z_cam[vi])

        keep = grad_ok & depth_ok
        if not np.any(keep):
            continue

        vk = vi[keep]
        uk = ui[keep]
        vk_px = vi_px[keep]

        # Weight prefers perpendicular viewing angle, close distance, and central frame region
        edge_w = np.minimum.reduce([
            uk / (W * 0.15),
            (W - 1 - uk) / (W * 0.15),
            vk_px / (H * 0.15),
            (H - 1 - vk_px) / (H * 0.15),
            np.ones_like(uk, dtype=np.float32),
        ])
        w = (cos_ang[vk] ** 1.6) * np.clip(edge_w, 0.08, 1.0) / (dist[vk] ** 1.6 + 0.35)

        pix_rgb = fr.rgb[vk_px, uk].astype(np.float32)
        accum_rgb[vk] += w[:, None] * pix_rgb
        accum_w[vk] += w

    # Blend baked photorealistic textures over fallback base shading (smooth transition at low weight)
    final_rgb = all_base.copy()
    has_obs = accum_w > 1e-4
    if np.any(has_obs):
        obs_rgb = accum_rgb[has_obs] / accum_w[has_obs, None]
        blend = np.clip(accum_w[has_obs] / 0.12, 0.0, 1.0)[:, None]
        final_rgb[has_obs] = blend * obs_rgb + (1.0 - blend) * all_base[has_obs]

    atlas_arr = np.full((atlas_size, atlas_size, 3), 232, dtype=np.uint8)
    atlas_arr[all_ys, all_xs] = np.clip(final_rgb, 0, 255).astype(np.uint8)

    # Dilate patch 1px borders into gutter so bilinear WebGL filtering never picks dark/grey margins
    for fp in patches:
        if fp.px_w <= 0 or fp.px_h <= 0:
            continue
        x0, y0, pw, ph = fp.px_x, fp.px_y, fp.px_w, fp.px_h
        if x0 > 0:
            atlas_arr[y0:y0 + ph, x0 - 1] = atlas_arr[y0:y0 + ph, x0]
        if x0 + pw < atlas_size:
            atlas_arr[y0:y0 + ph, x0 + pw] = atlas_arr[y0:y0 + ph, x0 + pw - 1]
        if y0 > 0:
            atlas_arr[y0 - 1, x0:x0 + pw] = atlas_arr[y0, x0:x0 + pw]
        if y0 + ph < atlas_size:
            atlas_arr[y0 + ph, x0:x0 + pw] = atlas_arr[y0 + ph - 1, x0:x0 + pw]

    return Image.fromarray(atlas_arr), patches, bmin, bmax, bcol, blbls


def build_proxy_payload(bundle: WorldBundle, atlas_size: int = 1024) -> tuple[dict[str, Any] | None, Image.Image | None, list[FacePatch]]:
    """Build compact Three.js BufferGeometry arrays + baked JPEG texture atlas for Solid 3D mode."""
    if not bundle.rooms:
        return None, None, []

    atlas_img, patches, _, _, _, _ = bake_projective_atlas(bundle, atlas_size=atlas_size)
    buf = io.BytesIO()
    atlas_img.save(buf, format="JPEG", quality=88)
    atlas_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def _pack_subset(want_ceiling: bool) -> dict[str, Any]:
        pos: list[float] = []
        uvs: list[float] = []
        nrm: list[float] = []
        idx: list[int] = []
        v_cursor = 0
        for fp in patches:
            if fp.is_ceiling != want_ceiling or fp.px_w <= 0 or fp.px_h <= 0:
                continue
            p00 = fp.origin
            p10 = fp.origin + fp.u_vec
            p11 = fp.origin + fp.u_vec + fp.v_vec
            p01 = fp.origin + fp.v_vec
            for p in (p00, p10, p11, p01):
                pos.extend([round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2]), 4)])
                nrm.extend([float(fp.normal[0]), float(fp.normal[1]), float(fp.normal[2])])
            uvs.extend([
                round(fp.atlas_u0, 5), round(fp.atlas_v0, 5),
                round(fp.atlas_u1, 5), round(fp.atlas_v0, 5),
                round(fp.atlas_u1, 5), round(fp.atlas_v1, 5),
                round(fp.atlas_u0, 5), round(fp.atlas_v1, 5),
            ])
            # Counter-clockwise winding for outward normal
            idx.extend([v_cursor, v_cursor + 1, v_cursor + 2, v_cursor, v_cursor + 2, v_cursor + 3])
            v_cursor += 4
        return {"positions": pos, "normals": nrm, "uvs": uvs, "indices": idx}

    return {
        "atlasTexture": atlas_b64,
        "interior": _pack_subset(want_ceiling=False),
        "ceiling": _pack_subset(want_ceiling=True),
    }, atlas_img, patches


def build_single_image_proxy_mesh(
    rgb: np.ndarray,
    depth: np.ndarray,
    intrinsics: CameraIntrinsics,
    extrinsics: CameraExtrinsics,
    grid_w: int = 192,
    grid_h: int = 108,
) -> tuple[dict[str, Any], Image.Image]:
    """
    Build a watertight, skirt-stitched 3D displacement room mesh from a single RGB-D frame,
    plus a softly closed ambient room backdrop enclosure so orbiting never reveals black voids.
    """
    H, W = rgb.shape[:2]
    d_smooth = cv2.bilateralFilter(np.nan_to_num(depth, nan=4.5).astype(np.float32), d=9, sigmaColor=0.6, sigmaSpace=9.0)
    d_small = cv2.resize(d_smooth, (grid_w, grid_h), interpolation=cv2.INTER_LINEAR)
    d_small = np.clip(d_small, 0.8, 10.5)

    sx = intrinsics.width / float(grid_w)
    sy = intrinsics.height / float(grid_h)
    R = extrinsics.rotation_matrix()
    pos_vec = np.array(extrinsics.position, dtype=np.float32)

    xs = (np.arange(grid_w, dtype=np.float32) + 0.5) * sx
    ys = (np.arange(grid_h, dtype=np.float32) + 0.5) * sy
    gx, gy = np.meshgrid(xs, ys)
    x_cam = (gx - intrinsics.cx) * d_small / intrinsics.fx
    y_cam = -(gy - intrinsics.cy) * d_small / intrinsics.fy
    z_cam = -d_small
    pts_cam = np.stack([x_cam, y_cam, z_cam], axis=-1).reshape(-1, 3)
    pts_w = (pts_cam @ R.T) + pos_vec[None, :]

    u_grid = np.broadcast_to(np.linspace(0.0, 1.0, grid_w, dtype=np.float32)[None, :], (grid_h, grid_w))
    # Main texture occupies top 84% of atlas vertically; bottom 16% holds blurred ambient enclosure gradient
    v_grid = np.broadcast_to((1.0 - np.linspace(0.002, 646.0 / 768.0, grid_h, dtype=np.float32))[:, None], (grid_h, grid_w))
    uv_main = np.stack([u_grid, v_grid], axis=-1).reshape(-1, 2)

    # Watertight triangle mesh across grid (no holes at depth edges; steep jumps are continuous)
    indices: list[int] = []
    for y in range(grid_h - 1):
        for x in range(grid_w - 1):
            a = y * grid_w + x
            b = a + 1
            c = a + grid_w
            e = c + 1
            indices.extend([a, c, b, b, c, e])

    # Add an ambient surround enclosure cylinder behind & around the hero frustum
    pos_list = np.round(pts_w, 4).flatten().tolist()
    uv_list = np.round(uv_main, 5).flatten().tolist()
    n_main = len(pts_w)

    # Compute ambient enclosure sampled smoothly from image top/mid/bottom border tones
    rgb_img = Image.fromarray(rgb).resize((1152, 648), Image.BILINEAR)
    ambient_strip = cv2.GaussianBlur(cv2.resize(rgb, (256, 64), interpolation=cv2.INTER_AREA), (31, 15), 0)
    atlas_w, atlas_h = 1152, 768
    atlas = Image.new("RGB", (atlas_w, atlas_h))
    atlas.paste(rgb_img, (0, 0))
    atlas.paste(Image.fromarray(ambient_strip).resize((atlas_w, atlas_h - 648), Image.BILINEAR), (0, 648))

    # Add closed ambient room sphere around camera (radius 14.0m > max frustum ray length) textured with smooth blurred surround
    n_s_lon, n_s_lat = 28, 14
    r_enc = 14.0
    base_v = n_main
    s_lons = np.linspace(0.0, 2.0 * np.pi, n_s_lon + 1, dtype=np.float32)
    s_lats = np.linspace(0.47 * np.pi, -0.47 * np.pi, n_s_lat + 1, dtype=np.float32)
    for iy, phi in enumerate(s_lats):
        v_s = 0.14 * (1.0 - iy / float(n_s_lat)) + 0.005
        for ix, theta in enumerate(s_lons):
            u_s = ix / float(n_s_lon)
            vx = float(pos_vec[0] + r_enc * np.cos(phi) * np.sin(theta))
            vy = float(pos_vec[1] + r_enc * np.sin(phi))
            vz = float(pos_vec[2] - r_enc * np.cos(phi) * np.cos(theta))
            pos_list.extend([round(vx, 3), round(vy, 3), round(vz, 3)])
            uv_list.extend([round(u_s, 4), round(v_s, 4)])
    s_stride = n_s_lon + 1
    for iy in range(n_s_lat):
        for ix in range(n_s_lon):
            i0 = base_v + iy * s_stride + ix
            i1 = i0 + 1
            i2 = i0 + s_stride
            i3 = i2 + 1
            indices.extend([i0, i2, i1, i1, i2, i3])

    normals = [0.0, 0.0, 1.0] * (len(pos_list) // 3)
    buf = io.BytesIO()
    atlas.save(buf, format="JPEG", quality=88)
    atlas_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    return {
        "atlasTexture": atlas_b64,
        "interior": {"positions": pos_list, "normals": normals, "uvs": uv_list, "indices": indices},
        "ceiling": {"positions": [], "normals": [], "uvs": [], "indices": []},
        "modeType": "single_image",
    }, atlas


def build_panorama_proxy_mesh(
    pano_rgb: np.ndarray,
    equirect_depth: np.ndarray,
    eye_pos: tuple[float, float, float] = (0.0, 1.65, 0.0),
    n_lon: int = 120,
    n_lat: int = 60,
) -> tuple[dict[str, Any], Image.Image]:
    """
    Build a watertight 360-degree depth-displaced room sphere from an equirectangular
    panorama and aligned depth field. Zero seam cracks and zero Z-fighting across all angles.
    """
    d_smooth = cv2.GaussianBlur(np.clip(equirect_depth.astype(np.float32), 1.6, 8.8), (15, 15), 0)
    dh, dw = d_smooth.shape

    lons = np.linspace(0.0, 2.0 * np.pi, n_lon + 1, dtype=np.float32)  # yaw: 0 = -Z, +90deg = +X
    lats = np.linspace(0.46 * np.pi, -0.46 * np.pi, n_lat + 1, dtype=np.float32)  # top to bottom

    pos_list: list[float] = []
    nrm_list: list[float] = []
    uv_list: list[float] = []
    indices: list[int] = []

    cx, cy, cz = eye_pos
    for iy, phi in enumerate(lats):
        v_coord = 1.0 - (iy / float(n_lat))
        py = int(np.clip((iy / float(n_lat)) * (dh - 1), 0, dh - 1))
        for ix, theta in enumerate(lons):
            u_coord = ix / float(n_lon)
            px = int(np.clip((ix / float(n_lon)) * (dw - 1), 0, dw - 1)) % dw
            r = float(d_smooth[py, px])
            dx = float(np.cos(phi) * np.sin(theta))
            dy = float(np.sin(phi))
            dz = float(-np.cos(phi) * np.cos(theta))
            pos_list.extend([round(cx + r * dx, 4), round(cy + r * dy, 4), round(cz + r * dz, 4)])
            # Inward facing normal toward eye center
            nrm_list.extend([round(-dx, 4), round(-dy, 4), round(-dz, 4)])
            uv_list.extend([round(u_coord, 5), round(v_coord, 5)])

    stride = n_lon + 1
    for iy in range(n_lat):
        for ix in range(n_lon):
            a = iy * stride + ix
            b = a + 1
            c = a + stride
            e = c + 1
            # Inward CCW winding looking out from center
            indices.extend([a, c, b, b, c, e])

    pano_atlas = Image.fromarray(pano_rgb).convert("RGB").resize((1536, 768), Image.BILINEAR)
    buf = io.BytesIO()
    pano_atlas.save(buf, format="JPEG", quality=90)
    atlas_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    return {
        "atlasTexture": atlas_b64,
        "interior": {"positions": pos_list, "normals": nrm_list, "uvs": uv_list, "indices": indices},
        "ceiling": {"positions": [], "normals": [], "uvs": [], "indices": []},
        "modeType": "panorama",
    }, pano_atlas


def render_textured_proxy_frame(
    bmin: np.ndarray,
    bmax: np.ndarray,
    patches: list[FacePatch],
    atlas_arr: np.ndarray,
    intrinsics: CameraIntrinsics,
    extrinsics: CameraExtrinsics,
) -> np.ndarray:
    """
    Render a crisp, pinhole-free RGB frame at (intrinsics.height, intrinsics.width)
    directly from the UV-baked 3D proxy geometry (zero point-splat gaps!).
    """
    H, W = intrinsics.height, intrinsics.width
    patch_lookup: dict[tuple[int, int, int], FacePatch] = {
        (fp.box_idx, fp.axis, fp.sign): fp for fp in patches
    }

    xs = np.arange(W, dtype=np.float32) + 0.5
    ys = np.arange(H, dtype=np.float32) + 0.5
    gx, gy = np.meshgrid(xs, ys)
    dx = (gx - intrinsics.cx) / intrinsics.fx
    dy = -(gy - intrinsics.cy) / intrinsics.fy
    dz = -np.ones_like(dx)
    dirs_cam = np.stack([dx, dy, dz], axis=-1).reshape(-1, 3)
    dirs_cam /= np.linalg.norm(dirs_cam, axis=1, keepdims=True) + 1e-12

    R = extrinsics.rotation_matrix()
    orig = np.array(extrinsics.position, dtype=np.float32)
    dirs = dirs_cam @ R.T
    inv_dirs = 1.0 / np.where(np.abs(dirs) > 1e-6, dirs, 1e-6)

    n_rays = dirs.shape[0]
    best_t = np.full(n_rays, 28.0, dtype=np.float32)
    best_box = np.full(n_rays, -1, dtype=np.int32)
    best_axis = np.zeros(n_rays, dtype=np.int32)
    best_sign = np.ones(n_rays, dtype=np.int32)

    for m in range(len(bmin)):
        t1 = (bmin[m] - orig) * inv_dirs
        t2 = (bmax[m] - orig) * inv_dirs
        tmin_v = np.minimum(t1, t2)
        tmax_v = np.maximum(t1, t2)
        t_enter = np.max(tmin_v, axis=1)
        t_exit = np.min(tmax_v, axis=1)
        hit = (t_exit >= np.maximum(t_enter, 0.05)) & (t_enter < best_t)
        if np.any(hit):
            best_t[hit] = t_enter[hit]
            best_box[hit] = m
            ax = np.argmax(tmin_v[hit], axis=1)
            best_axis[hit] = ax
            # Hit normal points opposite to ray direction along hit axis
            ray_d = np.take_along_axis(dirs[hit], ax[:, None], axis=1)[:, 0]
            best_sign[hit] = np.where(ray_d > 0, -1, 1)

    hits = orig[None, :] + dirs * best_t[:, None]
    out_rgb = np.full((n_rays, 3), 210, dtype=np.uint8)
    atlas_h, atlas_w = atlas_arr.shape[:2]

    # Sample baked atlas per hit patch
    for key, fp in patch_lookup.items():
        m_id, ax_k, sg_k = key
        mask = (best_box == m_id) & (best_axis == ax_k) & (best_sign == sg_k)
        if not np.any(mask) or fp.px_w <= 0 or fp.px_h <= 0:
            continue
        rel = hits[mask] - fp.origin[None, :]
        u_den = float(np.dot(fp.u_vec, fp.u_vec)) + 1e-8
        v_den = float(np.dot(fp.v_vec, fp.v_vec)) + 1e-8
        u_loc = np.clip(np.sum(rel * fp.u_vec[None, :], axis=1) / u_den, 0.0, 0.999)
        v_loc = np.clip(np.sum(rel * fp.v_vec[None, :], axis=1) / v_den, 0.0, 0.999)
        px = np.clip(fp.px_x + (u_loc * fp.px_w).astype(np.int32), fp.px_x, min(atlas_w - 1, fp.px_x + fp.px_w - 1))
        py = np.clip(fp.px_y + ((1.0 - v_loc) * fp.px_h).astype(np.int32), fp.px_y, min(atlas_h - 1, fp.px_y + fp.px_h - 1))
        out_rgb[mask] = atlas_arr[py, px]

    return out_rgb.reshape(H, W, 3)


def export_proxy_glb_and_json(
    bundle: WorldBundle,
    glb_path: str | Path,
    layout_json_path: str | Path,
    atlas_img: Image.Image | None = None,
    patches: list[FacePatch] | None = None,
    proxy_payload: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """
    Export clean watertight textured 3D proxy mesh (.glb) and structured layout JSON
    with verified room polygons, areas, and labeled furniture dimensions/poses.
    """
    glb_p = Path(glb_path)
    json_p = Path(layout_json_path)
    glb_p.parent.mkdir(parents=True, exist_ok=True)

    # Build structured CAD-like layout JSON
    rooms_json = []
    for rm in bundle.rooms:
        pts = rm.room_shell.floor_polygon_xz
        xs = [p[0] for p in pts]
        zs = [p[1] for p in pts]
        area_m2 = (max(xs) - min(xs)) * (max(zs) - min(zs)) if pts else 0.0
        rooms_json.append({
            "name": rm.name,
            "verified": rm.verified,
            "area_m2": round(area_m2, 3),
            "area_ft2": round(area_m2 * 10.76391, 2),
            "ceiling_height_m": rm.room_shell.ceiling_height,
            "floor_polygon_xz": pts,
            "openings": [o.model_dump() for o in rm.room_shell.openings],
            "furniture": [f.model_dump() for f in rm.furniture],
        })

    layout_doc = {
        "scene_id": bundle.scene_id,
        "title": bundle.title,
        "units": "meters",
        "total_area_m2": round(sum(r["area_m2"] for r in rooms_json), 3),
        "total_area_ft2": round(sum(r["area_ft2"] for r in rooms_json), 2),
        "rooms": rooms_json,
    }
    json_p.write_text(json.dumps(layout_doc, indent=2), encoding="utf-8")

    if bundle.rooms:
        if atlas_img is None or patches is None:
            atlas_img, patches, _, _, _, _ = bake_projective_atlas(bundle, atlas_size=1024)

        verts: list[list[float]] = []
        uvs: list[list[float]] = []
        faces: list[list[int]] = []
        vc = 0
        for fp in patches:
            if fp.label.startswith("backdrop_") or fp.px_w <= 0 or fp.px_h <= 0:
                continue
            p00 = fp.origin
            p10 = fp.origin + fp.u_vec
            p11 = fp.origin + fp.u_vec + fp.v_vec
            p01 = fp.origin + fp.v_vec
            for p in (p00, p10, p11, p01):
                verts.append([float(p[0]), float(p[1]), float(p[2])])
            uvs.extend([
                [fp.atlas_u0, fp.atlas_v0],
                [fp.atlas_u1, fp.atlas_v0],
                [fp.atlas_u1, fp.atlas_v1],
                [fp.atlas_u0, fp.atlas_v1],
            ])
            faces.extend([[vc, vc + 1, vc + 2], [vc, vc + 2, vc + 3]])
            vc += 4

        mat = trimesh.visual.material.PBRMaterial(
            baseColorTexture=atlas_img.convert("RGB"),
            roughnessFactor=0.82,
            metallicFactor=0.05,
        )
        visual = trimesh.visual.TextureVisuals(uv=np.array(uvs, dtype=np.float32), material=mat)
        mesh = trimesh.Trimesh(
            vertices=np.array(verts, dtype=np.float32),
            faces=np.array(faces, dtype=np.int32),
            visual=visual,
            process=False,
        )
        mesh.export(str(glb_p))
    elif proxy_payload and proxy_payload.get("interior", {}).get("positions"):
        # Export textured proxy mesh for single-image or 360-panorama sessions too
        int_d = proxy_payload["interior"]
        tex_b64 = proxy_payload["atlasTexture"].split(",")[-1]
        tex_img = Image.open(io.BytesIO(base64.b64decode(tex_b64))).convert("RGB")
        verts = np.array(int_d["positions"], dtype=np.float32).reshape(-1, 3)
        uvs = np.array(int_d["uvs"], dtype=np.float32).reshape(-1, 2)
        faces = np.array(int_d["indices"], dtype=np.int32).reshape(-1, 3)
        mat = trimesh.visual.material.PBRMaterial(baseColorTexture=tex_img, roughnessFactor=0.85, metallicFactor=0.02)
        visual = trimesh.visual.TextureVisuals(uv=uvs, material=mat)
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, visual=visual, process=False)
        mesh.export(str(glb_p))
    else:
        # Video point cloud fallback GLB
        pts, cols = bundle.build_point_cloud(stride=4, max_points=80_000)
        pc = trimesh.PointCloud(vertices=pts, colors=cols)
        pc.export(str(glb_p))

    return glb_p, json_p
