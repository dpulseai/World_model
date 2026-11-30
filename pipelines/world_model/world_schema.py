"""
pipelines.world_model.world_schema
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Data contracts and Viewfinder-compatible RGB-D / 3D Point Cloud / Splat
import-export utilities (scene.json, cameras.json, export.json, .exr, .ply).
"""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pipelines.world_model.exr_io import read_exr_depth, write_exr_depth
from shared.schemas import FurnitureItem, RoomShell


@dataclass
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 1280
    height: int = 720

    def to_dict(self) -> dict[str, Any]:
        return {
            "fx": float(self.fx),
            "fy": float(self.fy),
            "cx": float(self.cx),
            "cy": float(self.cy),
            "width": int(self.width),
            "height": int(self.height),
        }


@dataclass
class CameraExtrinsics:
    """Camera-to-world pose in Viewfinder 'rub' (Right, Up, Back) coordinates."""
    position: list[float]  # [x, y, z]
    quaternion: list[float]  # [qx, qy, qz, qw]
    coordinate_system: str = "rub"

    def to_dict(self) -> dict[str, Any]:
        return {
            "position": [float(v) for v in self.position],
            "quaternion": [float(v) for v in self.quaternion],
            "coordinateSystem": self.coordinate_system,
        }

    def rotation_matrix(self) -> np.ndarray:
        """Convert [qx, qy, qz, qw] to 3x3 rotation matrix (camera-to-world)."""
        qx, qy, qz, qw = self.quaternion
        n = np.sqrt(qx*qx + qy*qy + qz*qz + qw*qw) + 1e-12
        qx, qy, qz, qw = qx/n, qy/n, qz/n, qw/n
        return np.array([
            [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
            [2*(qx*qy + qz*qw),     1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
            [2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw),     1 - 2*(qx*qx + qy*qy)],
        ], dtype=np.float32)


def look_at_quaternion_rub(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 1.0, 0.0])) -> list[float]:
    """
    Compute camera-to-world quaternion [qx, qy, qz, qw] in 'rub' convention
    where camera local +X = Right, +Y = Up, +Z = Back (camera looks along -Z).
    """
    forward = target - eye
    forward = forward / (np.linalg.norm(forward) + 1e-12)
    back = -forward
    right = np.cross(up, back)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right = right / np.linalg.norm(right)
    true_up = np.cross(back, right)

    R = np.stack([right, true_up, back], axis=1)  # columns are local X, Y, Z in world
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * S
        qx = (R[2, 1] - R[1, 2]) / S
        qy = (R[0, 2] - R[2, 0]) / S
        qz = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / S
        qx = 0.25 * S
        qy = (R[0, 1] + R[1, 0]) / S
        qz = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / S
        qx = (R[0, 1] + R[1, 0]) / S
        qy = 0.25 * S
        qz = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / S
        qx = (R[0, 2] + R[2, 0]) / S
        qy = (R[1, 2] + R[2, 1]) / S
        qz = 0.25 * S
    return [float(qx), float(qy), float(qz), float(qw)]


@dataclass
class WorldFrame:
    frame_id: str
    room_name: str
    rgb: np.ndarray          # (H, W, 3) uint8
    depth: np.ndarray        # (H, W) float32 metric depth (meters along -Z)
    confidence: np.ndarray   # (H, W) uint8 [0..255]
    intrinsics: CameraIntrinsics
    extrinsics: CameraExtrinsics

    def unproject_points(self, stride: int = 4, min_conf: int = 64, max_depth: float = 15.0) -> tuple[np.ndarray, np.ndarray]:
        """Unproject RGB-D pixels into world-space 3D points (N, 3) and colors (N, 3)."""
        h, w = self.depth.shape
        ys = np.arange(0, h, stride)
        xs = np.arange(0, w, stride)
        grid_x, grid_y = np.meshgrid(xs, ys)

        d = self.depth[grid_y, grid_x]
        c = self.confidence[grid_y, grid_x]
        rgb = self.rgb[grid_y, grid_x]

        valid = np.isfinite(d) & (d > 0.15) & (d < max_depth) & (c >= min_conf)
        u = grid_x[valid].astype(np.float32)
        v = grid_y[valid].astype(np.float32)
        z_depth = d[valid].astype(np.float32)
        cols = rgb[valid]

        # In 'rub' camera coords: +X right, +Y up, -Z forward
        x_cam = (u - self.intrinsics.cx) * z_depth / self.intrinsics.fx
        y_cam = -(v - self.intrinsics.cy) * z_depth / self.intrinsics.fy
        z_cam = -z_depth

        pts_cam = np.stack([x_cam, y_cam, z_cam], axis=1)  # (N, 3)
        R = self.extrinsics.rotation_matrix()
        t = np.array(self.extrinsics.position, dtype=np.float32)
        pts_world = (pts_cam @ R.T) + t
        return pts_world, cols


@dataclass
class ApartmentRoomZone:
    name: str
    room_shell: RoomShell
    furniture: list[FurnitureItem] = field(default_factory=list)
    verified: bool = False


@dataclass
class WorldBundle:
    scene_id: str
    title: str
    frames: list[WorldFrame] = field(default_factory=list)
    rooms: list[ApartmentRoomZone] = field(default_factory=list)

    def build_point_cloud(self, stride: int = 4, max_points: int = 220_000) -> tuple[np.ndarray, np.ndarray]:
        all_pts, all_cols = [], []
        for fr in self.frames:
            pts, cols = fr.unproject_points(stride=stride)
            all_pts.append(pts)
            all_cols.append(cols)
        if not all_pts:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
        pts = np.concatenate(all_pts, axis=0)
        cols = np.concatenate(all_cols, axis=0)
        if len(pts) > max_points:
            idx = np.linspace(0, len(pts) - 1, max_points, dtype=np.int64)
            pts = pts[idx]
            cols = cols[idx]
        return pts, cols

    def export_viewfinder_zip(self, zip_path: str | Path) -> Path:
        """Export full world as a World Labs Viewfinder-compatible .zip bundle."""
        zip_path = Path(zip_path)
        zip_path.parent.mkdir(parents=True, exist_ok=True)

        import re as _re
        cameras_list = []
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for idx, fr in enumerate(self.frames, start=1):
                clean_id = _re.sub(r"^(?:\d{2}-)+", "", fr.frame_id)
                prefix = f"{idx:02d}-{clean_id}"
                rgb_name = f"{prefix}.png"
                depth_name = f"{prefix}-depth.exr"
                conf_name = f"{prefix}-confidence.png"

                rgb_buf = io.BytesIO()
                Image.fromarray(fr.rgb).save(rgb_buf, format="PNG")
                zf.writestr(rgb_name, rgb_buf.getvalue())

                zf.writestr(depth_name, write_exr_depth(fr.depth))

                conf_buf = io.BytesIO()
                Image.fromarray(fr.confidence).save(conf_buf, format="PNG")
                zf.writestr(conf_buf.getvalue() if False else conf_name, conf_buf.getvalue())

                cameras_list.append({
                    "roomName": fr.room_name,
                    "imageAsset": {"assetId": f"asset_{idx:02d}_rgb", "url": rgb_name},
                    "camera": {
                        "intrinsics": fr.intrinsics.to_dict(),
                        "extrinsics": fr.extrinsics.to_dict(),
                    },
                    "depth": {
                        "confidenceAsset": {"assetId": f"asset_{idx:02d}_conf", "url": conf_name},
                        "depthAsset": {"assetId": f"asset_{idx:02d}_depth", "url": depth_name},
                    },
                })

            zf.writestr("cameras.json", json.dumps(cameras_list, indent=2))
            zf.writestr("scene.json", json.dumps({
                "version": 1,
                "sceneId": self.scene_id,
                "title": self.title,
                "frames": cameras_list,
                "rooms": [
                    {
                        "name": r.name,
                        "verified": r.verified,
                        "room_shell": r.room_shell.model_dump(),
                        "furniture": [f.model_dump() for f in r.furniture],
                    }
                    for r in self.rooms
                ],
            }, indent=2))
            zf.writestr("export.json", json.dumps({"version": 1, "spatial": 2, "splats": ["world.ply"]}, indent=2))

            # Also include merged PLY point cloud
            pts, cols = self.build_point_cloud(stride=3, max_points=180_000)
            ply_lines = [
                "ply",
                "format ascii 1.0",
                f"element vertex {len(pts)}",
                "property float x",
                "property float y",
                "property float z",
                "property uchar red",
                "property uchar green",
                "property uchar blue",
                "end_header",
            ]
            for p, c in zip(pts, cols):
                ply_lines.append(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {int(c[0])} {int(c[1])} {int(c[2])}")
            zf.writestr("world.ply", "\n".join(ply_lines))

        return zip_path

    @classmethod
    def from_viewfinder_zip(cls, zip_path: str | Path) -> "WorldBundle":
        """Load any World Labs Viewfinder .zip export into a WorldBundle."""
        zip_path = Path(zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            scene = json.loads(zf.read("scene.json").decode("utf-8"))
            frames_meta = scene.get("frames") or json.loads(zf.read("cameras.json").decode("utf-8"))
            frames: list[WorldFrame] = []
            for idx, fm in enumerate(frames_meta, start=1):
                rgb_url = fm["imageAsset"]["url"]
                depth_url = fm["depth"]["depthAsset"]["url"]
                conf_url = fm["depth"]["confidenceAsset"]["url"]

                rgb = np.array(Image.open(io.BytesIO(zf.read(rgb_url))).convert("RGB"))
                depth = read_exr_depth(zf.read(depth_url))
                conf_img = Image.open(io.BytesIO(zf.read(conf_url))).convert("L")
                if conf_img.size != (depth.shape[1], depth.shape[0]):
                    conf_img = conf_img.resize((depth.shape[1], depth.shape[0]), Image.BILINEAR)
                conf = np.array(conf_img)

                if rgb.shape[:2] != depth.shape:
                    rgb = np.array(Image.fromarray(rgb).resize((depth.shape[1], depth.shape[0]), Image.BILINEAR))

                intr_d = fm["camera"]["intrinsics"]
                extr_d = fm["camera"]["extrinsics"]
                frames.append(WorldFrame(
                    frame_id=Path(rgb_url).stem,
                    room_name=fm.get("roomName", f"View {idx}"),
                    rgb=rgb,
                    depth=depth,
                    confidence=conf,
                    intrinsics=CameraIntrinsics(
                        fx=intr_d["fx"], fy=intr_d["fy"],
                        cx=intr_d["cx"], cy=intr_d["cy"],
                        width=intr_d["width"], height=intr_d["height"],
                    ),
                    extrinsics=CameraExtrinsics(
                        position=extr_d["position"],
                        quaternion=extr_d["quaternion"],
                        coordinate_system=extr_d.get("coordinateSystem", "rub"),
                    ),
                ))

            rooms: list[ApartmentRoomZone] = []
            for rm in scene.get("rooms", []):
                rooms.append(ApartmentRoomZone(
                    name=rm["name"],
                    room_shell=RoomShell(**rm["room_shell"]),
                    furniture=[FurnitureItem(**f) for f in rm.get("furniture", [])],
                    verified=rm.get("verified", False),
                ))

            return cls(
                scene_id=scene.get("sceneId", zip_path.stem),
                title=scene.get("title", zip_path.stem),
                frames=frames,
                rooms=rooms,
            )
