"""
pipelines.stage3_assets.scene_assembler
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Assembles the full 3D interior design scene:
  - Merges `room_shell.glb` with all placed furniture `.glb` models into a single
    `assembled_room.glb` for 60 FPS walkthrough previews in React Three Fiber.
  - Normalizes furniture pivot points so the object bottom rests flush on y = item.y.
  - Applies metric scaling, yaw rotation around the +Y axis, and translation (x, y, z).
  - Exports a `scene_manifest.json` containing 4x4 transformation matrices, bounding
    boxes, and asset URIs so the React frontend can support click-to-select, drag,
    and click-to-swap controls.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

from shared.schemas import FurnitureItem, SceneGraph

logger = logging.getLogger(__name__)


def make_transform_matrix(x: float, y: float, z: float, yaw_deg: float) -> np.ndarray:
    """
    Construct a 4x4 homogeneous transformation matrix in +Y-up coordinate space:
    Rotate clockwise around +Y axis by yaw_deg, then translate to (x, y, z).
    """
    # In right-handed +Y-up coordinate system, clockwise rotation around Y:
    rad = math.radians(-yaw_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    # 4x4 matrix
    T = np.array([
        [cos_a, 0.0, sin_a, x],
        [0.0, 1.0, 0.0, y],
        [-sin_a, 0.0, cos_a, z],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float32)
    return T


@dataclass
class AssemblyOutput:
    """Results of assembling the 3D scene."""
    assembled_glb_path: Path
    manifest_path: Path
    num_furniture_items: int
    total_triangles: int


class SceneAssembler:
    """
    Merges room shell mesh and furniture meshes into a combined scene and manifest.
    """

    def __init__(self, output_dir: str | Path = "data/assembled_scenes"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def assemble(
        self,
        scene: SceneGraph,
        room_shell_glb_path: str | Path,
        resolved_furniture: dict[str, str | Path],
        scene_name: str = "assembled_scene",
    ) -> AssemblyOutput:
        """
        Assemble room shell and resolved furniture meshes into .glb and manifest.

        Parameters
        ----------
        scene : SceneGraph
            The verified scene graph containing room metadata and placed items.
        room_shell_glb_path : str | Path
            Path to the locked room_shell.glb from Stage 1.
        resolved_furniture : dict[str, str | Path]
            Mapping of {item.id: glb_path_or_uri} from Stage 3 asset retrieval.
        scene_name : str
            Base filename for exported assets.

        Returns
        -------
        AssemblyOutput
        """
        shell_path = Path(room_shell_glb_path)
        if not shell_path.exists():
            raise FileNotFoundError(f"Room shell GLB not found: {shell_path}")

        assembled_glb_path = self.output_dir / f"{scene_name}.glb"
        manifest_path = self.output_dir / f"{scene_name}_manifest.json"

        # Load room shell mesh
        combined_meshes: list[trimesh.Trimesh] = []
        shell_mesh = trimesh.load(str(shell_path), force="mesh")
        if isinstance(shell_mesh, trimesh.Scene):
            shell_mesh = shell_mesh.to_geometry()
        combined_meshes.append(shell_mesh)

        manifest_items: list[dict[str, Any]] = []

        for item in scene.furniture:
            glb_path = resolved_furniture.get(item.id) or item.glb_url
            if not glb_path or not Path(glb_path).exists():
                logger.warning(f"GLB for item {item.id} not found ({glb_path}), skipping.")
                continue

            furn_mesh = trimesh.load(str(glb_path), force="mesh")
            if isinstance(furn_mesh, trimesh.Scene):
                furn_mesh = furn_mesh.to_geometry()

            # Normalize pivot: shift bottom to local y = 0, center to (0, 0) in XZ
            bounds = furn_mesh.bounds
            pivot_shift = [
                -(bounds[0, 0] + bounds[1, 0]) / 2.0,
                -bounds[0, 1],  # Move lowest point to y = 0
                -(bounds[0, 2] + bounds[1, 2]) / 2.0,
            ]
            furn_mesh.apply_translation(pivot_shift)

            # Apply 4x4 transformation matrix: Rotate yaw around +Y, translate to (x, y, z)
            T = make_transform_matrix(item.x, item.y, item.z, item.yaw_deg)
            furn_mesh.apply_transform(T)
            combined_meshes.append(furn_mesh)

            # Build item manifest entry
            manifest_items.append({
                "item_id": item.id,
                "category": item.category.value,
                "style_tags": item.style_tags,
                "glb_uri": str(glb_path),
                "position": [round(item.x, 3), round(item.y, 3), round(item.z, 3)],
                "rotation_yaw_deg": round(item.yaw_deg, 1),
                "dimensions": [round(item.width, 3), round(item.height, 3), round(item.depth, 3)],
                "transform_matrix_4x4": T.tolist(),
                "catalog_match_score": item.catalog_match_score,
            })

        # Export combined GLB scene
        merged_scene = trimesh.util.concatenate(combined_meshes)
        merged_scene.export(str(assembled_glb_path), file_type="glb")
        total_tris = len(merged_scene.faces)

        # Export manifest JSON
        manifest_data = {
            "scene_id": scene.room.room_id,
            "room_shell_glb": str(shell_path),
            "assembled_glb": str(assembled_glb_path),
            "ceiling_height_m": scene.room.ceiling_height,
            "floor_polygon_xz": scene.room.floor_polygon_xz,
            "furniture_items": manifest_items,
        }
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2)

        logger.info(
            f"🎉 Assembled 3D scene ({len(manifest_items)} items, {total_tris:,} triangles) "
            f"-> {assembled_glb_path.name}"
        )

        return AssemblyOutput(
            assembled_glb_path=assembled_glb_path,
            manifest_path=manifest_path,
            num_furniture_items=len(manifest_items),
            total_triangles=total_tris,
        )
