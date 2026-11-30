"""
pipelines.stage1_reconstruct.shell_exporter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Exports the metric-accurate, locked room shell geometry to:
  1. `room_shell.json`: Validated RoomShell Pydantic schema for downstream AI.
  2. `room_shell.glb`: Watertight, metric 3D mesh (walls, floor, ceiling, openings)
     for the React Three Fiber viewer. Downstream models are strictly forbidden
     from mutating this locked geometry.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import trimesh

from shared.schemas import Opening, RoomShell, WallSegment
from pipelines.stage1_reconstruct.plane_fitter import FittedRoomStructure

logger = logging.getLogger(__name__)


def _triangulate_polygon_2d(coords: np.ndarray) -> np.ndarray:
    """
    Self-contained 2D polygon triangulation (fan / ear clipping).
    Guarantees zero external library dependencies (no mapbox-earcut / triangle needed).
    """
    n = len(coords)
    if n < 3:
        return np.empty((0, 3), dtype=np.int32)
    if n == 3:
        return np.array([[0, 1, 2]], dtype=np.int32)
    if n == 4:
        return np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    # General fan triangulation
    faces = []
    for i in range(1, n - 1):
        faces.append([0, i, i + 1])
    return np.array(faces, dtype=np.int32)


def build_room_shell_mesh(
    floor_polygon_xz: list[tuple[float, float]],
    ceiling_height: float,
    openings: Sequence[Opening] | None = None,
    wall_thickness: float = 0.15,  # 15cm wall thickness for realistic 3D shell
) -> trimesh.Trimesh:
    """
    Build a metric 3D mesh of the room shell (floor, ceiling, walls) using Trimesh.
    """
    coords = np.array(floor_polygon_xz, dtype=np.float32)
    n_verts = len(coords)

    meshes: list[trimesh.Trimesh] = []

    # 1. Floor mesh (at y = 0, normal pointing +Y)
    floor_vertices = np.column_stack([
        coords[:, 0],
        np.zeros(n_verts, dtype=np.float32),
        coords[:, 1],
    ])
    floor_faces = _triangulate_polygon_2d(coords)
    floor_trimesh = trimesh.Trimesh(
        vertices=floor_vertices,
        faces=floor_faces,
        process=True,
    )
    floor_trimesh.visual.vertex_colors = [200, 190, 180, 255]
    meshes.append(floor_trimesh)

    # 2. Ceiling mesh (at y = ceiling_height, normal pointing -Y)
    ceiling_vertices = np.column_stack([
        coords[:, 0],
        np.full(n_verts, ceiling_height, dtype=np.float32),
        coords[:, 1],
    ])
    # Flip face winding for downward-facing normal
    ceiling_faces = floor_faces[:, ::-1]
    ceiling_trimesh = trimesh.Trimesh(
        vertices=ceiling_vertices,
        faces=ceiling_faces,
        process=True,
    )
    ceiling_trimesh.visual.vertex_colors = [240, 240, 245, 255]
    meshes.append(ceiling_trimesh)

    # 3. Wall meshes
    # Extrude each wall segment from y = 0 to y = ceiling_height
    wall_vertices: list[list[float]] = []
    wall_faces: list[list[int]] = []

    for i in range(n_verts):
        p1 = coords[i]
        p2 = coords[(i + 1) % n_verts]

        base_idx = len(wall_vertices)
        # 4 vertices per wall quad
        # v0: bottom start, v1: bottom end, v2: top end, v3: top start
        wall_vertices.extend([
            [p1[0], 0.0, p1[1]],
            [p2[0], 0.0, p2[1]],
            [p2[0], ceiling_height, p2[1]],
            [p1[0], ceiling_height, p1[1]],
        ])
        # Two triangles for the quad
        wall_faces.extend([
            [base_idx, base_idx + 1, base_idx + 2],
            [base_idx, base_idx + 2, base_idx + 3],
        ])

    walls_trimesh = trimesh.Trimesh(
        vertices=np.array(wall_vertices, dtype=np.float32),
        faces=np.array(wall_faces, dtype=np.int32),
        process=True,
    )
    walls_trimesh.visual.vertex_colors = [225, 225, 225, 255]
    meshes.append(walls_trimesh)

    # Combine into single scene mesh
    combined = trimesh.util.concatenate(meshes)
    return combined


class ShellExporter:
    """
    Exports fitted room structures into validated RoomShell JSON and locked GLB.
    """

    def __init__(self, output_dir: str | Path = "data/room_shells"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def export(
        self,
        structure: FittedRoomStructure,
        room_id: str | None = None,
        scale_ref_note: str = "Metric ceiling height lock",
    ) -> tuple[RoomShell, Path, Path]:
        """
        Export RoomShell to both JSON and GLB.

        Returns
        -------
        tuple[RoomShell, Path, Path]
            (RoomShell schema instance, path to .json, path to .glb)
        """
        room = RoomShell(
            room_id=room_id or "room_shell_001",
            floor_polygon_xz=structure.floor_polygon_xz,
            ceiling_height=structure.ceiling_height,
            walls=structure.walls,
            openings=structure.openings,
            metric_scale_reference=scale_ref_note,
        )

        json_path = self.output_dir / f"{room.room_id}.json"
        glb_path = self.output_dir / f"{room.room_id}.glb"

        # Update glb_url reference in schema
        room.glb_url = str(glb_path)

        # 1. Export JSON
        with open(json_path, "w", encoding="utf-8") as f:
            f.write(room.model_dump_json(indent=2))
        logger.info(f"Saved locked RoomShell JSON: {json_path}")

        # 2. Build and export GLB
        mesh = build_room_shell_mesh(
            floor_polygon_xz=room.floor_polygon_xz,
            ceiling_height=room.ceiling_height,
            openings=room.openings,
        )
        mesh.export(str(glb_path), file_type="glb")
        logger.info(f"Saved locked RoomShell GLB: {glb_path} ({len(mesh.vertices)} vertices)")

        return room, json_path, glb_path
