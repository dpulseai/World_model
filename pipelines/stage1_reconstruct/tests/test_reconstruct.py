"""
Test suite for Stage 1: Video-to-Metric-Shell Reconstruction.
Covers:
  - Keyframe sharpness scoring & temporal spacing
  - MockPointCloudBackend synthetic point clouds & PLY export
  - MetricScaler scale-locking & Manhattan alignment
  - PlaneFitter wall fitting & door/window void detection
  - ShellExporter RoomShell JSON and locked GLB export
  - End-to-end Stage 1 -> Stage 2 integration validation
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import trimesh

from shared.schemas import OpeningKind, RoomShell, SceneGraph, WallSegment
from pipelines.stage1_reconstruct.keyframe_extractor import (
    KeyframeExtractor,
    compute_sharpness,
)
from pipelines.stage1_reconstruct.vggt_reconstructor import (
    MockPointCloudBackend,
    ReconstructionResult,
)
from pipelines.stage1_reconstruct.metric_scaler import MetricScaler
from pipelines.stage1_reconstruct.plane_fitter import PlaneFitter
from pipelines.stage1_reconstruct.shell_exporter import (
    ShellExporter,
    build_room_shell_mesh,
)
from pipelines.stage2_layout.geometry_verifier import verify_scene


# ════════════════════════════════════════════════════════════════════
#  1. Keyframe Extractor Tests
# ════════════════════════════════════════════════════════════════════

class TestKeyframeExtractor:
    def test_sharpness_differentiates_blur(self):
        """Sharp checkerboard pattern must have much higher variance than blurred."""
        # Sharp high-contrast pattern
        sharp = np.zeros((200, 200), dtype=np.uint8)
        sharp[::20, :] = 255
        sharp[:, ::20] = 255

        # Severely blurred version (simulating motion blur)
        blurred = cv2.GaussianBlur(sharp, (31, 31), 10.0)

        var_sharp = compute_sharpness(sharp)
        var_blur = compute_sharpness(blurred)

        assert var_sharp > var_blur * 10.0
        assert var_blur < 50.0  # Motion blur threshold

    def test_extract_from_images_spacing_and_blur_filtering(self, tmp_path):
        """Extractor must drop blurry frames and space out keyframes."""
        extractor = KeyframeExtractor(min_frames=5, max_frames=10, min_sharpness=60.0)

        # Generate 25 synthetic images: alternating sharp and blurry
        frames = []
        for i in range(25):
            img = np.zeros((100, 100, 3), dtype=np.uint8)
            if i % 2 == 0:
                # Sharp edges
                img[::10, :] = 255
            else:
                # Flat blurry frame
                img = cv2.GaussianBlur(img, (25, 25), 5.0)
            frames.append(img)

        results = extractor.extract_from_images(frames, output_dir=tmp_path)

        assert len(results) >= 5
        assert len(results) <= 10
        # Check files were saved
        saved_files = list(tmp_path.glob("*.jpg"))
        assert len(saved_files) == len(results)
        # Check all results have positive sharpness
        assert all(r.sharpness > 0 for r in results)


# ════════════════════════════════════════════════════════════════════
#  2. Point Cloud Backend & PLY Export Tests
# ════════════════════════════════════════════════════════════════════

class TestPointCloudBackend:
    def test_mock_backend_point_cloud_structure(self):
        backend = MockPointCloudBackend(
            room_width=5.0,
            room_depth=4.0,
            ceiling_height=3.0,
            density_pts_per_m2=50,
            door_on_south=True,
            window_on_east=True,
        )
        res = backend.reconstruct()

        assert isinstance(res, ReconstructionResult)
        assert res.points.ndim == 2 and res.points.shape[1] == 3
        assert res.colors.shape == res.points.shape
        assert len(res.points) > 1000

        # Verify coordinates lie roughly within bounding box [0, 5] x [0, 3] x [0, 4]
        assert np.min(res.points[:, 0]) >= -0.1
        assert np.max(res.points[:, 0]) <= 5.1
        assert np.min(res.points[:, 1]) >= -0.1
        assert np.max(res.points[:, 1]) <= 3.1
        assert np.min(res.points[:, 2]) >= -0.1
        assert np.max(res.points[:, 2]) <= 4.1

    def test_save_ply_file(self, tmp_path):
        backend = MockPointCloudBackend(room_width=3.0, room_depth=3.0, density_pts_per_m2=20)
        res = backend.reconstruct()

        ply_file = tmp_path / "test_room.ply"
        saved = res.save_ply(ply_file)

        assert saved.exists()
        assert saved.stat().st_size > 500
        # Check header
        with open(saved, "r") as f:
            header = [f.readline().strip() for _ in range(5)]
        assert header[0] == "ply"
        assert "element vertex" in header[2]


# ════════════════════════════════════════════════════════════════════
#  3. Metric Scaler & Alignment Tests
# ════════════════════════════════════════════════════════════════════

class TestMetricScaler:
    def test_scale_lock_from_ceiling_height(self):
        """Simulate unscaled SfM output (scale = 0.40) and recover exact metric scale."""
        true_scale = 0.40
        target_ceiling = 3.0

        backend = MockPointCloudBackend(
            room_width=5.0,
            room_depth=4.0,
            ceiling_height=target_ceiling,
            density_pts_per_m2=60,
            scale_factor=true_scale,  # Output is at 0.40x real size
        )
        raw_res = backend.reconstruct()

        scaler = MetricScaler(target_ceiling_height_m=target_ceiling, vertical_axis="y")
        scaled = scaler.scale_and_align(raw_res.points, raw_res.colors)

        # Recovered scale should be approximately 1.0 / 0.40 = 2.5
        assert abs(scaled.scale_factor - (1.0 / true_scale)) < 0.15

        # Ceiling height should be calibrated to 3.0m (+- 5cm)
        assert abs(scaled.ceiling_height_m - target_ceiling) < 0.08

        # Floor must be at y = 0
        min_y = np.percentile(scaled.points[:, 1], 1.0)
        assert abs(min_y) < 0.05

    def test_manhattan_alignment(self):
        """Check alignment coordinates lie in non-negative quadrant."""
        backend = MockPointCloudBackend(
            room_width=4.0,
            room_depth=4.0,
            ceiling_height=2.8,
            density_pts_per_m2=50,
            apply_random_transform=False,
        )
        res = backend.reconstruct()
        scaler = MetricScaler(target_ceiling_height_m=2.8)
        scaled = scaler.scale_and_align(res.points, res.colors)

        # Min X and Min Z should be close to 0 (Manhattan frame origin)
        assert np.percentile(scaled.points[:, 0], 1.0) >= -0.05
        assert np.percentile(scaled.points[:, 2], 1.0) >= -0.05


# ════════════════════════════════════════════════════════════════════
#  4. Plane Fitter & Opening Detection Tests
# ════════════════════════════════════════════════════════════════════

class TestPlaneFitter:
    def test_plane_fitting_and_openings(self):
        # Generate synthetic room with a door on South wall and window on East wall
        backend = MockPointCloudBackend(
            room_width=5.0,
            room_depth=4.0,
            ceiling_height=3.0,
            density_pts_per_m2=100,
            door_on_south=True,
            window_on_east=True,
        )
        res = backend.reconstruct()

        scaler = MetricScaler(target_ceiling_height_m=3.0)
        scaled = scaler.scale_and_align(res.points, res.colors)

        fitter = PlaneFitter()
        structure = fitter.fit_room(scaled.points, ceiling_height_hint=scaled.ceiling_height_m)

        # Verify floor polygon is 4 vertices
        assert len(structure.floor_polygon_xz) == 4
        # Verify ceiling height
        assert abs(structure.ceiling_height - 3.0) < 0.1
        # Verify 4 walls
        assert len(structure.walls) == 4

        # Verify inward-facing normals
        # North wall inward normal should point +Z (0, 1)
        assert structure.walls[0].normal_xz[1] > 0.7
        # East wall inward normal should point -X (-1, 0)
        assert structure.walls[1].normal_xz[0] < -0.7
        # South wall inward normal should point -Z (0, -1)
        assert structure.walls[2].normal_xz[1] < -0.7
        # West wall inward normal should point +X (1, 0)
        assert structure.walls[3].normal_xz[0] > 0.7

        # Verify openings detected
        assert len(structure.openings) >= 1
        door_openings = [o for o in structure.openings if o.kind == OpeningKind.DOOR]
        if door_openings:
            assert door_openings[0].swing_arc_xz is not None
            assert len(door_openings[0].swing_arc_xz) >= 3


# ════════════════════════════════════════════════════════════════════
#  5. Shell Exporter & GLB Mesh Generation Tests
# ════════════════════════════════════════════════════════════════════

class TestShellExporter:
    def test_build_mesh(self):
        floor_poly = [(0.0, 0.0), (5.0, 0.0), (5.0, 4.0), (0.0, 4.0)]
        mesh = build_room_shell_mesh(floor_poly, ceiling_height=3.0)

        assert isinstance(mesh, trimesh.Trimesh)
        assert len(mesh.vertices) > 0
        assert len(mesh.faces) > 0
        # Bounds check in 3D: [0..5] x [0..3] x [0..4]
        bounds = mesh.bounds
        assert abs(bounds[1, 0] - 5.0) < 0.01  # X max = 5.0
        assert abs(bounds[1, 1] - 3.0) < 0.01  # Y max = 3.0
        assert abs(bounds[1, 2] - 4.0) < 0.01  # Z max = 4.0

    def test_export_json_and_glb(self, tmp_path):
        floor_poly = [(0.0, 0.0), (5.0, 0.0), (5.0, 4.0), (0.0, 4.0)]
        walls = [
            WallSegment(vertices_xz=[(0, 0), (5, 0)], height=3.0, normal_xz=(0, 1)),
            WallSegment(vertices_xz=[(5, 0), (5, 4)], height=3.0, normal_xz=(-1, 0)),
            WallSegment(vertices_xz=[(5, 4), (0, 4)], height=3.0, normal_xz=(0, -1)),
            WallSegment(vertices_xz=[(0, 4), (0, 0)], height=3.0, normal_xz=(1, 0)),
        ]
        from pipelines.stage1_reconstruct.plane_fitter import FittedRoomStructure
        struct = FittedRoomStructure(
            floor_polygon_xz=floor_poly,
            ceiling_height=3.0,
            walls=walls,
            openings=[],
        )

        exporter = ShellExporter(output_dir=tmp_path)
        room, json_p, glb_p = exporter.export(struct, room_id="test_room_shell")

        # Verify RoomShell Pydantic schema
        assert isinstance(room, RoomShell)
        assert json_p.exists()
        assert glb_p.exists()

        # Re-read JSON to ensure schema compliance
        with open(json_p, "r", encoding="utf-8") as f:
            data = json.load(f)
        reloaded = RoomShell(**data)
        assert reloaded.ceiling_height == 3.0
        assert len(reloaded.walls) == 4

        # Re-load GLB with Trimesh
        loaded_mesh = trimesh.load(str(glb_p))
        assert loaded_mesh is not None


# ════════════════════════════════════════════════════════════════════
#  6. End-to-End Stage 1 -> Stage 2 Verification Integration Test
# ════════════════════════════════════════════════════════════════════

class TestStage1ToStage2Integration:
    def test_reconstructed_shell_passes_geometry_verifier(self, tmp_path):
        """
        An empty room shell exported from Stage 1 must pass the Stage 2
        geometry verifier without violations.
        """
        # 1. Generate point cloud
        backend = MockPointCloudBackend(room_width=5.0, room_depth=4.0, ceiling_height=3.0)
        raw_cloud = backend.reconstruct()

        # 2. Scale & Align
        scaler = MetricScaler(target_ceiling_height_m=3.0)
        scaled_cloud = scaler.scale_and_align(raw_cloud.points, raw_cloud.colors)

        # 3. Fit planes & openings
        fitter = PlaneFitter()
        structure = fitter.fit_room(scaled_cloud.points, ceiling_height_hint=scaled_cloud.ceiling_height_m)

        # 4. Export JSON & GLB
        exporter = ShellExporter(output_dir=tmp_path)
        room, json_path, glb_path = exporter.export(structure, room_id="integrated_shell")

        # 5. Run Stage 2 geometry verifier on the generated RoomShell
        scene = SceneGraph(room=room, furniture=[])
        res = verify_scene(scene)

        assert res.passed, f"Stage 1 RoomShell failed Stage 2 verification: {res.summary()}"
        assert res.violations == []
