"""
pipelines.stage1_reconstruct.plane_fitter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Extracts structural planes (floor, ceiling, vertical walls) and openings
(doors, windows) from metric-scaled, Manhattan-aligned point clouds.

Features:
  - RANSAC plane segmentation (uses Open3D when available, with a vectorized
    NumPy RANSAC fallback).
  - Wall line fitting in the XZ floor plane.
  - Adjacent wall line intersection to generate closed, metric floor polygons.
  - Computation of inward-facing wall normals.
  - 2D occupancy void detection on wall surfaces to identify doors and windows.
  - Automatic door swing arc polygon generation.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from shapely.geometry import Polygon

from shared.schemas import Opening, OpeningKind, Vec3, WallSegment

logger = logging.getLogger(__name__)


@dataclass
class DetectedWall:
    """Intermediate representation of an extracted wall plane."""
    plane_eq: tuple[float, float, float, float]  # ax + by + cz + d = 0
    line_xz: tuple[float, float, float]  # a*x + b*z + d = 0 in XZ plane
    inliers_mask: np.ndarray
    min_xz: tuple[float, float]
    max_xz: tuple[float, float]
    normal_xz: tuple[float, float]  # normalized inward normal


@dataclass
class FittedRoomStructure:
    """Output of structural plane fitting."""
    floor_polygon_xz: list[tuple[float, float]]
    ceiling_height: float
    walls: list[WallSegment]
    openings: list[Opening]


def _ransac_plane_numpy(
    points: np.ndarray,
    distance_threshold: float = 0.05,
    max_iterations: int = 1000,
) -> tuple[tuple[float, float, float, float], np.ndarray]:
    """
    Vectorized NumPy RANSAC plane fitting fallback.
    Returns (plane_equation (a,b,c,d), inlier_indices).
    """
    n_pts = len(points)
    if n_pts < 3:
        return (0.0, 1.0, 0.0, 0.0), np.arange(n_pts)

    best_inliers = np.array([], dtype=int)
    best_plane = (0.0, 1.0, 0.0, 0.0)

    # Randomly sample triplets
    sample_indices = np.random.randint(0, n_pts, size=(max_iterations, 3))
    # Filter where points are not distinct
    valid_samples = (sample_indices[:, 0] != sample_indices[:, 1]) & (
        sample_indices[:, 1] != sample_indices[:, 2]
    )
    sample_indices = sample_indices[valid_samples]

    for p_idx in sample_indices[:min(len(sample_indices), 500)]:
        p1, p2, p3 = points[p_idx]
        v1 = p2 - p1
        v2 = p3 - p1
        normal = np.cross(v1, v2)
        norm = np.linalg.norm(normal)
        if norm < 1e-6:
            continue
        normal /= norm
        d = -float(np.dot(normal, p1))

        # Vectorized point-to-plane distance
        dists = np.abs(np.dot(points, normal) + d)
        inliers = np.where(dists < distance_threshold)[0]

        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_plane = (float(normal[0]), float(normal[1]), float(normal[2]), d)

    return best_plane, best_inliers


class PlaneFitter:
    """
    Extracts closed floor polygon, walls, and door/window openings from point cloud.
    """

    def __init__(
        self,
        distance_threshold: float = 0.04,  # 4cm plane tolerance
        min_wall_points: int = 100,
        door_max_sill_m: float = 0.35,  # Opening starting <= 0.35m from floor is a door
        door_swing_radius_m: float = 0.9,
    ):
        self.dist_thresh = distance_threshold
        self.min_wall_points = min_wall_points
        self.door_max_sill = door_max_sill_m
        self.door_swing_r = door_swing_radius_m

    def _segment_plane(
        self,
        points: np.ndarray,
    ) -> tuple[tuple[float, float, float, float], np.ndarray]:
        """Try Open3D plane segmentation, fall back to NumPy."""
        try:
            import open3d as o3d  # type: ignore[import-untyped]
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)
            plane_model, inliers = pcd.segment_plane(
                distance_threshold=self.dist_thresh,
                ransac_n=3,
                num_iterations=800,
            )
            return tuple(plane_model), np.array(inliers, dtype=int)
        except Exception:
            return _ransac_plane_numpy(points, self.dist_thresh)

    def _intersect_2d_lines(
        self,
        l1: tuple[float, float, float],  # a1*x + b1*z + d1 = 0
        l2: tuple[float, float, float],  # a2*x + b2*z + d2 = 0
    ) -> tuple[float, float] | None:
        """Find (x, z) intersection of two 2D lines."""
        a1, b1, d1 = l1
        a2, b2, d2 = l2
        det = a1 * b2 - a2 * b1
        if abs(det) < 1e-5:
            return None  # Parallel
        x = (b1 * d2 - b2 * d1) / det
        z = (a2 * d1 - a1 * d2) / det
        return float(x), float(z)

    def _detect_wall_openings(
        self,
        wall_pts: np.ndarray,
        wall_start_xz: tuple[float, float],
        wall_end_xz: tuple[float, float],
        wall_idx: int,
        inward_normal_xz: tuple[float, float],
        ceiling_h: float,
    ) -> list[Opening]:
        """Detect rectangular door/window voids on a wall surface."""
        openings: list[Opening] = []
        if len(wall_pts) < 50:
            return openings

        wx1, wz1 = wall_start_xz
        wx2, wz2 = wall_end_xz
        wall_vec = np.array([wx2 - wx1, wz2 - wz1])
        wall_len = float(np.linalg.norm(wall_vec))
        if wall_len < 1.0:
            return openings
        wall_u = wall_vec / wall_len  # Unit tangent along wall

        # Project points onto (u = distance along wall, v = y height)
        rel_xz = wall_pts[:, [0, 2]] - np.array([wx1, wz1])
        u_coords = np.dot(rel_xz, wall_u)
        v_coords = wall_pts[:, 1]  # Y is height

        # Filter points within wall boundary
        valid = (u_coords >= 0.1) & (u_coords <= wall_len - 0.1) & (v_coords >= 0.0) & (v_coords <= ceiling_h)
        u_valid, v_valid = u_coords[valid], v_coords[valid]
        if len(u_valid) < 50:
            return openings

        # 2D histogram grid (bin size ~ 10cm)
        u_bins = max(5, int(wall_len / 0.10))
        v_bins = max(5, int(ceiling_h / 0.10))
        hist, u_edges, v_edges = np.histogram2d(
            u_valid, v_valid, bins=[u_bins, v_bins], range=[[0, wall_len], [0, ceiling_h]]
        )

        # A void has point count < 10% of median non-zero bin count
        non_zero = hist[hist > 0]
        thresh = np.median(non_zero) * 0.15 if len(non_zero) > 0 else 1.0
        void_grid = hist < thresh

        # Find connected components of void columns
        # Scan along U (along wall length) for consecutive columns with voids
        col_void_frac = np.mean(void_grid, axis=1)
        void_cols = np.where(col_void_frac > 0.4)[0]

        if len(void_cols) >= 6:  # At least ~60cm wide
            # Group consecutive columns
            breaks = np.where(np.diff(void_cols) > 1)[0]
            groups = np.split(void_cols, breaks + 1)

            for grp in groups:
                if len(grp) < 6:
                    continue  # Too narrow
                u_min = float(u_edges[grp[0]])
                u_max = float(u_edges[grp[-1] + 1])
                width = u_max - u_min
                if width < 0.6 or width > 3.0:
                    continue

                # Determine height span of void
                grp_void = void_grid[grp, :]
                row_void = np.mean(grp_void, axis=0) > 0.5
                void_rows = np.where(row_void)[0]
                if len(void_rows) < 5:
                    continue

                v_min = float(v_edges[void_rows[0]])
                v_max = float(v_edges[void_rows[-1] + 1])
                height = v_max - v_min
                if height < 0.8:
                    continue

                # Compute 3D center in room coordinates
                u_mid = (u_min + u_max) / 2.0
                v_mid = (v_min + v_max) / 2.0
                mid_xz = np.array([wx1, wz1]) + u_mid * wall_u
                center = Vec3(x=float(mid_xz[0]), y=round(v_mid, 2), z=float(mid_xz[1]))

                is_door = v_min <= self.door_max_sill
                kind = OpeningKind.DOOR if is_door else OpeningKind.WINDOW

                swing_arc: list[tuple[float, float]] | None = None
                if is_door:
                    # Generate 90-degree swing arc polygon swinging inside the room
                    cx, cz = float(mid_xz[0]), float(mid_xz[1])
                    nx, nz = inward_normal_xz
                    r = min(width, self.door_swing_r)
                    arc_pts = [(cx, cz)]
                    # Base orientation angle pointing into room
                    base_ang = math.atan2(nz, nx)
                    for deg in range(-45, 50, 10):
                        rad = base_ang + math.radians(deg)
                        arc_pts.append((cx + r * math.cos(rad), cz + r * math.sin(rad)))
                    arc_pts.append((cx, cz))
                    swing_arc = arc_pts

                openings.append(
                    Opening(
                        kind=kind,
                        wall_index=wall_idx,
                        center=center,
                        width=round(width, 2),
                        height=round(height, 2),
                        swing_arc_xz=swing_arc,
                    )
                )

        return openings

    def fit_room(
        self,
        points: np.ndarray,
        ceiling_height_hint: float = 2.8,
    ) -> FittedRoomStructure:
        """
        Fit 3D room structure from point cloud.
        """
        pts = points.copy()
        ceiling_h = ceiling_height_hint

        # 1. Identify vertical wall points (exclude floor y < 0.2 and ceiling y > ceiling_h - 0.2)
        wall_pts_mask = (pts[:, 1] >= 0.2) & (pts[:, 1] <= ceiling_h - 0.2)
        wall_pts = pts[wall_pts_mask]

        if len(wall_pts) < 100:
            raise ValueError("Insufficient wall points to reconstruct room structure")

        # 2. Extract bounding box in XZ plane
        min_x = float(np.percentile(wall_pts[:, 0], 0.5))
        max_x = float(np.percentile(wall_pts[:, 0], 99.5))
        min_z = float(np.percentile(wall_pts[:, 2], 0.5))
        max_z = float(np.percentile(wall_pts[:, 2], 99.5))

        # 3. Fit 4 canonical Manhattan walls for rectangular room
        # North (z = min_z), East (x = max_x), South (z = max_z), West (x = min_x)
        # Using inliers near boundaries to refine line equations
        band = 0.25  # 25cm band near boundary

        # North wall: z ≈ min_z
        n_mask = (wall_pts[:, 2] <= min_z + band)
        n_z = float(np.median(wall_pts[n_mask, 2])) if np.sum(n_mask) > 10 else min_z
        line_north = (0.0, 1.0, -n_z)  # 0*x + 1*z - n_z = 0

        # South wall: z ≈ max_z
        s_mask = (wall_pts[:, 2] >= max_z - band)
        s_z = float(np.median(wall_pts[s_mask, 2])) if np.sum(s_mask) > 10 else max_z
        line_south = (0.0, 1.0, -s_z)

        # West wall: x ≈ min_x
        w_mask = (wall_pts[:, 0] <= min_x + band)
        w_x = float(np.median(wall_pts[w_mask, 0])) if np.sum(w_mask) > 10 else min_x
        line_west = (1.0, 0.0, -w_x)

        # East wall: x ≈ max_x
        e_mask = (wall_pts[:, 0] >= max_x - band)
        e_x = float(np.median(wall_pts[e_mask, 0])) if np.sum(e_mask) > 10 else max_x
        line_east = (1.0, 0.0, -e_x)

        # Intersect adjacent lines in CCW order: NW -> NE -> SE -> SW
        p_nw = self._intersect_2d_lines(line_north, line_west) or (w_x, n_z)
        p_ne = self._intersect_2d_lines(line_north, line_east) or (e_x, n_z)
        p_se = self._intersect_2d_lines(line_south, line_east) or (e_x, s_z)
        p_sw = self._intersect_2d_lines(line_south, line_west) or (w_x, s_z)

        floor_polygon = [
            (round(p_nw[0], 3), round(p_nw[1], 3)),
            (round(p_ne[0], 3), round(p_ne[1], 3)),
            (round(p_se[0], 3), round(p_se[1], 3)),
            (round(p_sw[0], 3), round(p_sw[1], 3)),
        ]

        # 4. Build WallSegments with inward-facing normals
        walls: list[WallSegment] = [
            # Wall 0: North (from NW to NE) -> inward normal is +Z (0, 1)
            WallSegment(vertices_xz=[floor_polygon[0], floor_polygon[1]], height=ceiling_h, normal_xz=(0.0, 1.0)),
            # Wall 1: East (from NE to SE) -> inward normal is -X (-1, 0)
            WallSegment(vertices_xz=[floor_polygon[1], floor_polygon[2]], height=ceiling_h, normal_xz=(-1.0, 0.0)),
            # Wall 2: South (from SE to SW) -> inward normal is -Z (0, -1)
            WallSegment(vertices_xz=[floor_polygon[2], floor_polygon[3]], height=ceiling_h, normal_xz=(0.0, -1.0)),
            # Wall 3: West (from SW to NW) -> inward normal is +X (1, 0)
            WallSegment(vertices_xz=[floor_polygon[3], floor_polygon[0]], height=ceiling_h, normal_xz=(1.0, 0.0)),
        ]

        # 5. Detect openings for each wall
        openings: list[Opening] = []
        wall_masks = [n_mask, e_mask, s_mask, w_mask]
        for idx in range(4):
            w_pts = wall_pts[wall_masks[idx]]
            w_start = floor_polygon[idx]
            w_end = floor_polygon[(idx + 1) % 4]
            inward_norm = walls[idx].normal_xz
            w_openings = self._detect_wall_openings(
                wall_pts=w_pts,
                wall_start_xz=w_start,
                wall_end_xz=w_end,
                wall_idx=idx,
                inward_normal_xz=inward_norm,
                ceiling_h=ceiling_h,
            )
            openings.extend(w_openings)

        return FittedRoomStructure(
            floor_polygon_xz=floor_polygon,
            ceiling_height=round(ceiling_h, 3),
            walls=walls,
            openings=openings,
        )
