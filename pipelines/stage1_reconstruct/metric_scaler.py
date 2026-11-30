"""
pipelines.stage1_reconstruct.metric_scaler
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Rescales arbitrary-scale 3D point clouds to exact metric metres and aligns
them to a canonical Manhattan coordinate frame:
  - Floor plane lies flush at y = 0.
  - Up-vector is strictly +Y (Three.js / React Three Fiber convention).
  - Primary dominant wall is aligned parallel to the X-axis.

Scale Locking:
  - Ceiling height mode: auto-detects floor and ceiling planes, computes vertical
    distance Δh, and applies scale S = target_ceiling_m / Δh.
  - Reference segment mode: computes Euclidean distance between two reference
    points (e.g. door jambs or heights) and scales to match known real-world metres.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ScaledPointCloud:
    """Metric-accurate point cloud aligned to Manhattan frame."""
    points: np.ndarray  # (N, 3) float32 in exact metric metres
    colors: np.ndarray  # (N, 3) uint8
    scale_factor: float
    ceiling_height_m: float
    rotation_matrix: np.ndarray  # 3x3 rotation applied
    translation_vector: np.ndarray  # 3 translation applied


class MetricScaler:
    """
    Detects floor/ceiling boundaries, locks metric scale, and aligns to Manhattan frame.
    """

    def __init__(
        self,
        target_ceiling_height_m: float | None = 2.8,
        reference_segment_m: float | None = None,
        vertical_axis: str = "auto",  # 'auto', 'y', or 'z'
    ):
        self.target_ceiling_h = target_ceiling_height_m
        self.ref_segment_m = reference_segment_m
        self.vertical_axis = vertical_axis

    def _determine_up_axis(self, points: np.ndarray) -> int:
        """Find the axis with the highest spread of horizontal planes (typically Y or Z)."""
        if self.vertical_axis == "y":
            return 1
        elif self.vertical_axis == "z":
            return 2

        # In PCA / bounding box analysis, rooms typically have smaller height than width/depth,
        # or we check variance along axes
        var = np.var(points, axis=0)
        # Vertical axis often has distinct bimodality (floor and ceiling peaks in histogram)
        bimodality_scores = []
        for ax in range(3):
            hist, _ = np.histogram(points[:, ax], bins=50)
            # Count peaks
            peaks = (hist[1:-1] > hist[:-2]) & (hist[1:-1] > hist[2:])
            bimodality_scores.append(np.sum(peaks))

        # Default to Y-up (axis 1) if ambiguity, else pick axis with strongest floor/ceiling peaks
        return 1 if bimodality_scores[1] >= bimodality_scores[2] else 2

    def _detect_floor_ceiling(
        self,
        coords_1d: np.ndarray,
        percentile_cut: float = 2.0,
    ) -> Tuple[float, float]:
        """
        Estimate floor and ceiling positions from coordinates along the vertical axis
        using histogram mode detection.
        """
        p_low = np.percentile(coords_1d, percentile_cut)
        p_high = np.percentile(coords_1d, 100.0 - percentile_cut)
        clipped = coords_1d[(coords_1d >= p_low) & (coords_1d <= p_high)]

        hist, bin_edges = np.histogram(clipped, bins=80)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0

        # Floor is the lowest prominent peak; ceiling is the highest prominent peak
        mid_point = (p_low + p_high) / 2.0
        floor_mask = bin_centers < mid_point
        ceil_mask = bin_centers >= mid_point

        floor_peak_idx = np.argmax(hist * floor_mask)
        ceil_peak_idx = np.argmax(hist * ceil_mask)

        floor_pos = float(bin_centers[floor_peak_idx])
        ceil_pos = float(bin_centers[ceil_peak_idx])

        return floor_pos, ceil_pos

    def scale_and_align(
        self,
        points: np.ndarray,
        colors: np.ndarray,
        ref_points: Tuple[np.ndarray, np.ndarray] | None = None,
    ) -> ScaledPointCloud:
        """
        Scale point cloud to exact metric metres and orient to canonical Manhattan frame.

        Parameters
        ----------
        points : np.ndarray
            (N, 3) raw point coordinates.
        colors : np.ndarray
            (N, 3) RGB colors.
        ref_points : tuple of two (3,) arrays, optional
            Known distance reference points (e.g. top and bottom of a 2.1m door).

        Returns
        -------
        ScaledPointCloud
            Scaled and Manhattan-aligned point cloud.
        """
        pts = points.copy().astype(np.float32)
        cols = colors.copy()

        # Step 1: Detect vertical axis and reorder if Z-up -> Y-up
        up_ax = self._determine_up_axis(pts)
        R_up = np.eye(3, dtype=np.float32)
        if up_ax == 2:
            # Z is up -> rotate so Y is up: (x, y, z) -> (x, z, -y)
            R_up = np.array([
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, -1.0, 0.0],
            ], dtype=np.float32)
            pts = pts @ R_up.T

        # Step 2: Detect floor and ceiling in current arbitrary units
        raw_floor, raw_ceil = self._detect_floor_ceiling(pts[:, 1])
        raw_height = abs(raw_ceil - raw_floor)
        if raw_height < 1e-4:
            raise ValueError(f"Could not separate floor and ceiling (height={raw_height:.4f})")

        # Step 3: Compute metric scale factor
        if ref_points is not None and self.ref_segment_m is not None:
            pA, pB = ref_points
            curr_dist = float(np.linalg.norm(pA - pB))
            if curr_dist < 1e-5:
                raise ValueError("Reference points are identical")
            scale = float(self.ref_segment_m) / curr_dist
            logger.info(f"Scaled using reference segment: {curr_dist:.3f} -> {self.ref_segment_m}m (S={scale:.4f})")
        elif self.target_ceiling_h is not None:
            scale = float(self.target_ceiling_h) / raw_height
            logger.info(
                f"Scaled using ceiling height: raw={raw_height:.3f} -> target={self.target_ceiling_h:.2f}m "
                f"(S={scale:.4f})"
            )
        else:
            scale = 1.0

        pts *= scale
        metric_floor = raw_floor * scale
        metric_ceil = raw_ceil * scale
        metric_height = metric_ceil - metric_floor

        # Step 4: Translate floor to y = 0
        t_y = -metric_floor
        pts[:, 1] += t_y

        # Step 5: Manhattan 2D rotation around Y-axis to align primary wall with X-axis
        # Compute 2D PCA on XZ plane to find dominant horizontal wall direction
        xz_points = pts[:, [0, 2]]
        xz_cov = np.cov(xz_points, rowvar=False)
        evals, evecs = np.linalg.eigh(xz_cov)
        dominant_dir = evecs[:, np.argmax(evals)]  # (dx, dz)

        # Angle to rotate dominant direction into (+1, 0)
        angle = np.arctan2(dominant_dir[1], dominant_dir[0])
        # Snap to nearest 90° modulo
        angle_mod = angle % (np.pi / 2)
        if angle_mod > np.pi / 4:
            angle_mod -= np.pi / 2

        cos_a = float(np.cos(-angle_mod))
        sin_a = float(np.sin(-angle_mod))
        R_yaw = np.array([
            [cos_a, 0.0, -sin_a],
            [0.0, 1.0, 0.0],
            [sin_a, 0.0, cos_a],
        ], dtype=np.float32)

        pts = pts @ R_yaw.T

        # Shift bounding box min corner of floor to positive quadrant (x >= 0, z >= 0)
        min_x = float(np.percentile(pts[:, 0], 1.0))
        min_z = float(np.percentile(pts[:, 2], 1.0))
        pts[:, 0] -= min_x
        pts[:, 2] -= min_z

        total_R = R_yaw @ R_up
        total_T = np.array([-min_x, t_y, -min_z], dtype=np.float32)

        return ScaledPointCloud(
            points=pts,
            colors=cols,
            scale_factor=scale,
            ceiling_height_m=round(metric_height, 3),
            rotation_matrix=total_R,
            translation_vector=total_T,
        )
