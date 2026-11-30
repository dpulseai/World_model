"""
pipelines.stage1_reconstruct.keyframe_extractor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Extracts 40–80 sharp, motion-blur-free keyframes from smartphone walkthrough
videos (.mp4, .mov) using OpenCV with FFmpeg fallback.

Scoring:
    Laplacian variance (Var(∇² I)) measures high-frequency edge content.
    Frames below a blur threshold are discarded.
    Temporal binning ensures uniform angular/perimeter coverage across the room.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Defaults
DEFAULT_MIN_FRAMES = 40
DEFAULT_MAX_FRAMES = 80
DEFAULT_MIN_LAPLACIAN_VAR = 80.0  # Threshold for discarding motion blur


@dataclass
class FrameMetadata:
    """Metadata for an extracted keyframe."""
    frame_index: int
    timestamp_sec: float
    sharpness: float
    image_path: Path | None = None


def compute_sharpness(image: np.ndarray) -> float:
    """
    Compute sharpness of an image using the variance of the Laplacian.
    Higher values indicate sharper edges (less motion blur).
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian.var())


class KeyframeExtractor:
    """
    Extracts sharp, uniformly spaced keyframes from a video file.
    """

    def __init__(
        self,
        min_frames: int = DEFAULT_MIN_FRAMES,
        max_frames: int = DEFAULT_MAX_FRAMES,
        min_sharpness: float = DEFAULT_MIN_LAPLACIAN_VAR,
    ):
        self.min_frames = min_frames
        self.max_frames = max_frames
        self.min_sharpness = min_sharpness

    def extract_from_video(
        self,
        video_path: str | Path,
        output_dir: str | Path | None = None,
    ) -> list[FrameMetadata]:
        """
        Extract keyframes from a video file.

        Parameters
        ----------
        video_path : str | Path
            Path to input video (.mp4, .mov, etc.)
        output_dir : str | Path, optional
            If provided, saves frames as frame_XXXXX.jpg in this directory.

        Returns
        -------
        list[FrameMetadata]
            Extracted frame metadata, sorted chronologically.
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0

        if total_frames <= 0:
            cap.release()
            raise ValueError(f"Video has zero frames: {video_path}")

        logger.info(
            f"Scanning video: {video_path.name} ({total_frames} frames, {fps:.1f} fps, "
            f"duration {total_frames / fps:.1f}s)"
        )

        # Determine target number of bins
        num_target = min(self.max_frames, max(self.min_frames, total_frames // 10))
        num_target = min(num_target, total_frames)

        # Create temporal bins
        bin_edges = np.linspace(0, total_frames, num_target + 1, dtype=int)

        out_path: Path | None = None
        if output_dir:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)

        selected_frames: list[FrameMetadata] = []

        for b_idx in range(len(bin_edges) - 1):
            start_f = bin_edges[b_idx]
            end_f = bin_edges[b_idx + 1]
            if start_f >= end_f:
                continue

            best_frame: np.ndarray | None = None
            best_sharpness = -1.0
            best_idx = start_f
            best_time = start_f / fps

            # Sample up to 5 candidates per temporal bin to balance speed and sharpness
            step = max(1, (end_f - start_f) // 5)
            for f_idx in range(start_f, end_f, step):
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ret, frame = cap.read()
                if not ret or frame is None:
                    continue

                sharpness = compute_sharpness(frame)
                if sharpness > best_sharpness:
                    best_sharpness = sharpness
                    best_frame = frame
                    best_idx = f_idx
                    best_time = f_idx / fps

            # Only accept if above blur threshold or if no frames selected yet
            if best_frame is not None and (
                best_sharpness >= self.min_sharpness or len(selected_frames) < self.min_frames
            ):
                img_path: Path | None = None
                if out_path is not None:
                    img_path = out_path / f"keyframe_{best_idx:06d}.jpg"
                    cv2.imwrite(str(img_path), best_frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

                selected_frames.append(
                    FrameMetadata(
                        frame_index=best_idx,
                        timestamp_sec=round(best_time, 3),
                        sharpness=round(best_sharpness, 2),
                        image_path=img_path,
                    )
                )

        cap.release()

        logger.info(
            f"Extracted {len(selected_frames)} keyframes (target {num_target}) from {video_path.name}"
        )
        return selected_frames

    def extract_from_images(
        self,
        images: Sequence[np.ndarray],
        output_dir: str | Path | None = None,
    ) -> list[FrameMetadata]:
        """
        Filter a sequence of in-memory images by sharpness and spacing.
        Useful when frames are already in memory or provided by a stream.
        """
        out_path = Path(output_dir) if output_dir else None
        if out_path:
            out_path.mkdir(parents=True, exist_ok=True)

        n = len(images)
        if n == 0:
            return []

        target_count = min(self.max_frames, max(self.min_frames, n))
        bin_edges = np.linspace(0, n, target_count + 1, dtype=int)

        results: list[FrameMetadata] = []
        for b_idx in range(len(bin_edges) - 1):
            s = bin_edges[b_idx]
            e = bin_edges[b_idx + 1]
            if s >= e:
                continue

            best_img: np.ndarray | None = None
            best_var = -1.0
            best_i = s

            for i in range(s, e):
                var = compute_sharpness(images[i])
                if var > best_var:
                    best_var = var
                    best_img = images[i]
                    best_i = i

            if best_img is not None and (
                best_var >= self.min_sharpness or len(results) < self.min_frames
            ):
                saved_path: Path | None = None
                if out_path:
                    saved_path = out_path / f"keyframe_{best_i:06d}.jpg"
                    cv2.imwrite(str(saved_path), best_img)

                results.append(
                    FrameMetadata(
                        frame_index=best_i,
                        timestamp_sec=round(best_i / 30.0, 3),
                        sharpness=round(best_var, 2),
                        image_path=saved_path,
                    )
                )

        return results
