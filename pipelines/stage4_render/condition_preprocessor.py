"""
pipelines.stage4_render.condition_preprocessor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Prepares raw camera buffers from React Three Fiber (or offline renders)
for conditioning FLUX.1-dev ControlNet:
  1. Depth Map Normalization: converts raw float/16-bit or 8-bit depth buffers to
     standard [0, 255] RGB where near = bright (255) and far = dark (0),
     matching the Flux.1-Depth convention.
  2. Structural Canny Edge Extraction: applies dual-threshold cv2.Canny to the
     normal map (or RGB buffer) to capture sharp geometric silhouettes.
  3. Aspect-Preserving Multiple-of-16 Padding: letterboxes/pads images so that
     width and height are strictly divisible by 16 (e.g. 1024x1024, 1344x768)
     preventing ControlNet dimension mismatch errors.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_CANNY_LOW = 50
DEFAULT_CANNY_HIGH = 150
DEFAULT_TARGET_SIZE = (1024, 1024)


@dataclass
class ProcessedConditions:
    """Preprocessed conditioning buffers ready for FLUX ControlNet."""
    depth_image: Image.Image  # Normalized RGB PIL image
    canny_image: Image.Image  # 3-channel RGB PIL image of structural edges
    original_size: Tuple[int, int]  # (width, height)
    target_size: Tuple[int, int]    # (width, height) divisible by 16
    pad_offsets: Tuple[int, int, int, int]  # (top, bottom, left, right) padding applied


def normalize_depth_buffer(
    depth_buffer: np.ndarray | Image.Image,
    invert_near_far: bool = False,
) -> np.ndarray:
    """
    Normalize depth buffer to 8-bit [0, 255] grayscale array where
    near = bright (255) and far = dark (0).
    """
    if isinstance(depth_buffer, Image.Image):
        arr = np.array(depth_buffer)
    else:
        arr = np.asarray(depth_buffer)

    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    arr = arr.astype(np.float32)

    # Avoid divide-by-zero on flat depth
    d_min = float(np.min(arr))
    d_max = float(np.max(arr))
    if abs(d_max - d_min) < 1e-6:
        norm = np.full(arr.shape, 128, dtype=np.uint8)
    else:
        norm = (arr - d_min) / (d_max - d_min) * 255.0
        norm = norm.astype(np.uint8)

    # Flux standard: near = white (255), far = black (0)
    # If the input had far = high values, invert so near is bright
    if not invert_near_far:
        norm = 255 - norm

    return norm


def extract_canny_edges(
    rgb_or_normal: np.ndarray | Image.Image,
    low_threshold: int = DEFAULT_CANNY_LOW,
    high_threshold: int = DEFAULT_CANNY_HIGH,
) -> np.ndarray:
    """
    Extract sharp structural edges using cv2.Canny.
    For 3-channel normal maps, computes edges per channel and takes maximum
    so that normal direction changes (X vs Y vs Z) are preserved even if
    grayscale luminance is similar.
    Returns 3-channel uint8 RGB image of edges.
    """
    if isinstance(rgb_or_normal, Image.Image):
        arr = np.array(rgb_or_normal)
    else:
        arr = np.asarray(rgb_or_normal)

    if arr.ndim == 3:
        # Compute edges on each channel to capture normal discontinuities across any axis
        edge_channels = [
            cv2.Canny(arr[:, :, c], low_threshold, high_threshold) for c in range(arr.shape[2])
        ]
        edges = np.maximum.reduce(edge_channels)
    else:
        edges = cv2.Canny(arr.astype(np.uint8), low_threshold, high_threshold)

    edges_rgb = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    return edges_rgb


def pad_to_multiple_of_16(
    image: np.ndarray | Image.Image,
    target_size: Tuple[int, int] = DEFAULT_TARGET_SIZE,
) -> tuple[Image.Image, Tuple[int, int, int, int]]:
    """
    Resize image to fit within target_size (width, height) preserving aspect ratio,
    and letterbox pad with black borders so dimensions match target_size exactly.
    """
    if isinstance(image, Image.Image):
        arr = np.array(image)
    else:
        arr = np.asarray(image)

    orig_h, orig_w = arr.shape[:2]
    target_w, target_h = target_size

    # Ensure target dimensions are multiples of 16
    target_w = (target_w // 16) * 16
    target_h = (target_h // 16) * 16

    # Compute scale to fit inside target bounds
    scale = min(target_w / orig_w, target_h / orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    # Resize
    resized = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Compute padding
    pad_top = (target_h - new_h) // 2
    pad_bottom = target_h - new_h - pad_top
    pad_left = (target_w - new_w) // 2
    pad_right = target_w - new_w - pad_left

    if arr.ndim == 3:
        padded = cv2.copyMakeBorder(
            resized, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=[0, 0, 0]
        )
    else:
        padded = cv2.copyMakeBorder(
            resized, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=0
        )

    return Image.fromarray(padded), (pad_top, pad_bottom, pad_left, pad_right)


class ConditionPreprocessor:
    """
    Main preprocessor for ControlNet-Union-Pro conditioning inputs.
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = DEFAULT_TARGET_SIZE,
        canny_low: int = DEFAULT_CANNY_LOW,
        canny_high: int = DEFAULT_CANNY_HIGH,
    ):
        self.target_size = target_size
        self.canny_low = canny_low
        self.canny_high = canny_high

    def process(
        self,
        depth_buffer: np.ndarray | Image.Image,
        rgb_or_normal: np.ndarray | Image.Image,
    ) -> ProcessedConditions:
        """
        Normalize depth and extract edges, then pad to target resolution.
        """
        if isinstance(depth_buffer, Image.Image):
            orig_size = depth_buffer.size
        else:
            orig_size = (depth_buffer.shape[1], depth_buffer.shape[0])

        # 1. Normalize depth to [0, 255] RGB
        depth_norm = normalize_depth_buffer(depth_buffer)
        depth_rgb = cv2.cvtColor(depth_norm, cv2.COLOR_GRAY2RGB)

        # 2. Extract Canny edges
        canny_rgb = extract_canny_edges(rgb_or_normal, self.canny_low, self.canny_high)

        # 3. Resize and pad both to target size divisible by 16
        padded_depth, pad_offsets = pad_to_multiple_of_16(depth_rgb, self.target_size)
        padded_canny, _ = pad_to_multiple_of_16(canny_rgb, self.target_size)

        return ProcessedConditions(
            depth_image=padded_depth,
            canny_image=padded_canny,
            original_size=orig_size,
            target_size=self.target_size,
            pad_offsets=pad_offsets,
        )
