"""
pipelines.stage4_render.geometry_fidelity
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Post-render quality assurance:
  - Computes Structural Similarity Index (SSIM) between the input structural
    conditioning (Canny edges / depth discontinuities) and the rendered image
    edge map.
  - Enforces a strict fidelity threshold (SSIM >= 0.75).
  - Automatically flags hallucinated openings, shifted wall baselines, or distorted
    furniture silhouettes where generative AI deviated from metric geometry.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

DEFAULT_FIDELITY_THRESHOLD = 0.75


@dataclass
class FidelityReport:
    """QA assessment of rendered image structural fidelity."""
    passed: bool
    ssim_score: float
    threshold: float
    message: str


def compute_ssim_opencv(
    img1: np.ndarray,
    img2: np.ndarray,
    window_size: int = 11,
    k1: float = 0.01,
    k2: float = 0.03,
) -> float:
    """
    Compute Structural Similarity (SSIM) between two single-channel images
    using Gaussian-weighted statistics (Wang et al., 2004).
    """
    if img1.shape != img2.shape:
        img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

    x = img1.astype(np.float64)
    y = img2.astype(np.float64)

    L = 255.0  # Dynamic range
    c1 = (k1 * L) ** 2
    c2 = (k2 * L) ** 2

    kernel = (window_size, window_size)
    sigma = 1.5

    mu_x = cv2.GaussianBlur(x, kernel, sigma)
    mu_y = cv2.GaussianBlur(y, kernel, sigma)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = cv2.GaussianBlur(x * x, kernel, sigma) - mu_x_sq
    sigma_y_sq = cv2.GaussianBlur(y * y, kernel, sigma) - mu_y_sq
    sigma_xy = cv2.GaussianBlur(x * y, kernel, sigma) - mu_xy

    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)

    ssim_map = numerator / (denominator + 1e-12)
    return float(np.mean(ssim_map))


class GeometryFidelityVerifier:
    """
    Verifies that the rendered image strictly adhered to the input 3D scene geometry.
    """

    def __init__(self, threshold: float = DEFAULT_FIDELITY_THRESHOLD):
        self.threshold = threshold

    def verify(
        self,
        rendered_image: np.ndarray | Image.Image,
        conditioning_edges: np.ndarray | Image.Image,
    ) -> FidelityReport:
        """
        Compare edge map of rendered output against input conditioning edges.

        Parameters
        ----------
        rendered_image : np.ndarray | Image.Image
            The generated photorealistic output image.
        conditioning_edges : np.ndarray | Image.Image
            The Canny edge or depth discontinuity conditioning buffer.

        Returns
        -------
        FidelityReport
        """
        # Convert rendered image to grayscale
        if isinstance(rendered_image, Image.Image):
            rend_arr = np.array(rendered_image)
        else:
            rend_arr = np.asarray(rendered_image)

        if rend_arr.ndim == 3:
            rend_gray = cv2.cvtColor(rend_arr, cv2.COLOR_RGB2GRAY)
        else:
            rend_gray = rend_arr

        # Extract edges from the rendered image
        rend_edges = cv2.Canny(rend_gray, 50, 150)

        # Convert conditioning edges to grayscale
        if isinstance(conditioning_edges, Image.Image):
            cond_arr = np.array(conditioning_edges)
        else:
            cond_arr = np.asarray(conditioning_edges)

        if cond_arr.ndim == 3:
            cond_gray = cv2.cvtColor(cond_arr, cv2.COLOR_RGB2GRAY)
        else:
            cond_gray = cond_arr

        # If conditioning buffer is a filled surface/normal map rather than sparse edges
        # (edge maps typically have < 8% non-zero pixels), extract edges
        non_zero_ratio = np.count_nonzero(cond_gray) / max(1, cond_gray.size)
        if non_zero_ratio > 0.08:
            cond_edges = cv2.Canny(cond_gray, 50, 150)
        else:
            cond_edges = cond_gray

        # Dilate edges slightly by 1px to allow minor sub-pixel rendering blur
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated_cond = cv2.dilate(cond_gray, kernel)
        dilated_rend = cv2.dilate(rend_edges, kernel)

        # Compute SSIM
        ssim = compute_ssim_opencv(dilated_cond, dilated_rend)
        passed = ssim >= self.threshold

        if passed:
            msg = f"✅ Geometry fidelity check passed: SSIM={ssim:.3f} >= {self.threshold:.2f}"
            logger.info(msg)
        else:
            msg = (
                f"⚠️ Geometry fidelity violation: SSIM={ssim:.3f} < threshold ({self.threshold:.2f}). "
                "Possible hallucinated opening or shifted wall baseline."
            )
            logger.warning(msg)

        return FidelityReport(
            passed=passed,
            ssim_score=round(ssim, 3),
            threshold=self.threshold,
            message=msg,
        )
