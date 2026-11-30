"""
Test suite for Stage 4: Photorealistic Render Bridge.
Covers:
  - ConditionPreprocessor (depth normalization, Canny edges, multiple-of-16 padding)
  - StyleLoRARegistry (adapter registry, prompt formatting, scale cap enforcement)
  - BFLUsageTracker (commercial license telemetry and audit trail)
  - MockRenderBackend (end-to-end rendering and validation)
  - GeometryFidelityVerifier (structural SSIM edge checking)
  - TrainStyleLoRA (dataset validation & ai-toolkit YAML generation)
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from PIL import Image

from pipelines.stage4_render.condition_preprocessor import (
    ConditionPreprocessor,
    extract_canny_edges,
    normalize_depth_buffer,
    pad_to_multiple_of_16,
)
from pipelines.stage4_render.lora_registry import (
    MAX_ALLOWED_LORA_SCALE,
    StyleConfig,
    StyleLoRARegistry,
)
from pipelines.stage4_render.flux_renderer import (
    BFLUsageTracker,
    MockRenderBackend,
    RenderRequest,
    RenderResult,
)
from pipelines.stage4_render.geometry_fidelity import (
    GeometryFidelityVerifier,
    compute_ssim_opencv,
)
from pipelines.stage4_render.train_style_lora import (
    build_ai_toolkit_config,
    validate_training_dataset,
)


# ════════════════════════════════════════════════════════════════════
#  1. Condition Preprocessor Tests
# ════════════════════════════════════════════════════════════════════

class TestConditionPreprocessor:
    def test_depth_normalization_near_far(self):
        """Near pixels (small distance values) must become bright (255) and far dark (0)."""
        # Synthetic depth: distance from 1.0m (near) to 5.0m (far)
        depth_raw = np.linspace(1.0, 5.0, 100, dtype=np.float32).reshape(10, 10)
        norm = normalize_depth_buffer(depth_raw, invert_near_far=False)

        assert norm.shape == (10, 10)
        assert norm.dtype == np.uint8
        # Near (1.0m) -> bright
        assert norm[0, 0] == 255
        # Far (5.0m) -> dark
        assert norm[-1, -1] == 0

    def test_canny_edge_extraction(self):
        """Extracts sharp edges from synthetic normal map."""
        # Split image: half blue, half green
        normal_map = np.zeros((100, 100, 3), dtype=np.uint8)
        normal_map[:, :50] = [255, 128, 128]
        normal_map[:, 50:] = [128, 255, 128]

        edges = extract_canny_edges(normal_map, low_threshold=50, high_threshold=150)
        assert edges.shape == (100, 100, 3)
        assert edges.dtype == np.uint8
        # Vertical boundary at x=50 must have edge pixels
        assert np.max(edges[:, 48:52]) == 255

    def test_padding_to_multiple_of_16(self):
        """Arbitrary odd dimensions must be padded strictly to multiples of 16."""
        odd_img = np.zeros((333, 477, 3), dtype=np.uint8)
        target = (1024, 768)
        padded, offsets = pad_to_multiple_of_16(odd_img, target_size=target)

        assert padded.size == (1024, 768)
        assert padded.size[0] % 16 == 0
        assert padded.size[1] % 16 == 0
        top, bottom, left, right = offsets
        assert top >= 0 and bottom >= 0 and left >= 0 and right >= 0


# ════════════════════════════════════════════════════════════════════
#  2. Style LoRA Registry Tests
# ════════════════════════════════════════════════════════════════════

class TestStyleLoRARegistry:
    def test_default_styles_registered(self):
        registry = StyleLoRARegistry()
        styles = registry.list_styles()
        assert "contemporary_indian" in styles
        assert "japandi" in styles
        assert "minimalist_modern" in styles
        assert "industrial" in styles

    def test_prompt_formatting_injects_trigger(self):
        registry = StyleLoRARegistry()
        base = "spacious living room with large sofa and floor lamp"
        formatted = registry.format_prompt(base, style_id="japandi")

        assert "japandi_style" in formatted
        assert "white oak" in formatted
        assert "living room" in formatted

    def test_enforce_scale_cap(self):
        registry = StyleLoRARegistry()
        # Scale of 0.95 should be clamped to 0.75
        clamped = registry.enforce_scale_cap(0.95, style_id="japandi")
        assert clamped <= MAX_ALLOWED_LORA_SCALE
        assert clamped == 0.75

        # Normal scale 0.65 should remain unchanged
        safe = registry.enforce_scale_cap(0.65, style_id="japandi")
        assert safe == 0.65


# ════════════════════════════════════════════════════════════════════
#  3. BFL Usage Tracker Tests
# ════════════════════════════════════════════════════════════════════

class TestBFLUsageTracker:
    def test_record_and_query_usage(self):
        tracker = BFLUsageTracker(api_key="test_bfl_key_123")
        rec1 = tracker.record_usage(
            request_id="req_001",
            tenant_id="tenant_alpha",
            resolution=(1024, 1024),
        )
        rec2 = tracker.record_usage(
            request_id="req_002",
            tenant_id="tenant_beta",
            resolution=(1344, 768),
        )

        assert rec1["request_id"] == "req_001"
        assert rec1["has_api_key"] is True
        logs = tracker.get_logs()
        assert len(logs) == 2
        assert logs[1]["tenant_id"] == "tenant_beta"


# ════════════════════════════════════════════════════════════════════
#  4. Mock Render Backend Tests
# ════════════════════════════════════════════════════════════════════

class TestMockRenderBackend:
    def test_end_to_end_render(self, tmp_path):
        tracker = BFLUsageTracker(api_key="fake_key")
        backend = MockRenderBackend(usage_tracker=tracker)

        # Create synthetic depth & normal maps
        depth = np.full((512, 512), 150, dtype=np.uint8)
        normal = np.full((512, 512, 3), [128, 128, 255], dtype=np.uint8)
        normal[200:300, 200:300] = [255, 128, 128]  # add feature box

        out_img_path = tmp_path / "render_output.png"
        req = RenderRequest(
            request_id="req_test_01",
            tenant_id="client_design_co",
            prompt="modern dining room with oak table",
            depth_map=depth,
            rgb_or_normal_map=normal,
            style_id="japandi",
            lora_scale=0.65,
            width=1024,
            height=1024,
            output_path=out_img_path,
        )

        res = backend.render(req)

        assert isinstance(res, RenderResult)
        assert res.image.size == (1024, 1024)
        assert out_img_path.exists()
        assert res.render_time_sec >= 0.0

        # Verify BFL telemetry logged
        assert len(tracker.get_logs()) == 1
        assert tracker.get_logs()[0]["request_id"] == "req_test_01"

    def test_non_multiple_of_16_raises(self):
        backend = MockRenderBackend()
        depth = np.zeros((100, 100), dtype=np.uint8)
        normal = np.zeros((100, 100, 3), dtype=np.uint8)

        req = RenderRequest(
            request_id="bad_res",
            tenant_id="tenant_1",
            prompt="room",
            depth_map=depth,
            rgb_or_normal_map=normal,
            width=1000,  # Not multiple of 16
            height=1000,
        )
        with pytest.raises(ValueError, match="multiples of 16"):
            backend.render(req)


# ════════════════════════════════════════════════════════════════════
#  5. Geometry Fidelity Verification Tests
# ════════════════════════════════════════════════════════════════════

class TestGeometryFidelity:
    def test_ssim_opencv_identical_images(self):
        img = np.zeros((100, 100), dtype=np.uint8)
        img[30:70, 30:70] = 255
        score = compute_ssim_opencv(img, img)
        assert score > 0.99

    def test_geometry_fidelity_verifier_passes_on_aligned(self):
        verifier = GeometryFidelityVerifier(threshold=0.75)

        # Base structural silhouette
        struct = np.zeros((200, 200, 3), dtype=np.uint8)
        struct[50:150, 50:150] = 255  # Box silhouette
        edges = extract_canny_edges(struct)

        report = verifier.verify(rendered_image=struct, conditioning_edges=edges)
        assert report.passed is True
        assert report.ssim_score >= 0.75

    def test_geometry_fidelity_verifier_fails_on_hallucinated(self):
        verifier = GeometryFidelityVerifier(threshold=0.75)

        # Conditioning has a centered square
        cond = np.zeros((200, 200, 3), dtype=np.uint8)
        cond[50:150, 50:150] = 255

        # Rendered image has an empty canvas (walls disappeared / hallucination)
        blank = np.zeros((200, 200, 3), dtype=np.uint8)

        report = verifier.verify(rendered_image=blank, conditioning_edges=cond)
        assert report.passed is False
        assert report.ssim_score < 0.75


# ════════════════════════════════════════════════════════════════════
#  6. Train Style LoRA & Dataset Validation Tests
# ════════════════════════════════════════════════════════════════════

class TestTrainStyleLoRA:
    def test_dataset_validation_and_config_generation(self, tmp_path):
        data_dir = tmp_path / "dataset"
        data_dir.mkdir(parents=True, exist_ok=True)
        trigger = "c_ind_style"

        # Create 5 synthetic training samples (image + matching caption with trigger)
        for i in range(5):
            img = np.full((600, 600, 3), 150 + i * 10, dtype=np.uint8)
            img_path = data_dir / f"interior_{i:03d}.jpg"
            cv2.imwrite(str(img_path), img)

            txt_path = data_dir / f"interior_{i:03d}.txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(f"photograph of a room in {trigger}, teakwood and brass finishes")

        report = validate_training_dataset(data_dir, trigger_token=trigger, min_resolution=512)
        assert report.valid is True
        assert report.total_images == 5
        assert report.matched_captions == 5
        assert len(report.missing_trigger_tokens) == 0

        # Build YAML config
        out_dir = tmp_path / "lora_out"
        cfg = build_ai_toolkit_config(
            style_name="contemporary_indian",
            trigger_token=trigger,
            dataset_dir=data_dir,
            output_dir=out_dir,
            steps=2000,
        )
        assert cfg["config"]["process"][0]["trigger_word"] == trigger
        assert cfg["config"]["process"][0]["network"]["linear"] == 16
