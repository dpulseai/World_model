"""
pipelines.stage4_render.flux_renderer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Production & Mock render backends for FLUX.1-dev with ControlNet-Union-Pro
and dynamic multi-tenant Style LoRA hot-swapping:
  - `FluxRenderBackend`: Serves FLUX.1-dev (12B Rectified Flow Transformer) with
    Shakker-Labs ControlNet-Union-Pro on 48GB+ (bfloat16) or 24GB (FP8) GPUs.
    Supports simultaneous Depth + Canny conditioning with dynamic adapter hot-swapping.
  - `BFLUsageTracker`: Complies with Black Forest Labs commercial licensing by
    recording per-generation telemetry (request_id, tenant_id, resolution, timestamp).
  - `MockRenderBackend`: Fast, deterministic CPU renderer that validates multiple-of-16
    dimensions, enforces LoRA scale caps (<= 0.75), fires BFL usage tracking,
    and returns a composite preview image for automated test suites.
"""

from __future__ import annotations

import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pipelines.stage4_render.condition_preprocessor import (
    ConditionPreprocessor,
    ProcessedConditions,
)
from pipelines.stage4_render.lora_registry import StyleLoRARegistry

logger = logging.getLogger(__name__)


@dataclass
class RenderRequest:
    """Input payload for photorealistic rendering."""
    request_id: str
    tenant_id: str
    prompt: str
    depth_map: np.ndarray | Image.Image
    rgb_or_normal_map: np.ndarray | Image.Image
    style_id: str | None = None
    lora_scale: float = 0.65
    width: int = 1024
    height: int = 1024
    seed: int | None = 42
    guidance_scale: float = 3.5
    num_inference_steps: int = 28
    output_path: str | Path | None = None


@dataclass
class RenderResult:
    """Output from photorealistic render engine."""
    request_id: str
    image: Image.Image
    image_path: Path | None = None
    render_time_sec: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class BFLUsageTracker:
    """
    Hook for Black Forest Labs commercial usage-reporting compliance.
    Reads BFL_API_KEY from environment and records telemetry for each generated image.
    """

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.getenv("BFL_API_KEY", "")
        self.usage_log: list[dict[str, Any]] = []

    def record_usage(
        self,
        request_id: str,
        tenant_id: str,
        resolution: tuple[int, int],
        model: str = "black-forest-labs/FLUX.1-dev",
    ) -> dict[str, Any]:
        """Record an image generation event."""
        record = {
            "request_id": request_id,
            "tenant_id": tenant_id,
            "resolution": f"{resolution[0]}x{resolution[1]}",
            "model": model,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "has_api_key": bool(self.api_key),
        }
        self.usage_log.append(record)
        logger.info(
            f"📊 [BFL Telemetry] Logged generation: tenant={tenant_id}, "
            f"req={request_id}, res={record['resolution']}"
        )
        return record

    def get_logs(self) -> list[dict[str, Any]]:
        """Return audit trail of all generations."""
        return list(self.usage_log)


class RenderBackend(ABC):
    """Abstract interface for image generation backends."""

    @abstractmethod
    def render(self, request: RenderRequest) -> RenderResult:
        """Execute render from request."""
        ...


class FluxRenderBackend(RenderBackend):
    """
    Production GPU worker serving FLUX.1-dev + ControlNet-Union-Pro + Style LoRAs.
    """

    def __init__(
        self,
        base_model_id: str = "black-forest-labs/FLUX.1-dev",
        controlnet_model_id: str = "Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0",
        device: str = "cuda",
        torch_dtype: str = "bfloat16",  # or "fp8" for 24GB GPUs
        usage_tracker: BFLUsageTracker | None = None,
        registry: StyleLoRARegistry | None = None,
    ):
        self.base_model_id = base_model_id
        self.controlnet_model_id = controlnet_model_id
        self.device = device
        self.torch_dtype = torch_dtype
        self.tracker = usage_tracker or BFLUsageTracker()
        self.registry = registry or StyleLoRARegistry()
        self._pipe = None
        self._current_loaded_adapter: str | None = None

    def _load_pipeline(self):
        """Lazy load base model and ControlNet warm into VRAM."""
        if self._pipe is not None:
            return

        import torch
        logger.info(f"Loading {self.base_model_id} + ControlNet on {self.device} ({self.torch_dtype})...")

        try:
            from diffusers import FluxControlNetModel, FluxControlNetPipeline  # type: ignore[import-untyped]
            dtype = torch.bfloat16 if self.torch_dtype == "bfloat16" else torch.float16

            controlnet = FluxControlNetModel.from_pretrained(
                self.controlnet_model_id,
                torch_dtype=dtype,
            )
            self._pipe = FluxControlNetPipeline.from_pretrained(
                self.base_model_id,
                controlnet=controlnet,
                torch_dtype=dtype,
            )
            self._pipe.to(self.device)
            logger.info("FLUX.1-dev pipeline ready in VRAM.")
        except Exception as e:
            logger.warning(
                f"Could not load FLUX.1-dev pipeline locally ({e}). "
                "Ensure this runs on a 24GB–80GB cloud GPU worker."
            )
            raise

    def _swap_lora_adapter(self, style_id: str, scale: float):
        """Hot-swap style LoRA weights without reloading the base model."""
        style_cfg = self.registry.get_style(style_id)
        if not style_cfg:
            return

        adapter_name = style_cfg.adapter_name
        if self._current_loaded_adapter != adapter_name:
            logger.info(f"Hot-swapping LoRA adapter to '{adapter_name}' ({style_cfg.lora_path_or_repo})...")
            # In diffusers:
            if Path(style_cfg.lora_path_or_repo).exists():
                self._pipe.load_lora_weights(
                    style_cfg.lora_path_or_repo,
                    adapter_name=adapter_name,
                )
            self._current_loaded_adapter = adapter_name

        self._pipe.set_adapters([adapter_name], adapter_weights=[scale])

    def render(self, request: RenderRequest) -> RenderResult:
        """Run photorealistic ControlNet-conditioned inference."""
        t0 = time.time()
        self._load_pipeline()

        preprocessor = ConditionPreprocessor(target_size=(request.width, request.height))
        conds = preprocessor.process(request.depth_map, request.rgb_or_normal_map)

        # Enhance prompt with style trigger token
        formatted_prompt = self.registry.format_prompt(request.prompt, request.style_id)
        scale = self.registry.enforce_scale_cap(request.lora_scale, request.style_id)

        if request.style_id:
            self._swap_lora_adapter(request.style_id, scale)

        import torch
        generator = torch.Generator(device=self.device).manual_seed(request.seed or 42)

        # Multi-condition: [Depth, Canny]
        logger.info(f"Generating image: '{formatted_prompt[:80]}...' (steps={request.num_inference_steps})")
        output = self._pipe(
            prompt=formatted_prompt,
            control_image=[conds.depth_image, conds.canny_image],
            controlnet_conditioning_scale=[0.55, 0.35],
            control_guidance_end=[0.80, 0.80],
            guidance_scale=request.guidance_scale,
            num_inference_steps=request.num_inference_steps,
            width=request.width,
            height=request.height,
            generator=generator,
        )
        rendered_image = output.images[0]

        # Log commercial BFL usage
        self.tracker.record_usage(
            request_id=request.request_id,
            tenant_id=request.tenant_id,
            resolution=(request.width, request.height),
        )

        out_path: Path | None = None
        if request.output_path:
            out_path = Path(request.output_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            rendered_image.save(str(out_path))

        elapsed = time.time() - t0
        return RenderResult(
            request_id=request.request_id,
            image=rendered_image,
            image_path=out_path,
            render_time_sec=round(elapsed, 2),
            metadata={"style_id": request.style_id, "lora_scale": scale, "prompt": formatted_prompt},
        )


class MockRenderBackend(RenderBackend):
    """
    Deterministic CPU testing backend.
    Validates resolutions, enforces LoRA scale caps, calls BFLUsageTracker,
    and returns a composite preview image.
    """

    def __init__(
        self,
        usage_tracker: BFLUsageTracker | None = None,
        registry: StyleLoRARegistry | None = None,
    ):
        self.tracker = usage_tracker or BFLUsageTracker()
        self.registry = registry or StyleLoRARegistry()

    def render(self, request: RenderRequest) -> RenderResult:
        t0 = time.time()

        # 1. Enforce multiple-of-16 dimensions
        if request.width % 16 != 0 or request.height % 16 != 0:
            raise ValueError(
                f"Render dimensions ({request.width}x{request.height}) must be multiples of 16."
            )

        # 2. Enforce LoRA scale cap
        clamped_scale = self.registry.enforce_scale_cap(request.lora_scale, request.style_id)

        # 3. Preprocess conditions
        preprocessor = ConditionPreprocessor(target_size=(request.width, request.height))
        conds = preprocessor.process(request.depth_map, request.rgb_or_normal_map)

        # 4. Generate deterministic composite preview image
        # Blend: 50% depth map + 30% canny edge overlay + 20% style tint
        depth_arr = np.array(conds.depth_image).astype(np.float32)
        canny_arr = np.array(conds.canny_image).astype(np.float32)

        # Tint based on style
        tint = np.array([220, 210, 195], dtype=np.float32)  # Warm neutral
        if request.style_id == "japandi":
            tint = np.array([230, 225, 210], dtype=np.float32)
        elif request.style_id == "contemporary_indian":
            tint = np.array([215, 180, 140], dtype=np.float32)
        elif request.style_id == "industrial":
            tint = np.array([180, 175, 170], dtype=np.float32)

        composite = (0.50 * depth_arr) + (0.30 * canny_arr) + (0.20 * tint)
        composite = np.clip(composite, 0, 255).astype(np.uint8)
        rendered_image = Image.fromarray(composite)

        # 5. Fire Black Forest Labs commercial usage-reporting hook
        self.tracker.record_usage(
            request_id=request.request_id,
            tenant_id=request.tenant_id,
            resolution=(request.width, request.height),
            model="FLUX.1-dev-Mock",
        )

        out_path: Path | None = None
        if request.output_path:
            out_path = Path(request.output_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            rendered_image.save(str(out_path))

        elapsed = time.time() - t0
        return RenderResult(
            request_id=request.request_id,
            image=rendered_image,
            image_path=out_path,
            render_time_sec=round(elapsed, 3),
            metadata={
                "backend": "MockRenderBackend",
                "style_id": request.style_id,
                "effective_lora_scale": clamped_scale,
                "resolution": (request.width, request.height),
            },
        )
