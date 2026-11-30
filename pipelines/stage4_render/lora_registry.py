"""
pipelines.stage4_render.lora_registry
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Multi-tenant Style LoRA registry for FLUX.1-dev photorealistic interior rendering:
  - Curates verified interior design styles (Contemporary Indian, Japandi,
    Minimalist Modern, Industrial, etc.).
  - Binds each style to its unique trigger token and lighting/material prompt suffixes.
  - Enforces a strict scale cap (recommended 0.6–0.7, maximum 0.75) so that
    generative style never overrides the metric ControlNet geometry.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

MAX_ALLOWED_LORA_SCALE = 0.75
RECOMMENDED_DEFAULT_SCALE = 0.65


@dataclass
class StyleConfig:
    """Configuration for a specific fine-tuned interior design Style LoRA."""
    style_id: str
    adapter_name: str
    lora_path_or_repo: str
    trigger_token: str
    default_prompt_suffix: str
    recommended_scale: float = RECOMMENDED_DEFAULT_SCALE

    def __post_init__(self):
        if self.recommended_scale > MAX_ALLOWED_LORA_SCALE:
            logger.warning(
                f"Style '{self.style_id}' recommended scale ({self.recommended_scale}) "
                f"exceeds safety cap ({MAX_ALLOWED_LORA_SCALE}). Clamping to {MAX_ALLOWED_LORA_SCALE}."
            )
            self.recommended_scale = MAX_ALLOWED_LORA_SCALE


class StyleLoRARegistry:
    """
    Central registry of fine-tuned interior Style LoRA adapters.
    """

    def __init__(self):
        self._registry: dict[str, StyleConfig] = {}
        self._register_default_styles()

    def _register_default_styles(self) -> None:
        """Register canonical B2B interior design styles."""
        self.register(
            StyleConfig(
                style_id="contemporary_indian",
                adapter_name="style_contemporary_indian",
                lora_path_or_repo="models/loras/flux_contemporary_indian.safetensors",
                trigger_token="c_ind_style",
                default_prompt_suffix=(
                    "warm polished teakwood, intricate brass inlays, rich handwoven raw silk upholstery, "
                    "terracotta floor accents, soft diffused golden hour sunlight streaming through window"
                ),
                recommended_scale=0.65,
            )
        )
        self.register(
            StyleConfig(
                style_id="japandi",
                adapter_name="style_japandi",
                lora_path_or_repo="models/loras/flux_japandi.safetensors",
                trigger_token="japandi_style",
                default_prompt_suffix=(
                    "natural white oak, subtle wabi-sabi plaster walls, translucent shoji screen textures, "
                    "unbleached linen textiles, gentle overcast morning daylight, calm zen atmosphere"
                ),
                recommended_scale=0.65,
            )
        )
        self.register(
            StyleConfig(
                style_id="minimalist_modern",
                adapter_name="style_minimalist_modern",
                lora_path_or_repo="models/loras/flux_minimalist_modern.safetensors",
                trigger_token="min_mod_style",
                default_prompt_suffix=(
                    "smooth micro-cement floors, matte black powder-coated steel accents, "
                    "recessed architectural LED cove lighting, ultra-clean shadow gaps, neutral monochromatic tone"
                ),
                recommended_scale=0.60,
            )
        )
        self.register(
            StyleConfig(
                style_id="industrial",
                adapter_name="style_industrial",
                lora_path_or_repo="models/loras/flux_industrial.safetensors",
                trigger_token="industrial_loft_style",
                default_prompt_suffix=(
                    "reclaimed distressed timber, exposed brickwork, wrought iron structural frames, "
                    "exposed conduit details, warm ambient filament Edison bulb glow"
                ),
                recommended_scale=0.65,
            )
        )

    def register(self, config: StyleConfig) -> None:
        """Register or override a style config."""
        self._registry[config.style_id.lower()] = config
        logger.info(f"Registered Style LoRA: {config.style_id} (trigger: '{config.trigger_token}')")

    def get_style(self, style_id: str) -> StyleConfig | None:
        """Get style configuration by ID."""
        return self._registry.get(style_id.lower())

    def list_styles(self) -> list[str]:
        """List all available style IDs."""
        return list(self._registry.keys())

    def format_prompt(self, base_prompt: str, style_id: str | None = None) -> str:
        """
        Inject the style's trigger token and material/lighting descriptors into the prompt.
        """
        if not style_id:
            return base_prompt

        style = self.get_style(style_id)
        if not style:
            logger.warning(f"Requested style '{style_id}' not found in registry. Using base prompt.")
            return base_prompt

        clean_base = base_prompt.rstrip(". ")
        enhanced_prompt = (
            f"{style.trigger_token}, {clean_base}, {style.default_prompt_suffix}, "
            f"8k resolution, photorealistic interior architectural photograph, interior design magazine award winner"
        )
        return enhanced_prompt

    def enforce_scale_cap(self, requested_scale: float, style_id: str | None = None) -> float:
        """
        Clamp requested LoRA scale to safety bounds [0.0, 0.75].
        """
        if style_id:
            cfg = self.get_style(style_id)
            if cfg and requested_scale is None:
                return cfg.recommended_scale

        scale = requested_scale if requested_scale is not None else RECOMMENDED_DEFAULT_SCALE
        if scale > MAX_ALLOWED_LORA_SCALE:
            logger.warning(
                f"Requested LoRA scale {scale:.2f} exceeds geometric fidelity cap ({MAX_ALLOWED_LORA_SCALE}). "
                f"Clamping to {MAX_ALLOWED_LORA_SCALE} to prevent ControlNet hallucination."
            )
            return MAX_ALLOWED_LORA_SCALE
        return max(0.0, float(scale))
