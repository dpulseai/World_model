"""
backend.app.routers.styles
~~~~~~~~~~~~~~~~~~~~~~~~~~

Lists available multi-tenant interior Style LoRA models from Stage 4.
"""

from __future__ import annotations

from fastapi import APIRouter
from pipelines.stage4_render.lora_registry import StyleLoRARegistry

router = APIRouter(prefix="/api/v1/styles", tags=["styles"])
_registry = StyleLoRARegistry()


@router.get("")
def list_styles():
    """List all available Style LoRAs for photorealistic rendering."""
    styles = []
    for s_id in _registry.list_styles():
        cfg = _registry.get_style(s_id)
        if cfg:
            styles.append({
                "style_id": cfg.style_id,
                "name": cfg.style_id.replace("_", " ").title(),
                "trigger_token": cfg.trigger_token,
                "recommended_scale": cfg.recommended_scale,
                "description": cfg.default_prompt_suffix,
            })
    return {"styles": styles}
