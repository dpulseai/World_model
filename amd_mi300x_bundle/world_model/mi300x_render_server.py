"""
amd_mi300x_bundle.world_model.mi300x_render_server
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Atlas-Parity GPU World Microservice running on AMD Instinct MI300X (192GB HBM3 VRAM)
on port 30000:
  1. `/estimate_depth`: Depth-Anything-V2 metric/relative depth estimation
     for uploaded images, panoramas, and video frames.
  2. `/render`: ControlNet-Depth + SDXL-Turbo (+ trained `atlas-world-lora-mi300x`)
     structurally conditioned rendering, locking walls/furniture to exact 3D depth.
"""

from __future__ import annotations

import base64
import io
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import uvicorn
from diffusers import ControlNetModel, StableDiffusionXLControlNetImg2ImgPipeline
from fastapi import FastAPI
from PIL import Image
from pydantic import BaseModel
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mi300x.render_server")

app = FastAPI(title="MI300X Atlas-Parity World Render Server")

_pipe = None
_depth_proc = None
_depth_model = None


def get_pipeline():
    global _pipe
    if _pipe is None:
        logger.info("Loading ControlNet-Depth-SDXL-1.0 + SDXL-Turbo in bfloat16 on MI300X...")
        controlnet = ControlNetModel.from_pretrained(
            "diffusers/controlnet-depth-sdxl-1.0",
            torch_dtype=torch.bfloat16,
        )
        _pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            "stabilityai/sdxl-turbo",
            controlnet=controlnet,
            torch_dtype=torch.bfloat16,
        ).to("cuda")
        lora_dir = Path("models/atlas-world-lora-mi300x")
        if lora_dir.exists():
            try:
                _pipe.load_lora_weights(str(lora_dir))
                logger.info(f"Loaded trained LoRA weights from {lora_dir}")
            except Exception as e:
                logger.warning(f"Could not attach LoRA ({e}); running ControlNet + SDXL-Turbo.")
    return _pipe


def get_depth_model():
    global _depth_proc, _depth_model
    if _depth_model is None:
        model_id = "depth-anything/Depth-Anything-V2-Small-hf"
        logger.info(f"Loading {model_id} on MI300X...")
        _depth_proc = AutoImageProcessor.from_pretrained(model_id)
        _depth_model = AutoModelForDepthEstimation.from_pretrained(model_id).to("cuda").eval()
    return _depth_proc, _depth_model


class RenderRequest(BaseModel):
    image_b64: str
    depth_b64: Optional[str] = None
    prompt: str
    negative_prompt: Optional[str] = (
        "black void, dark window, hole, jagged edge, sawtooth, distorted furniture, "
        "warped perspective, blurry, watermark, text, cgi plastic"
    )
    strength: float = 0.62
    controlnet_scale: float = 0.65
    steps: int = 4
    seed: Optional[int] = 42


class DepthRequest(BaseModel):
    image_b64: str


@app.get("/health")
def health():
    return {
        "status": "ready",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "models": ["controlnet-depth-sdxl-1.0", "sdxl-turbo", "Depth-Anything-V2"],
    }


@app.post("/estimate_depth")
def estimate_depth(req: DepthRequest):
    proc, model = get_depth_model()
    raw = base64.b64decode(req.image_b64.split(",")[-1])
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = img.size

    inputs = proc(images=img, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = model(**inputs)
        pred = outputs.predicted_depth

    pred = torch.nn.functional.interpolate(
        pred.unsqueeze(1),
        size=(h, w),
        mode="bicubic",
        align_corners=False,
    ).squeeze().cpu().numpy()

    p_min, p_max = float(np.min(pred)), float(np.max(pred))
    norm = (pred - p_min) / (p_max - p_min + 1e-6)
    metric_depth = 7.5 - 6.2 * norm
    d_u16 = np.clip((metric_depth / 12.0) * 65535.0, 0, 65535).astype(np.uint16)
    buf = io.BytesIO()
    Image.fromarray(d_u16).save(buf, format="PNG")
    return {"depth_u16_b64": base64.b64encode(buf.getvalue()).decode("ascii")}


@app.post("/render")
def render_photoreal(req: RenderRequest):
    pipe = get_pipeline()
    raw = base64.b64decode(req.image_b64.split(",")[-1])
    init_img = Image.open(io.BytesIO(raw)).convert("RGB")
    orig_size = init_img.size
    proc_img = init_img.resize((768, 512), Image.BILINEAR)

    if req.depth_b64:
        d_raw = base64.b64decode(req.depth_b64.split(",")[-1])
        ctrl_img = Image.open(io.BytesIO(d_raw)).convert("RGB").resize((768, 512), Image.BILINEAR)
    else:
        ctrl_img = proc_img.convert("L").convert("RGB")

    generator = None
    if req.seed is not None and torch.cuda.is_available():
        generator = torch.Generator(device="cuda").manual_seed(int(req.seed))

    out = pipe(
        prompt=req.prompt,
        negative_prompt=req.negative_prompt or None,
        image=proc_img,
        control_image=ctrl_img,
        strength=req.strength,
        controlnet_conditioning_scale=req.controlnet_scale,
        num_inference_steps=req.steps,
        guidance_scale=0.0,
        generator=generator,
    ).images[0].resize(orig_size, Image.BILINEAR)

    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=92)
    return {"image_b64": base64.b64encode(buf.getvalue()).decode("ascii")}


if __name__ == "__main__":
    get_pipeline()
    get_depth_model()
    uvicorn.run(app, host="0.0.0.0", port=30000)
