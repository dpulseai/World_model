"""
render_flat_mi300x.py
~~~~~~~~~~~~~~~~~~~~~
Stage 4 Photorealistic Neural Render Engine running on AMD Instinct MI300X (192GB VRAM).
Generates magazine-grade architectural interior renders for the 2BHK flat.
"""

import logging
import torch
from pathlib import Path
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def generate_renders():
    from diffusers import AutoPipelineForText2Image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using compute device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    model_id = "stabilityai/sdxl-turbo"
    logger.info(f"Loading photorealistic diffusion pipeline: {model_id} in bfloat16...")

    pipe = AutoPipelineForText2Image.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        variant="fp16",
    )
    pipe.to(device)

    out_dir = Path("data/renders")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Master Bedroom Render
    logger.info("Generating Master Bedroom photorealistic render...")
    prompt_mbr = (
        "Architectural photography, ultra-realistic luxury modern master bedroom interior, "
        "large king bed with tall upholstered linen headboard, folded white duvet and textured throw pillows, "
        "matching natural oak nightstands with brass handles and warm glowing lamps, "
        "sliding fluted oak wardrobe along the side wall, natural sunlight streaming through modern window "
        "casting soft volumetric shadows on herringbone oak hardwood parquet floor, "
        "clean Japandi aesthetic, 8k resolution, professional architectural digest interior photograph"
    )
    img_mbr = pipe(prompt=prompt_mbr, num_inference_steps=4, guidance_scale=0.0).images[0]
    mbr_path = out_dir / "master_bedroom_photorealistic.png"
    img_mbr.save(mbr_path)
    logger.info(f"Saved Master Bedroom render to {mbr_path}!")

    # 2. Living & Dining Render
    logger.info("Generating Living & Dining Room photorealistic render...")
    prompt_liv = (
        "Architectural photography, ultra-realistic open-concept living and dining room, "
        "contemporary cream boucle sectional sofa with plush cushions and soft throw blanket, "
        "minimalist natural oak coffee table, sleek low-profile media credenza, "
        "solid oak 6-seater dining table with Scandinavian chairs in background, "
        "floor-to-ceiling glass balcony doors with bright daylight filling the space, "
        "warm oak parquet flooring, soft ambient shadows, luxury modern penthouse interior, 8k resolution"
    )
    img_liv = pipe(prompt=prompt_liv, num_inference_steps=4, guidance_scale=0.0).images[0]
    liv_path = out_dir / "living_dining_photorealistic.png"
    img_liv.save(liv_path)
    logger.info(f"Saved Living & Dining render to {liv_path}!")

    logger.info("All photorealistic neural renders successfully generated!")

if __name__ == "__main__":
    generate_renders()
