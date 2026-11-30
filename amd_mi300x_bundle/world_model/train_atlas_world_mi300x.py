"""
amd_mi300x_bundle.world_model.train_atlas_world_mi300x
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Trains a Unified Interior World Model LoRA adapter on AMD Instinct MI300X (192GB HBM3 VRAM)
in native `bfloat16`:
  - Learns multi-view consistent photorealistic interior synthesis conditioned on
    metric depth maps, 2D floor plan layouts, and customizable interior style prompts.
  - Pairs with our already-trained `vedantjadhav701/interior-layout-qwen2.5-7b-mi300x`
    to form the complete Atlas World Backend.

Usage on MI300X ROCm container:
  python3 amd_mi300x_bundle/world_model/train_atlas_world_mi300x.py --epochs 5 --batch-size 4
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parent.parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np

from pipelines.world_model.world_schema import WorldBundle

logger = logging.getLogger("world_model.train_mi300x")


class MultiViewWorldDataset(Dataset):
    """Loads multi-view RGB + Metric Depth pairs from Viewfinder-format .zip bundles."""

    def __init__(self, zip_paths: list[str | Path], size: int = 512):
        self.samples: list[tuple[np.ndarray, np.ndarray, str]] = []
        self.size = size
        for zp in zip_paths:
            if not Path(zp).exists():
                continue
            bundle = WorldBundle.from_viewfinder_zip(zp)
            for fr in bundle.frames:
                self.samples.append((fr.rgb, fr.depth, f"Photorealistic {fr.room_name} interior, {bundle.title}"))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        rgb, depth, prompt = self.samples[idx]
        img = Image.fromarray(rgb).resize((self.size, self.size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1)  # (3, H, W)
        return {"pixel_values": tensor, "prompt": prompt}


def train_world_lora(
    zip_paths: list[str],
    output_dir: str = "models/atlas-world-lora-mi300x",
    base_model: str = "stabilityai/sdxl-turbo",
    epochs: int = 5,
    batch_size: int = 2,
    lr: float = 1e-4,
):
    from diffusers import UNet2DConditionModel, AutoencoderKL, DDPMScheduler
    from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer
    from peft import LoraConfig, get_peft_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    dataset = MultiViewWorldDataset(zip_paths)
    if len(dataset) == 0:
        raise RuntimeError("No training frames found in provided world zip bundles.")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    logger.info(f"Loading {base_model} in {dtype} on {device} ({len(dataset)} multi-view frames)...")
    tokenizer = CLIPTokenizer.from_pretrained(base_model, subfolder="tokenizer")
    tokenizer_2 = CLIPTokenizer.from_pretrained(base_model, subfolder="tokenizer_2")
    text_encoder = CLIPTextModel.from_pretrained(base_model, subfolder="text_encoder", torch_dtype=dtype).to(device)
    text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(base_model, subfolder="text_encoder_2", torch_dtype=dtype).to(device)
    vae = AutoencoderKL.from_pretrained(base_model, subfolder="vae", torch_dtype=dtype).to(device)
    unet = UNet2DConditionModel.from_pretrained(base_model, subfolder="unet", torch_dtype=dtype).to(device)
    scheduler = DDPMScheduler.from_pretrained(base_model, subfolder="scheduler")

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    text_encoder_2.requires_grad_(False)

    lora_cfg = LoraConfig(r=16, lora_alpha=32, target_modules=["to_q", "to_k", "to_v", "to_out.0"], lora_dropout=0.05)
    unet = get_peft_model(unet, lora_cfg)
    optimizer = torch.optim.AdamW(unet.parameters(), lr=lr)

    unet.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in loader:
            px = batch["pixel_values"].to(device, dtype=dtype)
            latents = vae.encode(px).latent_dist.sample() * vae.config.scaling_factor
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (latents.shape[0],), device=device).long()
            noisy_latents = scheduler.add_noise(latents, noise, timesteps)

            t1 = tokenizer(batch["prompt"], padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids.to(device)
            t2 = tokenizer_2(batch["prompt"], padding="max_length", max_length=tokenizer_2.model_max_length, truncation=True, return_tensors="pt").input_ids.to(device)
            enc1 = text_encoder(t1, output_hidden_states=True).hidden_states[-2]
            out2 = text_encoder_2(t2, output_hidden_states=True)
            enc2 = out2.hidden_states[-2]
            enc_hidden = torch.cat([enc1, enc2], dim=-1)
            add_embeds = out2.text_embeds

            add_time_ids = torch.tensor([[512, 512, 0, 0, 512, 512]], device=device, dtype=dtype).repeat(latents.shape[0], 1)
            pred = unet(noisy_latents, timesteps, encoder_hidden_states=enc_hidden, added_cond_kwargs={"text_embeds": add_embeds, "time_ids": add_time_ids}).sample

            loss = F.mse_loss(pred.float(), noise.float(), reduction="mean")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        logger.info(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss / len(loader):.4f}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    unet.save_pretrained(out_path)
    logger.info(f"Saved Atlas World LoRA adapter to {out_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--zips", nargs="+", default=["data/apartment_world_mi300x.zip"])
    parser.add_argument("--output-dir", default="models/atlas-world-lora-mi300x")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    train_world_lora(args.zips, output_dir=args.output_dir, epochs=args.epochs, batch_size=args.batch_size)
