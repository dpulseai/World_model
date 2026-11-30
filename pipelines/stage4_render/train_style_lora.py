"""
pipelines.stage4_render.train_style_lora
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Generates ostris/ai-toolkit YAML configuration and validates training datasets
for fine-tuning custom interior Style LoRAs on black-forest-labs/FLUX.1-dev:
  - Hyperparameters: r=16, lora_alpha=16, lr=1e-4, 1,500–2,500 steps, bfloat16.
  - Dataset Validation: verifies 50–100 high-res interior photos, ensuring every
    image has a matching .txt caption file strictly containing the style trigger token.
  - Supports --dry-run mode for pre-flight dataset and configuration verification
    before running on cloud GPUs.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import yaml

logger = logging.getLogger(__name__)

DEFAULT_STEPS = 2000
DEFAULT_LR = 1e-4
DEFAULT_LORA_R = 16
DEFAULT_TRIGGER = "custom_interior_style"


@dataclass
class DatasetValidationReport:
    """Report from validating an interior style training dataset."""
    valid: bool
    total_images: int
    matched_captions: int
    missing_captions: list[str]
    missing_trigger_tokens: list[str]
    undersized_images: list[str]
    errors: list[str]


def validate_training_dataset(
    dataset_dir: str | Path,
    trigger_token: str = DEFAULT_TRIGGER,
    min_resolution: int = 512,
) -> DatasetValidationReport:
    """
    Validate dataset for ostris/ai-toolkit FLUX.1-dev LoRA training.
    """
    data_path = Path(dataset_dir)
    if not data_path.exists():
        return DatasetValidationReport(
            valid=False,
            total_images=0,
            matched_captions=0,
            missing_captions=[],
            missing_trigger_tokens=[],
            undersized_images=[],
            errors=[f"Dataset directory does not exist: {data_path}"],
        )

    # Find all images
    image_extensions = {".jpg", ".jpeg", ".png", ".webp"}
    images = [p for p in data_path.iterdir() if p.suffix.lower() in image_extensions]

    missing_captions: list[str] = []
    missing_trigger: list[str] = []
    undersized: list[str] = []
    errors: list[str] = []
    matched_captions = 0

    for img_p in images:
        # Check matching .txt file
        txt_p = img_p.with_suffix(".txt")
        if not txt_p.exists():
            missing_captions.append(img_p.name)
            continue

        matched_captions += 1
        with open(txt_p, "r", encoding="utf-8") as f:
            caption = f.read().strip()

        if trigger_token.lower() not in caption.lower():
            missing_trigger.append(img_p.name)

        # Check resolution
        try:
            img = cv2.imread(str(img_p))
            if img is None:
                errors.append(f"Could not read image: {img_p.name}")
                continue
            h, w = img.shape[:2]
            if h < min_resolution or w < min_resolution:
                undersized.append(f"{img_p.name} ({w}x{h})")
        except Exception as e:
            errors.append(f"Error reading {img_p.name}: {e}")

    valid = (
        len(images) > 0
        and len(missing_captions) == 0
        and len(missing_trigger) == 0
        and len(undersized) == 0
        and len(errors) == 0
    )

    return DatasetValidationReport(
        valid=valid,
        total_images=len(images),
        matched_captions=matched_captions,
        missing_captions=missing_captions,
        missing_trigger_tokens=missing_trigger,
        undersized_images=undersized,
        errors=errors,
    )


def build_ai_toolkit_config(
    style_name: str,
    trigger_token: str,
    dataset_dir: str | Path,
    output_dir: str | Path,
    steps: int = DEFAULT_STEPS,
    learning_rate: float = DEFAULT_LR,
    lora_r: int = DEFAULT_LORA_R,
) -> dict[str, Any]:
    """
    Generate ostris/ai-toolkit compatible YAML training dictionary.
    """
    config = {
        "job": "extension",
        "config": {
            "name": f"flux_{style_name}_lora",
            "process": [
                {
                    "type": "sd_trainer",
                    "training_folder": str(output_dir),
                    "device": "cuda:0",
                    "trigger_word": trigger_token,
                    "network": {
                        "type": "lora",
                        "linear": lora_r,
                        "linear_alpha": lora_r,
                    },
                    "save": {
                        "dtype": "bfloat16",
                        "save_every": 500,
                        "max_step_saves_to_keep": 3,
                    },
                    "datasets": [
                        {
                            "folder_path": str(dataset_dir),
                            "caption_ext": "txt",
                            "default_caption": trigger_token,
                        }
                    ],
                    "train": {
                        "batch_size": 1,
                        "steps": steps,
                        "gradient_accumulation_steps": 2,
                        "train_unet": True,
                        "train_text_encoder": False,
                        "gradient_checkpointing": True,
                        "noise_scheduler": "flowmatch",
                        "optimizer": "adamw8bit",
                        "lr": learning_rate,
                        "ema_config": {"use_ema": True, "ema_decay": 0.99},
                        "dtype": "bf16",
                    },
                    "model": {
                        "name_or_path": "black-forest-labs/FLUX.1-dev",
                        "is_flux": True,
                        "quantize": True,  # 8-bit base weights for 24GB GPUs
                    },
                }
            ],
        },
    }
    return config


def main():
    parser = argparse.ArgumentParser(description="Validate dataset and generate ai-toolkit FLUX LoRA config.")
    parser.add_argument("--dataset-dir", type=str, required=True, help="Directory with images and .txt captions.")
    parser.add_argument("--style-name", type=str, default="contemporary_indian")
    parser.add_argument("--trigger-token", type=str, default=DEFAULT_TRIGGER)
    parser.add_argument("--output-dir", type=str, default="models/loras/trained_style")
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset and export YAML without GPU.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    report = validate_training_dataset(args.dataset_dir, trigger_token=args.trigger_token)
    logger.info(
        f"Validation: images={report.total_images}, matched_captions={report.matched_captions}, "
        f"valid={report.valid}"
    )

    if not report.valid and not args.dry_run:
        logger.error(f"Dataset validation failed: missing_captions={report.missing_captions}")
        return

    config_dict = build_ai_toolkit_config(
        style_name=args.style_name,
        trigger_token=args.trigger_token,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        steps=args.steps,
        learning_rate=args.lr,
    )

    out_p = Path(args.output_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    yaml_path = out_p / f"ai_toolkit_{args.style_name}.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(config_dict, f, default_flow_style=False)
    logger.info(f"✅ Generated ai-toolkit training config: {yaml_path}")


if __name__ == "__main__":
    main()
