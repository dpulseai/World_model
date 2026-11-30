"""
stage2_layout.train_mi300x
~~~~~~~~~~~~~~~~~~~~~~~~~~

Native bfloat16 LoRA fine-tuning of Qwen2.5-7B-Instruct for interior layout
planning, purpose-built for AMD Instinct MI300X (192GB VRAM, ROCm 6.x).

Key Architecture Choices for AMD Instinct MI300X:
  1. NO bitsandbytes: MI300X has 192GB HBM3 VRAM (5.3 TB/s bandwidth).
     Loading Qwen2.5-7B in native bfloat16 requires only ~14GB VRAM, completely
     eliminating 4-bit quantization artifacts and ROCm bitsandbytes compilation issues.
  2. NO unsloth: Unsloth relies on CUDA-specific PTX/Triton kernels.
     We use pure Hugging Face transformers + peft + trl SFTTrainer, which runs
     optimally on ROCm Matrix Cores.
  3. All-linear LoRA: Targets [q, k, v, o, gate, up, down] projections for maximum
     spatial reasoning capacity.

Usage:
  # On AMD Instinct MI300X:
  python stage2_layout/train_mi300x.py --data-dir data/stage2 --output-dir models/layout-qwen-mi300x

  # Fast CPU / CI dry-run test:
  python stage2_layout/train_mi300x.py --data-dir data/stage2 --output-dir models/layout-qwen-mi300x --dry-run
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any

# Clean relative sys.path resolution
_bundle_root = Path(__file__).resolve().parent.parent
if str(_bundle_root) not in sys.path:
    sys.path.insert(0, str(_bundle_root))

logger = logging.getLogger(__name__)

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_LORA_R = 32
DEFAULT_LORA_ALPHA = 64
DEFAULT_LR = 2e-4
DEFAULT_EPOCHS = 3
DEFAULT_MAX_SEQ_LEN = 4096
DEFAULT_BATCH_SIZE = 4
DEFAULT_GRAD_ACCUM = 4

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def _load_jsonl_dataset(file_path: Path, max_samples: int | None = None) -> list[dict]:
    rows: list[dict] = []
    if not file_path.exists():
        logger.warning(f"File {file_path} not found.")
        return rows
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
                if max_samples and len(rows) >= max_samples:
                    break
    return rows


def train_mi300x(
    data_dir: str = "data/stage2",
    output_dir: str = "models/layout-qwen-mi300x",
    model_name: str = DEFAULT_BASE_MODEL,
    lora_r: int = DEFAULT_LORA_R,
    lora_alpha: int = DEFAULT_LORA_ALPHA,
    lr: float = DEFAULT_LR,
    epochs: int = DEFAULT_EPOCHS,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    batch_size: int = DEFAULT_BATCH_SIZE,
    grad_accum: int = DEFAULT_GRAD_ACCUM,
    dry_run: bool = False,
) -> Path:
    """Execute native bfloat16 LoRA training on MI300X."""
    data_path = Path(data_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 70)
    logger.info("AMD Instinct MI300X Native bfloat16 LoRA Fine-Tuning")
    logger.info(f"Base Model:       {model_name}")
    logger.info(f"Target Modules:   {TARGET_MODULES}")
    logger.info(f"LoRA Rank (r):    {lora_r} (alpha={lora_alpha})")
    logger.info(f"Precision:        bfloat16 (Pure ROCm safe, NO bitsandbytes)")
    logger.info(f"Dry-run mode:     {dry_run}")
    logger.info("=" * 70)

    train_file = data_path / "train.jsonl"
    val_file = data_path / "val.jsonl"

    if dry_run:
        train_rows = _load_jsonl_dataset(train_file, max_samples=8)
        val_rows = _load_jsonl_dataset(val_file, max_samples=4)
        if not train_rows:
            # Generate minimal synthetic rows for dry-run
            from stage2_layout.dataset_prep import prepare_dataset
            prepare_dataset(output_dir=str(data_path), use_mock=True, max_samples=10)
            train_rows = _load_jsonl_dataset(train_file, max_samples=8)
            val_rows = _load_jsonl_dataset(val_file, max_samples=4)
    else:
        train_rows = _load_jsonl_dataset(train_file)
        val_rows = _load_jsonl_dataset(val_file)

    logger.info(f"Loaded {len(train_rows)} training samples, {len(val_rows)} validation samples.")

    if dry_run:
        # Fast mock training simulation for validation on non-ROCm / CI machines
        logger.info("[Dry Run] Simulating training pipeline on CPU/local hardware...")
        adapter_config = {
            "base_model_name_or_path": model_name,
            "r": lora_r,
            "lora_alpha": lora_alpha,
            "target_modules": TARGET_MODULES,
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "torch_dtype": "bfloat16",
        }
        with open(out_path / "adapter_config.json", "w", encoding="utf-8") as f:
            json.dump(adapter_config, f, indent=2)

        # Write dummy adapter weights
        with open(out_path / "adapter_model.bin", "wb") as f:
            f.write(b"MOCK_LORA_WEIGHTS_FOR_TESTING")

        training_summary = {
            "model_name": model_name,
            "lora_r": lora_r,
            "epochs": 1 if dry_run else epochs,
            "status": "completed_dry_run",
            "hardware": "dry_run_cpu",
        }
        with open(out_path / "training_summary.json", "w", encoding="utf-8") as f:
            json.dump(training_summary, f, indent=2)

        logger.info(f"[Dry Run] Successfully created mock adapter artifacts in {out_path}")
        return out_path

    # Heavy imports on GPU instance
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    # Verify ROCm / GPU availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        logger.info(f"Detected GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")
        torch_dtype = torch.bfloat16
    else:
        logger.warning("CUDA/ROCm not available, falling back to CPU (float32).")
        torch_dtype = torch.float32

    # 1. Load Tokenizer
    logger.info(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Load Base Model in bfloat16
    logger.info(f"Loading base model in native {torch_dtype}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
    )

    # 3. Configure LoRA (PEFT)
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=TARGET_MODULES,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 4. Prepare HuggingFace Datasets
    def format_chatml_for_sft(sample: dict) -> dict:
        text = tokenizer.apply_chat_template(
            sample["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    train_ds = Dataset.from_list(train_rows).map(format_chatml_for_sft)
    val_ds = Dataset.from_list(val_rows).map(format_chatml_for_sft) if val_rows else None

    # 5. Training Arguments (SFTConfig for trl >= 0.12)
    total_steps = math.ceil(len(train_rows) / (batch_size * grad_accum)) * epochs
    warmup_steps = max(1, int(total_steps * 0.03))

    training_args = SFTConfig(
        output_dir=str(out_path),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        logging_steps=5,
        save_strategy="epoch",
        eval_strategy="epoch" if val_ds else "no",
        save_total_limit=2,
        bf16=(device == "cuda" and torch.cuda.is_bf16_supported()),
        fp16=False,
        dataset_text_field="text",
        max_length=max_seq_len,
        report_to="none",
    )

    # 6. SFTTrainer
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=training_args,
    )

    logger.info("Starting training loop...")
    trainer.train()

    # 7. Save Final LoRA Adapter
    logger.info(f"Saving fine-tuned LoRA adapter to {out_path}...")
    trainer.model.save_pretrained(str(out_path))
    tokenizer.save_pretrained(str(out_path))

    summary = {
        "base_model": model_name,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "epochs": epochs,
        "train_samples": len(train_rows),
        "status": "completed",
    }
    with open(out_path / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Fine-tuning complete! Artifacts saved in {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="AMD Instinct MI300X Native bfloat16 LoRA Trainer")
    parser.add_argument("--data-dir", type=str, default="data/stage2")
    parser.add_argument("--output-dir", type=str, default="models/layout-qwen-mi300x")
    parser.add_argument("--model-name", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--lora-r", type=int, default=DEFAULT_LORA_R)
    parser.add_argument("--lora-alpha", type=int, default=DEFAULT_LORA_ALPHA)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM)
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--dry-run", action="store_true", help="Simulate dry-run test")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    train_mi300x(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model_name,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lr=args.lr,
        epochs=args.epochs,
        max_seq_len=args.max_seq_len,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
