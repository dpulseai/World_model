"""
pipelines.stage2_layout.train_qlora
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

4-bit QLoRA fine-tuning of Qwen2.5-7B-Instruct for interior layout
planning, using Unsloth + TRL SFTTrainer.

Usage
-----
    # Dry-run (verify on CPU / small GPU):
    python -m pipelines.stage2_layout.train_qlora \
        --data-dir data/stage2 --output-dir models/layout-qwen-qlora --dry-run

    # Full training on a 24GB GPU:
    python -m pipelines.stage2_layout.train_qlora \
        --data-dir data/stage2 --output-dir models/layout-qwen-qlora

    # Custom hyperparameters:
    python -m pipelines.stage2_layout.train_qlora \
        --data-dir data/stage2 --output-dir models/layout-qwen-qlora \
        --epochs 5 --lr 1e-4 --lora-r 64 --max-seq-len 8192
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
#  Defaults
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
DEFAULT_LORA_R = 32
DEFAULT_LORA_ALPHA = 64
DEFAULT_LR = 2e-4
DEFAULT_EPOCHS = 3
DEFAULT_MAX_SEQ_LEN = 4096
DEFAULT_BATCH_SIZE = 2
DEFAULT_GRAD_ACCUM = 4

# Dry-run overrides
DRY_RUN_MAX_SAMPLES = 10
DRY_RUN_MAX_STEPS = 2


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def _load_jsonl(path: Path) -> list[dict]:
    """Load a JSONL file into a list of dicts."""
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _format_chat(example: dict) -> dict:
    """
    Pass through the ChatML messages structure.
    Unsloth's FastLanguageModel + SFTTrainer handle ChatML natively
    when you set `dataset_text_field=None` and use the `messages` column.
    """
    return example


# ---------------------------------------------------------------------------
#  Training
# ---------------------------------------------------------------------------

def train(
    data_dir: str,
    output_dir: str,
    model_name: str = DEFAULT_MODEL,
    lora_r: int = DEFAULT_LORA_R,
    lora_alpha: int = DEFAULT_LORA_ALPHA,
    lr: float = DEFAULT_LR,
    epochs: int = DEFAULT_EPOCHS,
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
    batch_size: int = DEFAULT_BATCH_SIZE,
    grad_accum: int = DEFAULT_GRAD_ACCUM,
    dry_run: bool = False,
) -> None:
    """Run QLoRA fine-tuning."""

    # ── Lazy imports (heavy) ──────────────────────────────────────
    try:
        from unsloth import FastLanguageModel  # type: ignore[import-untyped]
    except ImportError:
        logger.error(
            "Unsloth is not installed. Run:\n"
            "  pip install unsloth\n"
            "Or see https://github.com/unslothai/unsloth"
        )
        sys.exit(1)

    try:
        from trl import SFTTrainer  # type: ignore[import-untyped]
        from transformers import TrainingArguments  # type: ignore[import-untyped]
        from datasets import Dataset  # type: ignore[import-untyped]
    except ImportError:
        logger.error("Install: pip install trl transformers datasets")
        sys.exit(1)

    data_path = Path(data_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────
    train_file = data_path / "train.jsonl"
    val_file = data_path / "val.jsonl"

    if not train_file.exists():
        logger.error(f"Training data not found: {train_file}")
        logger.info("Run dataset_prep.py first to generate JSONL files.")
        sys.exit(1)

    logger.info(f"Loading training data from {train_file}")
    train_data = _load_jsonl(train_file)
    val_data = _load_jsonl(val_file) if val_file.exists() else []

    if dry_run:
        train_data = train_data[:DRY_RUN_MAX_SAMPLES]
        val_data = val_data[:DRY_RUN_MAX_SAMPLES]
        epochs = 1
        logger.info(
            f"🧪 DRY RUN: {len(train_data)} train / {len(val_data)} val samples, "
            f"{DRY_RUN_MAX_STEPS} steps"
        )

    train_dataset = Dataset.from_list(train_data)
    val_dataset = Dataset.from_list(val_data) if val_data else None

    logger.info(
        f"Dataset loaded: {len(train_data)} train"
        + (f", {len(val_data)} val" if val_data else "")
    )

    # ── Load model + LoRA ─────────────────────────────────────────
    logger.info(f"Loading model: {model_name}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_len,
        dtype=None,  # auto-detect
        load_in_4bit=True,
    )

    logger.info(
        f"Applying LoRA: r={lora_r}, alpha={lora_alpha}, all linear projections"
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    # ── Training arguments ────────────────────────────────────────
    max_steps = DRY_RUN_MAX_STEPS if dry_run else -1

    training_args = TrainingArguments(
        output_dir=str(out_path),
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        bf16=True,
        fp16=False,
        logging_steps=1 if dry_run else 10,
        save_strategy="epoch",
        eval_strategy="epoch" if val_dataset else "no",
        save_total_limit=2,
        optim="adamw_8bit",
        seed=42,
        report_to="none" if dry_run else "tensorboard",
    )

    # ── SFTTrainer ────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        max_seq_length=max_seq_len,
    )

    # ── Train ─────────────────────────────────────────────────────
    logger.info("🚀 Starting training...")
    trainer.train()

    # ── Save ──────────────────────────────────────────────────────
    lora_path = out_path / "lora_adapter"
    logger.info(f"Saving LoRA adapter to {lora_path}")
    model.save_pretrained(str(lora_path))
    tokenizer.save_pretrained(str(lora_path))

    # Save training config for reproducibility
    config = {
        "model_name": model_name,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lr": lr,
        "epochs": epochs,
        "max_seq_len": max_seq_len,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "dry_run": dry_run,
        "train_samples": len(train_data),
        "val_samples": len(val_data),
    }
    with open(out_path / "training_config.json", "w") as f:
        json.dump(config, f, indent=2)

    logger.info("✅ Training complete.")
    if dry_run:
        logger.info(
            "Dry run finished successfully. Ready for full training on GPU."
        )


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="QLoRA fine-tune Qwen2.5-7B-Instruct for layout planning."
    )
    parser.add_argument(
        "--data-dir", type=str, default="data/stage2",
        help="Directory containing train.jsonl / val.jsonl.",
    )
    parser.add_argument(
        "--output-dir", type=str, default="models/layout-qwen-qlora",
        help="Output directory for LoRA adapter and checkpoints.",
    )
    parser.add_argument(
        "--model", type=str, default=DEFAULT_MODEL,
        help=f"Base model ID (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument("--lora-r", type=int, default=DEFAULT_LORA_R)
    parser.add_argument("--lora-alpha", type=int, default=DEFAULT_LORA_ALPHA)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM)
    parser.add_argument(
        "--dry-run", action="store_true",
        help=f"Quick test: {DRY_RUN_MAX_SAMPLES} samples, {DRY_RUN_MAX_STEPS} steps.",
    )
    parser.add_argument(
        "--log-level", type=str, default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    train(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name=args.model,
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
