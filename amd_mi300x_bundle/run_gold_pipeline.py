
"""
run_gold_pipeline.py
~~~~~~~~~~~~~~~~~~~~

Master script to run the complete Gold-Standard 3D Interior Layout Pipeline
on AMD Instinct MI300X (192GB VRAM, ROCm 10.2 / HIP 7.17):

1. Stage 2A: Preprocess & verify real 3D-FRONT + Infinigen scenes (Gold Standard).
2. Stage 2B: Fine-tune Qwen2.5-7B-Instruct in native bfloat16 LoRA (NO bitsandbytes).
3. Stage 2C: Run comparative benchmark against Base Qwen2.5-7B on held-out test rooms.
4. Stage 2D: Merge and unload LoRA adapter into standalone 15GB model.
5. Stage 2E: Push to private Hugging Face repo (vedantjadhav701/interior-layout-qwen2.5-7b-mi300x).

Usage:
  python3 run_gold_pipeline.py [--max-train 3000] [--epochs 3] [--push]
"""

from __future__ import annotations
import os

import argparse
import logging
import sys
from pathlib import Path

# Add bundle root to sys.path
_bundle_root = Path(__file__).resolve().parent
if str(_bundle_root) not in sys.path:
    sys.path.insert(0, str(_bundle_root))

from stage2_layout.dataset_prep import prepare_gold_dataset
from stage2_layout.train_mi300x import train_mi300x
from stage2_layout.benchmark import run_benchmark
from stage2_layout.publish_hf import merge_and_publish
from stage2_layout.push_to_hf import push_to_hub

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("GoldPipeline")


def main() -> None:
    parser = argparse.ArgumentParser(description="Master Gold-Standard Pipeline for MI300X")
    parser.add_argument("--all", action="store_true", help="Process ALL available real scenes (3D-FRONT 4,603 + Infinigen 11,141)")
    parser.add_argument("--max-train", type=int, default=2000, help="Max real training rooms to verify (default 2000, use --all for all)")
    parser.add_argument("--max-eval", type=int, default=100, help="Max val/test rooms to verify (default 100)")
    parser.add_argument("--source", type=str, choices=["all", "3dfront", "infinigen"], default="all")
    parser.add_argument("--commercial-only", action="store_true", help="Filter strictly to Infinigen BSD-3-Clause")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs (default 3)")
    parser.add_argument("--batch-size", type=int, default=4, help="Per-device train batch size (default 4)")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (default 4)")
    parser.add_argument("--data-dir", type=str, default="data/stage2_gold")
    parser.add_argument("--adapter-dir", type=str, default="models/layout-qwen-gold-mi300x")
    parser.add_argument("--merged-dir", type=str, default="models/layout-qwen-gold-merged")
    parser.add_argument("--benchmark-dir", type=str, default="benchmark_results_gold")
    parser.add_argument("--repo-id", type=str, default="vedantjadhav701/interior-layout-qwen2.5-7b-mi300x")
    parser.add_argument("--token", type=str, default=os.environ.get("HF_TOKEN", ""))
    parser.add_argument("--push", action="store_true", help="Push to Hugging Face automatically upon completion")
    args = parser.parse_args()

    max_train = None if (args.all or args.max_train <= 0) else args.max_train
    max_eval = None if (args.all or args.max_eval <= 0) else args.max_eval

    logger.info("=" * 80)
    logger.info("🚀 STARTING GOLD-STANDARD 3D INTERIOR LAYOUT PIPELINE (AMD MI300X)")
    logger.info(f"Target Architecture: Qwen/Qwen2.5-7B-Instruct (bfloat16 LoRA)")
    logger.info(f"Dataset Source:      {args.source.upper()} (3D-FRONT & Infinigen)")
    logger.info(f"Max Train Samples:   {'ALL AVAILABLE' if max_train is None else max_train}")
    logger.info(f"Hugging Face Repo:   {args.repo_id}")
    logger.info("=" * 80)

    # ---------------------------------------------------------
    # STEP 1: Gold-Standard Dataset Preparation & Verification
    # ---------------------------------------------------------
    logger.info("\n[STEP 1/5] Ingesting and geometrically verifying real 3D scenes...")
    stats = prepare_gold_dataset(
        output_dir=args.data_dir,
        source=args.source,
        commercial_only=args.commercial_only,
        max_train_samples=max_train,
        max_eval_samples=max_eval or 150,
        hf_token=args.token,
    )
    logger.info(f"Dataset ready in {args.data_dir}: {stats}")

    # ---------------------------------------------------------
    # STEP 2: Native bfloat16 LoRA Fine-Tuning on MI300X
    # ---------------------------------------------------------
    logger.info("\n[STEP 2/5] Fine-tuning Qwen2.5-7B on AMD Instinct MI300X Matrix Cores...")
    train_mi300x(
        data_dir=args.data_dir,
        output_dir=args.adapter_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=2e-4,
    )
    logger.info(f"LoRA adapter saved in {args.adapter_dir}")

    # ---------------------------------------------------------
    # STEP 3: Rigorous Comparative Benchmark
    # ---------------------------------------------------------
    logger.info("\n[STEP 3/5] Running comparative benchmark (Base Qwen2.5-7B vs Fine-Tuned)...")
    test_file = str(Path(args.data_dir) / "test.jsonl")
    run_benchmark(
        test_file=test_file,
        adapter_path=args.adapter_dir,
        output_dir=args.benchmark_dir,
        max_samples=min(25, args.max_eval),
    )

    # ---------------------------------------------------------
    # STEP 4: Standalone Model Fusion (merge_and_unload)
    # ---------------------------------------------------------
    logger.info("\n[STEP 4/5] Fusing adapter into standalone 15GB bfloat16 model weights...")
    merge_and_publish(
        base_model_name="Qwen/Qwen2.5-7B-Instruct",
        adapter_dir=args.adapter_dir,
        merged_output_dir=args.merged_dir,
    )

    # ---------------------------------------------------------
    # STEP 5: Push to Hugging Face
    # ---------------------------------------------------------
    if args.push:
        logger.info("\n[STEP 5/5] Pushing standalone model and benchmark artifacts to Hugging Face...")
        push_to_hub(
            repo_id=args.repo_id,
            token=args.token,
            model_dir=args.merged_dir,
            adapter_dir=args.adapter_dir,
            benchmark_dir=args.benchmark_dir,
            private=True,
        )
    else:
        logger.info("\n[STEP 5/5] Skipped automatic push. You can push anytime using:")
        logger.info(f"  python3 push_to_hf.py --model-dir {args.merged_dir} --repo-id {args.repo_id}")

    logger.info("\n🎉 GOLD-STANDARD PIPELINE COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
