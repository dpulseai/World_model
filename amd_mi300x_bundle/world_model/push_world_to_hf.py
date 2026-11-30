"""
amd_mi300x_bundle.world_model.push_world_to_hf
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Uploads the Full-Apartment World Model pipeline, MI300X benchmarks,
and Viewfinder-compatible world bundle to Hugging Face Hub.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from huggingface_hub import HfApi


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--token", required=True)
    parser.add_argument("--repo-id", default="vedantjadhav701/interior-layout-qwen2.5-7b-mi300x")
    args = parser.parse_args()

    api = HfApi(token=args.token)
    files = [
        ("data/world_benchmark_report.md", "benchmark_results/world_benchmark_report.md"),
        ("data/world_benchmark_results.json", "benchmark_results/world_benchmark_results.json"),
        ("data/apartment_world_mi300x.zip", "demo/apartment_world_mi300x.zip"),
        ("amd_mi300x_bundle/world_model/run_world_mi300x.py", "world_model/run_world_mi300x.py"),
        ("amd_mi300x_bundle/world_model/benchmark_world_mi300x.py", "world_model/benchmark_world_mi300x.py"),
        ("pipelines/world_model/plan_to_world.py", "world_model/plan_to_world.py"),
        ("pipelines/world_model/world_schema.py", "world_model/world_schema.py"),
        ("pipelines/world_model/exr_io.py", "world_model/exr_io.py"),
    ]
    for src, dst in files:
        if Path(src).exists():
            api.upload_file(
                path_or_fileobj=src,
                path_in_repo=dst,
                repo_id=args.repo_id,
                repo_type="model",
                commit_message=f"Publish World Model artifact: {dst}",
            )
            print(f"Uploaded: {dst}")
        else:
            print(f"Skipped (missing): {src}")


if __name__ == "__main__":
    main()
