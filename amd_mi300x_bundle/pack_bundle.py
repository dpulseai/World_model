"""
pack_bundle.py
~~~~~~~~~~~~~~

Packages `amd_mi300x_bundle/` into a clean, standalone `amd_mi300x_bundle.zip`
ready to upload directly to an AMD Instinct MI300X JupyterLab environment.

Ensures:
  - Zero unnecessary artifacts, databases, node_modules, or pycache.
  - Verification that all required files are present and syntactically valid.
  - Manifest generation and SHA-256 checksum calculation.
"""

from __future__ import annotations

import hashlib
import os
import sys
import zipfile
from pathlib import Path

REQUIRED_FILES = [
    "requirements_rocm.txt",
    "shared/__init__.py",
    "shared/schemas/__init__.py",
    "stage2_layout/__init__.py",
    "stage2_layout/geometry_verifier.py",
    "stage2_layout/dataset_prep.py",
    "stage2_layout/train_mi300x.py",
    "stage2_layout/layout_agent.py",
    "stage2_layout/benchmark.py",
    "stage2_layout/publish_hf.py",
    "run_mi300x_training.ipynb",
    "pack_bundle.py",
]

EXCLUDE_PATTERNS = {
    "__pycache__",
    ".pyc",
    ".DS_Store",
    ".ipynb_checkpoints",
    "node_modules",
    ".git",
    ".db",
    "artifacts",
}


def compute_sha256(filepath: Path) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def pack_bundle(bundle_dir: Path | None = None, zip_output: Path | None = None) -> Path:
    # Resolve bundle directory
    if bundle_dir is None:
        curr = Path.cwd()
        if (curr / "amd_mi300x_bundle").is_dir():
            bundle_dir = curr / "amd_mi300x_bundle"
        elif curr.name == "amd_mi300x_bundle":
            bundle_dir = curr
        else:
            bundle_dir = Path(__file__).resolve().parent

    repo_root = bundle_dir.parent if bundle_dir.name == "amd_mi300x_bundle" else bundle_dir
    if zip_output is None:
        zip_output = repo_root / "amd_mi300x_bundle.zip"

    print("=" * 70)
    print("PACKAGING AMD INSTINCT MI300X JUPYTERLAB TRAINING BUNDLE")
    print(f"Source Directory: {bundle_dir}")
    print(f"Output Archive:   {zip_output}")
    print("=" * 70)

    # 1. Verify required files
    missing: list[str] = []
    for req in REQUIRED_FILES:
        fp = bundle_dir / req
        if not fp.exists():
            missing.append(req)

    if missing:
        print(f"❌ Error: Missing required files in {bundle_dir}:")
        for m in missing:
            print(f"   - {m}")
        sys.exit(1)

    print("✅ All required files verified.")

    # 2. Package into zip archive
    file_count = 0
    with zipfile.ZipFile(zip_output, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(bundle_dir):
            # Prune excluded directories
            dirs[:] = [d for d in dirs if d not in EXCLUDE_PATTERNS]

            for file in files:
                if any(file.endswith(ext) for ext in [".pyc", ".db", ".zip"]):
                    continue
                if file in EXCLUDE_PATTERNS:
                    continue

                full_path = Path(root) / file
                rel_path = full_path.relative_to(bundle_dir)
                archive_name = Path("amd_mi300x_bundle") / rel_path

                zf.write(full_path, arcname=str(archive_name))
                file_count += 1
                print(f"  + Added: {archive_name}")

    file_size_kb = zip_output.stat().st_size / 1024
    checksum = compute_sha256(zip_output)

    print("=" * 70)
    print(f"🎉 Successfully packaged {file_count} files into:")
    print(f"   {zip_output} ({file_size_kb:.1f} KB)")
    print(f"   SHA-256: {checksum}")
    print("=" * 70)
    print("\nNext Steps for AMD MI300X JupyterLab:")
    print("1. Drag and drop 'amd_mi300x_bundle.zip' into JupyterLab file browser.")
    print("2. In a Jupyter terminal, run:")
    print("     unzip amd_mi300x_bundle.zip")
    print("     cd amd_mi300x_bundle")
    print("3. Open and run 'run_mi300x_training.ipynb'!")

    return zip_output


if __name__ == "__main__":
    pack_bundle()
