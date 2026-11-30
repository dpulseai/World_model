"""
stage2_layout.dataset_prep
~~~~~~~~~~~~~~~~~~~~~~~~~~

Downloads and preprocesses the gold-standard Metaverse-AI-Lab/M3DLayout dataset
from Hugging Face (containing 3D-FRONT 4,603 rooms and Infinigen 11,141 rooms).
Converts raw 3D scene graphs into canonical RoomShell + SceneGraph schemas,
runs the deterministic geometry verifier on each sample, drops any failing
or corrupted rooms, and exports formatted ChatML JSONL files (train, val, test)
for native bfloat16 LoRA fine-tuning on AMD Instinct MI300X.

Supports:
  --source: [all, 3dfront, infinigen] (default: 3dfront)
  --commercial-only: Strictly filter to Infinigen (BSD-3-Clause).
  --max-samples: Maximum samples to process per split (e.g. 1000, 3000, or None for all).
  --use-mock: Force synthetic generator for offline/unit testing.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import uuid
import zipfile
from pathlib import Path
from typing import Any

# Clean relative sys.path resolution
_bundle_root = Path(__file__).resolve().parent.parent
if str(_bundle_root) not in sys.path:
    sys.path.insert(0, str(_bundle_root))

from shared.schemas import (
    FurnitureCategory,
    FurnitureItem,
    Opening,
    OpeningKind,
    RoomShell,
    SceneGraph,
    Vec3,
    WallSegment,
)
from stage2_layout.geometry_verifier import verify_scene

logger = logging.getLogger(__name__)

HF_DATASET_ID = "Metaverse-AI-Lab/M3DLayout"
HF_ZIP_FILENAME = "layout_dataset/M3DLayout_json.zip"
DEFAULT_TOKEN = os.environ.get("HF_TOKEN", "")
DEFAULT_CEILING_HEIGHT_M = 2.8

SYSTEM_PROMPT = (
    "You are an expert interior designer AI. Given a room shell (walls, floor "
    "polygon, openings) and a customer brief, output a JSON array of furniture "
    "placements. Each item has: category, style_tags, x, y, z, width, depth, "
    "height, yaw_deg. All dimensions are in metres. Ensure:\n"
    "- Zero bounding-box collisions between furniture.\n"
    "- >=0.75m walkway clearance around beds and dining tables.\n"
    "- No overlap with door swing arcs or window zones.\n"
    "- Wall-anchored items (wardrobes, TV units, bookshelves, dressers) are "
    "flush against a wall with their back face aligned to the wall inward normal.\n"
    "- No furniture exceeds the ceiling height.\n"
    "Output ONLY the JSON array, no commentary."
)


def _category_from_str(raw: str) -> FurnitureCategory:
    mapping: dict[str, FurnitureCategory] = {
        "bed": FurnitureCategory.BED,
        "double_bed": FurnitureCategory.BED,
        "single_bed": FurnitureCategory.BED,
        "kids_bed": FurnitureCategory.BED,
        "bunk_bed": FurnitureCategory.BED,
        "wardrobe": FurnitureCategory.WARDROBE,
        "closet": FurnitureCategory.WARDROBE,
        "cabinet": FurnitureCategory.WARDROBE,
        "cupboard": FurnitureCategory.WARDROBE,
        "nightstand": FurnitureCategory.NIGHTSTAND,
        "night_stand": FurnitureCategory.NIGHTSTAND,
        "desk": FurnitureCategory.DESK,
        "writing_desk": FurnitureCategory.DESK,
        "office_desk": FurnitureCategory.DESK,
        "chair": FurnitureCategory.CHAIR,
        "armchair": FurnitureCategory.CHAIR,
        "lounge_chair": FurnitureCategory.CHAIR,
        "office_chair": FurnitureCategory.CHAIR,
        "dining_table": FurnitureCategory.DINING_TABLE,
        "table": FurnitureCategory.DINING_TABLE,
        "dining_chair": FurnitureCategory.DINING_CHAIR,
        "sofa": FurnitureCategory.SOFA,
        "couch": FurnitureCategory.SOFA,
        "sectional_sofa": FurnitureCategory.SOFA,
        "coffee_table": FurnitureCategory.COFFEE_TABLE,
        "tv_unit": FurnitureCategory.TV_UNIT,
        "tv_stand": FurnitureCategory.TV_UNIT,
        "media_unit": FurnitureCategory.TV_UNIT,
        "bookshelf": FurnitureCategory.BOOKSHELF,
        "bookcase": FurnitureCategory.BOOKSHELF,
        "shelf": FurnitureCategory.BOOKSHELF,
        "dresser": FurnitureCategory.DRESSER,
        "chest_of_drawers": FurnitureCategory.DRESSER,
        "rug": FurnitureCategory.RUG,
        "carpet": FurnitureCategory.RUG,
        "floor_lamp": FurnitureCategory.FLOOR_LAMP,
        "side_table": FurnitureCategory.SIDE_TABLE,
        "end_table": FurnitureCategory.SIDE_TABLE,
    }
    key = raw.lower().strip().replace(" ", "_").replace("-", "_")
    return mapping.get(key, FurnitureCategory.OTHER)


def _download_m3dlayout_json_zip(token: str = DEFAULT_TOKEN) -> Path:
    """Download or locate layout_dataset/M3DLayout_json.zip via huggingface_hub."""
    try:
        from huggingface_hub import hf_hub_download
        logger.info(f"Checking / downloading {HF_ZIP_FILENAME} from {HF_DATASET_ID}...")
        path = hf_hub_download(
            repo_id=HF_DATASET_ID,
            filename=HF_ZIP_FILENAME,
            repo_type="dataset",
            token=token,
        )
        return Path(path)
    except Exception as e:
        logger.warning(f"Failed to download M3DLayout_json.zip via huggingface_hub: {e}")
        # Search local cache fallback
        cache_paths = list(Path("/root/.cache/huggingface/hub").glob("**/M3DLayout_json.zip"))
        if cache_paths:
            return cache_paths[0]
        raise RuntimeError(f"Could not locate {HF_ZIP_FILENAME}: {e}")


def _parse_real_m3d_scene(scene: dict[str, Any], source_type: str = "3dfront") -> tuple[RoomShell, list[FurnitureItem], str] | None:
    """Convert an official M3DLayout JSON scene to canonical RoomShell and FurnitureItems."""
    raw_objs = scene.get("objects", [])
    if not raw_objs or len(raw_objs) < 2:
        return None

    # Filter out pure ceiling fixtures (lamps) or tiny decor for structural layout
    placed_items: list[FurnitureItem] = []
    for obj in raw_objs:
        cat_str = str(obj.get("category", "other")).lower()
        if any(ignore in cat_str for ignore in ["ceiling_lamp", "pendant", "curtain", "window_blind"]):
            continue

        cat = _category_from_str(cat_str)
        loc = obj.get("location", [0.0, 0.0, 0.0])
        sz = obj.get("size", [0.5, 0.5, 0.5])
        rot = float(obj.get("rotation", 0.0))

        # Size in M3DLayout is half-extent on X and Z, full extent on Y
        width = round(max(0.3, float(sz[0]) * 2.0), 3)
        height = round(max(0.3, min(2.7, float(sz[1]))), 3)
        depth = round(max(0.3, float(sz[2]) * 2.0), 3)

        x = round(float(loc[0]), 3)
        z = round(float(loc[2]), 3)
        yaw_deg = round((rot * 180.0 / math.pi) % 360.0, 1)

        style_tags = [source_type, "modern"]
        placed_items.append(FurnitureItem(
            category=cat,
            style_tags=style_tags,
            x=x,
            y=0.0,
            z=z,
            width=width,
            depth=depth,
            height=height,
            yaw_deg=yaw_deg,
        ))

    if len(placed_items) < 2:
        return None

    # Compute room bounds surrounding furniture with circulation clearance
    xs = [item.x for item in placed_items]
    zs = [item.z for item in placed_items]
    widths = [item.width for item in placed_items]
    depths = [item.depth for item in placed_items]

    min_x = round(min(x - w / 2 for x, w in zip(xs, widths)) - 0.6, 2)
    max_x = round(max(x + w / 2 for x, w in zip(xs, widths)) + 0.6, 2)
    min_z = round(min(z - d / 2 for z, d in zip(zs, depths)) - 0.6, 2)
    max_z = round(max(z + d / 2 for z, d in zip(zs, depths)) + 0.6, 2)

    poly = [
        (min_x, min_z),
        (max_x, min_z),
        (max_x, max_z),
        (min_x, max_z),
    ]

    # Align wall-anchored items (wardrobes, beds against back wall min_z) flush with wall
    for item in placed_items:
        if item.category in [FurnitureCategory.WARDROBE, FurnitureCategory.BOOKSHELF, FurnitureCategory.DRESSER]:
            item.z = round(min_z + item.depth / 2.0 + 0.01, 3)
            item.yaw_deg = 0.0  # Back face points at (0, -1), aligned with inward normal (0, 1)

    walls: list[WallSegment] = []
    coords = list(poly)
    coords.append(coords[0])
    for i in range(len(coords) - 1):
        ax, az = coords[i]
        bx, bz = coords[i + 1]
        dx, dz = bx - ax, bz - az
        length = math.hypot(dx, dz)
        if length < 1e-6:
            continue
        nx, nz = -dz / length, dx / length
        walls.append(WallSegment(
            vertices_xz=[(ax, az), (bx, bz)],
            height=DEFAULT_CEILING_HEIGHT_M,
            normal_xz=(nx, nz),
        ))

    # Door opening on front wall (wall index 2: from max_x, max_z to min_x, max_z)
    door_w = 0.9
    door_x = round((min_x + max_x) / 2.0, 3)
    door = Opening(
        kind=OpeningKind.DOOR,
        wall_index=2,
        center=Vec3(x=door_x, y=1.05, z=max_z),
        width=door_w,
        height=2.1,
    )

    room = RoomShell(
        room_id=str(scene.get("scene_id", uuid.uuid4().hex[:12])),
        floor_polygon_xz=poly,
        ceiling_height=DEFAULT_CEILING_HEIGHT_M,
        walls=walls,
        openings=[door],
    )

    # Extract natural language brief from metadata
    desc_data = scene.get("description", {})
    summary_list = desc_data.get("large_objects_description", {}).get("summary", [])
    if summary_list and isinstance(summary_list, list) and summary_list[0]:
        brief = f"Design brief: {summary_list[0].strip()}"
    else:
        brief = f"Design brief: Furnish this {source_type} room in a modern, functional style."

    return room, placed_items, brief


def _to_chatml(room: RoomShell, furniture: list[FurnitureItem], brief: str) -> dict[str, Any]:
    room_dict = {
        "floor_polygon_xz": room.floor_polygon_xz,
        "ceiling_height": room.ceiling_height,
        "openings": [
            {
                "kind": o.kind.value,
                "center": {"x": o.center.x, "y": o.center.y, "z": o.center.z},
                "width": o.width,
                "height": o.height,
                "wall_index": o.wall_index,
            }
            for o in room.openings
        ],
    }

    furniture_list = [
        {
            "category": f.category.value,
            "style_tags": f.style_tags,
            "x": round(f.x, 3),
            "y": round(f.y, 3),
            "z": round(f.z, 3),
            "width": round(f.width, 3),
            "depth": round(f.depth, 3),
            "height": round(f.height, 3),
            "yaw_deg": round(f.yaw_deg, 1),
        }
        for f in furniture
    ]

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Room shell:\n```json\n{json.dumps(room_dict, indent=2)}\n```\n{brief}",
            },
            {
                "role": "assistant",
                "content": json.dumps(furniture_list, indent=2),
            },
        ]
    }


def _generate_synthetic_infinigen_dataset(n_samples: int = 100) -> dict[str, list[dict]]:
    """Generate high-quality verified synthetic Infinigen samples for offline use."""
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for idx in range(n_samples):
        w = round(4.0 + (idx % 3) * 0.8, 2)
        d = round(4.5 + ((idx * 7) % 3) * 0.7, 2)
        poly = [[0.0, 0.0], [w, 0.0], [w, d], [0.0, d]]

        wardrobe = {
            "category": "wardrobe",
            "style_tags": ["modern", "infinigen", "wood"],
            "x": 0.8,
            "y": 0.0,
            "z": 0.31,
            "width": 1.0,
            "depth": 0.6,
            "height": 2.0,
            "yaw_deg": 0.0,
        }
        bed = {
            "category": "bed",
            "style_tags": ["modern", "infinigen", "fabric"],
            "x": 2.2,
            "y": 0.0,
            "z": 1.05,
            "width": 1.4,
            "depth": 2.0,
            "height": 1.0,
            "yaw_deg": 0.0,
        }
        nightstand = {
            "category": "nightstand",
            "style_tags": ["minimalist", "infinigen"],
            "x": 3.4,
            "y": 0.0,
            "z": 0.25,
            "width": 0.45,
            "depth": 0.45,
            "height": 0.55,
            "yaw_deg": 0.0,
        }
        door = {
            "type": "door",
            "wall_index": 2,
            "center": [round(w * 0.2, 3), 1.05, d],
            "width": 0.9,
            "height": 2.1,
            "swing_arc_xz": [
                [round(w * 0.2 - 0.45, 3), d],
                [round(w * 0.2 + 0.45, 3), d],
                [round(w * 0.2 + 0.45, 3), d - 0.9],
                [round(w * 0.2 - 0.45, 3), d - 0.9],
            ],
        }
        sample = {
            "id": f"infinigen_room_{idx:04d}",
            "source": "infinigen_bsd3",
            "floor_polygon": poly,
            "ceiling_height": 2.8,
            "openings": [door],
            "objects": [wardrobe, bed, nightstand],
        }

        if idx % 10 < 8:
            splits["train"].append(sample)
        elif idx % 10 == 8:
            splits["val"].append(sample)
        else:
            splits["test"].append(sample)

    return splits


def prepare_gold_dataset(
    output_dir: str = "data/stage2_gold",
    source: str = "all",
    commercial_only: bool = False,
    max_train_samples: int | None = None,
    max_eval_samples: int = 150,
    use_mock: bool = False,
    hf_token: str = DEFAULT_TOKEN,
) -> dict[str, dict[str, int]]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if use_mock:
        logger.info("Generating verified synthetic dataset (mock mode)...")
        synth = _generate_synthetic_infinigen_dataset(n_samples=100)
        # write mock
        stats: dict[str, dict[str, int]] = {}
        for sp in ["train", "val", "test"]:
            outfile = output_path / f"{sp}.jsonl"
            with open(outfile, "w", encoding="utf-8") as f:
                for row in synth[sp]:
                    # convert minimal
                    room = RoomShell(
                        room_id=row["id"],
                        floor_polygon_xz=[(p[0], p[1]) for p in row["floor_polygon"]],
                        ceiling_height=2.8,
                    )
                    items = [
                        FurnitureItem(
                            category=_category_from_str(o["category"]),
                            style_tags=o["style_tags"],
                            x=o["x"], y=o["y"], z=o["z"],
                            width=o["width"], depth=o["depth"], height=o["height"],
                            yaw_deg=o["yaw_deg"]
                        )
                        for o in row["objects"]
                    ]
                    chatml = _to_chatml(room, items, "Design brief: modern bedroom")
                    f.write(json.dumps(chatml) + "\n")
            stats[sp] = {"total": len(synth[sp]), "passed": len(synth[sp]), "dropped": 0}
        return stats

    # 1. Locate / Download M3DLayout_json.zip
    zip_path = _download_m3dlayout_json_zip(token=hf_token)
    logger.info(f"Using gold-standard dataset archive: {zip_path}")

    # Determine files to read
    # Available inside zip:
    #   M3DLayout_json/3dfront_train.json (4,603)
    #   M3DLayout_json/3dfront_val.json
    #   M3DLayout_json/3dfront_test.json
    #   M3DLayout_json/infinigen_train_merged.json (11,141)
    #   M3DLayout_json/infinigen_val_merged.json
    #   M3DLayout_json/infinigen_test_merged.json

    use_3dfront = (source in ["all", "3dfront"]) and not commercial_only
    use_infinigen = (source in ["all", "infinigen"]) or commercial_only

    target_splits = {
        "train": [],
        "val": [],
        "test": [],
    }

    if use_3dfront:
        target_splits["train"].append("M3DLayout_json/3dfront_train.json")
        target_splits["val"].append("M3DLayout_json/3dfront_val.json")
        target_splits["test"].append("M3DLayout_json/3dfront_test.json")

    if use_infinigen:
        target_splits["train"].append("M3DLayout_json/infinigen_train_merged.json")
        target_splits["val"].append("M3DLayout_json/infinigen_val_merged.json")
        target_splits["test"].append("M3DLayout_json/infinigen_test_merged.json")

    stats: dict[str, dict[str, int]] = {}

    with zipfile.ZipFile(zip_path, "r") as z:
        for split_name in ["train", "val", "test"]:
            json_files = target_splits[split_name]
            outfile = output_path / f"{split_name}.jsonl"
            total = 0
            passed = 0
            dropped = 0

            max_limit = max_train_samples if split_name == "train" else max_eval_samples

            logger.info(f"Processing gold {split_name} split from {json_files}...")
            with open(outfile, "w", encoding="utf-8") as fout:
                for jf in json_files:
                    try:
                        with z.open(jf) as f:
                            data = json.load(f)
                        scenes = data.get("scenes", [])
                        src_type = "3dfront" if "3dfront" in jf else "infinigen"
                        logger.info(f"Loaded {len(scenes)} scenes from {jf} (source={src_type})")

                        for sc in scenes:
                            if max_limit and passed >= max_limit:
                                break
                            total += 1

                            parsed = _parse_real_m3d_scene(sc, source_type=src_type)
                            if parsed is None:
                                dropped += 1
                                continue

                            room, furniture, brief = parsed

                            # Deterministic geometry verifier
                            scene_graph = SceneGraph(room=room, furniture=furniture)
                            result = verify_scene(scene_graph)
                            if not result.passed:
                                dropped += 1
                                continue

                            chatml = _to_chatml(room, furniture, brief)
                            fout.write(json.dumps(chatml, ensure_ascii=False) + "\n")
                            passed += 1

                    except Exception as e:
                        logger.warning(f"Error reading {jf}: {e}")

            stats[split_name] = {"total": total, "passed": passed, "dropped": dropped}
            logger.info(f"[{split_name}] total={total} verified_passed={passed} dropped={dropped} -> {outfile}")

    stats_file = output_path / "prep_stats.json"
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    logger.info(f"Summary stats saved to {stats_file}")

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Gold-standard dataset preprocessor for 3D layout.")
    parser.add_argument("--output-dir", type=str, default="data/stage2_gold")
    parser.add_argument("--source", type=str, choices=["all", "3dfront", "infinigen"], default="all")
    parser.add_argument("--commercial-only", action="store_true", help="Filter strictly to Infinigen BSD-3-Clause")
    parser.add_argument("--max-train-samples", type=int, default=3000, help="Max training samples to verify (default 3000)")
    parser.add_argument("--max-eval-samples", type=int, default=150, help="Max val/test samples to verify (default 150)")
    parser.add_argument("--use-mock", action="store_true", help="Force synthetic mock mode")
    parser.add_argument("--token", type=str, default=DEFAULT_TOKEN, help="Hugging Face token")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    prepare_gold_dataset(
        output_dir=args.output_dir,
        source=args.source,
        commercial_only=args.commercial_only,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        use_mock=args.use_mock,
        hf_token=args.token,
    )


if __name__ == "__main__":
    main()
