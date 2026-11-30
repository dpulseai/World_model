"""
pipelines.stage2_layout.dataset_prep
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Download and preprocess the Metaverse-AI-Lab/M3DLayout dataset from
Hugging Face, convert to our RoomShell + SceneGraph Pydantic schemas,
run the geometry verifier on each sample, drop failures, and export
ChatML JSONL files for Qwen2.5-7B-Instruct QLoRA fine-tuning.

Usage
-----
    # Prototyping (all sources):
    python -m pipelines.stage2_layout.dataset_prep --output-dir data/stage2

    # Production (Infinigen BSD-3-Clause only):
    python -m pipelines.stage2_layout.dataset_prep --output-dir data/stage2 --commercial-only

    # Quick test:
    python -m pipelines.stage2_layout.dataset_prep --output-dir data/stage2 --max-samples 50
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import uuid
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
#  Lazy imports — heavy deps only when actually running
# ---------------------------------------------------------------------------

def _import_datasets():
    """Lazy-import HuggingFace datasets."""
    try:
        from datasets import load_dataset  # type: ignore[import-untyped]
        return load_dataset
    except ImportError:
        logger.error(
            "Install 'datasets' package: pip install datasets"
        )
        sys.exit(1)


# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------

HF_DATASET_ID = "Metaverse-AI-Lab/M3DLayout"
INFINIGEN_TAG = "infinigen"
# Default ceiling height when the dataset doesn't specify one
DEFAULT_CEILING_HEIGHT_M = 2.8

SYSTEM_PROMPT = (
    "You are an expert interior designer AI. Given a room shell (walls, floor "
    "polygon, openings) and a customer brief, output a JSON array of furniture "
    "placements. Each item has: category, style_tags, x, y, z, width, depth, "
    "height, yaw_deg. All dimensions are in metres. Ensure:\n"
    "- Zero bounding-box collisions between furniture.\n"
    "- ≥0.75m walkway clearance around beds and dining tables.\n"
    "- No overlap with door swing arcs or window zones.\n"
    "- Wall-anchored items (wardrobes, TV units, bookshelves, dressers) are "
    "flush against a wall with their back face aligned to the wall normal.\n"
    "- No furniture exceeds the ceiling height.\n"
    "Output ONLY the JSON array, no commentary."
)


# ---------------------------------------------------------------------------
#  Schema conversion helpers
# ---------------------------------------------------------------------------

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


def _category_from_str(raw: str) -> FurnitureCategory:
    """Best-effort map from dataset category string → our enum."""
    mapping: dict[str, FurnitureCategory] = {
        "bed": FurnitureCategory.BED,
        "wardrobe": FurnitureCategory.WARDROBE,
        "closet": FurnitureCategory.WARDROBE,
        "cabinet": FurnitureCategory.WARDROBE,
        "nightstand": FurnitureCategory.NIGHTSTAND,
        "night_stand": FurnitureCategory.NIGHTSTAND,
        "desk": FurnitureCategory.DESK,
        "chair": FurnitureCategory.CHAIR,
        "office_chair": FurnitureCategory.CHAIR,
        "dining_table": FurnitureCategory.DINING_TABLE,
        "table": FurnitureCategory.DINING_TABLE,
        "dining_chair": FurnitureCategory.DINING_CHAIR,
        "sofa": FurnitureCategory.SOFA,
        "couch": FurnitureCategory.SOFA,
        "coffee_table": FurnitureCategory.COFFEE_TABLE,
        "tv_unit": FurnitureCategory.TV_UNIT,
        "tv_stand": FurnitureCategory.TV_UNIT,
        "bookshelf": FurnitureCategory.BOOKSHELF,
        "shelf": FurnitureCategory.BOOKSHELF,
        "dresser": FurnitureCategory.DRESSER,
        "rug": FurnitureCategory.RUG,
        "carpet": FurnitureCategory.RUG,
        "floor_lamp": FurnitureCategory.FLOOR_LAMP,
        "lamp": FurnitureCategory.FLOOR_LAMP,
        "side_table": FurnitureCategory.SIDE_TABLE,
        "end_table": FurnitureCategory.SIDE_TABLE,
    }
    key = raw.lower().strip().replace(" ", "_")
    return mapping.get(key, FurnitureCategory.OTHER)


def _parse_room(sample: dict[str, Any]) -> RoomShell | None:
    """Convert one dataset sample into a RoomShell. Returns None on error."""
    try:
        # M3DLayout stores floor polygon as list of [x, z] pairs
        floor_raw = sample.get("floor_polygon") or sample.get("floor_vertices", [])
        if not floor_raw or len(floor_raw) < 3:
            return None

        floor_polygon_xz = [(float(p[0]), float(p[1])) for p in floor_raw]
        ceiling_h = float(sample.get("ceiling_height", DEFAULT_CEILING_HEIGHT_M))

        # Build wall segments from floor edges
        walls: list[WallSegment] = []
        coords = list(floor_polygon_xz)
        if coords[0] != coords[-1]:
            coords.append(coords[0])
        import math
        for i in range(len(coords) - 1):
            ax, az = coords[i]
            bx, bz = coords[i + 1]
            dx, dz = bx - ax, bz - az
            length = math.hypot(dx, dz)
            if length < 1e-6:
                continue
            # Inward normal (CCW winding): rotate edge 90° CW → (dz, −dx) normalized
            nx, nz = dz / length, -dx / length
            walls.append(WallSegment(
                vertices_xz=[(ax, az), (bx, bz)],
                height=ceiling_h,
                normal_xz=(nx, nz),
            ))

        # Parse openings
        openings: list[Opening] = []
        for op_raw in sample.get("openings", []):
            kind_str = op_raw.get("type", "door").lower()
            kind = OpeningKind.DOOR if "door" in kind_str else OpeningKind.WINDOW
            center = op_raw.get("center", [0, 0, 0])
            openings.append(Opening(
                kind=kind,
                wall_index=int(op_raw.get("wall_index", 0)),
                center=Vec3(x=float(center[0]), y=float(center[1]), z=float(center[2])),
                width=float(op_raw.get("width", 0.9)),
                height=float(op_raw.get("height", 2.1)),
                swing_arc_xz=op_raw.get("swing_arc_xz"),
            ))

        return RoomShell(
            room_id=str(sample.get("id", uuid.uuid4().hex[:12])),
            floor_polygon_xz=floor_polygon_xz,
            ceiling_height=ceiling_h,
            walls=walls,
            openings=openings,
        )
    except Exception as e:
        logger.debug(f"Failed to parse room: {e}")
        return None


def _parse_furniture(sample: dict[str, Any]) -> list[FurnitureItem]:
    """Extract furniture list from one dataset sample."""
    items: list[FurnitureItem] = []
    for obj in sample.get("objects", sample.get("furniture", [])):
        try:
            cat = _category_from_str(str(obj.get("category", "other")))
            yaw = float(obj.get("yaw_deg", obj.get("rotation", 0.0))) % 360
            items.append(FurnitureItem(
                category=cat,
                style_tags=obj.get("style_tags", []),
                x=float(obj["x"]),
                y=float(obj.get("y", 0.0)),
                z=float(obj["z"]),
                width=float(obj["width"]),
                depth=float(obj["depth"]),
                height=float(obj["height"]),
                yaw_deg=yaw,
            ))
        except (KeyError, ValueError, TypeError) as e:
            logger.debug(f"Skipping malformed furniture object: {e}")
    return items


# ---------------------------------------------------------------------------
#  ChatML formatting
# ---------------------------------------------------------------------------

def _to_chatml(room: RoomShell, furniture: list[FurnitureItem]) -> dict[str, Any]:
    """
    Format one sample as a ChatML training row for Qwen2.5-7B-Instruct.

    Structure:
        {"messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": <room_shell_json + brief>},
            {"role": "assistant", "content": <furniture_json>},
        ]}
    """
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
                "content": (
                    "Room shell:\n```json\n"
                    + json.dumps(room_dict, indent=2)
                    + "\n```\nDesign brief: Furnish this room in a modern, functional style."
                ),
            },
            {
                "role": "assistant",
                "content": json.dumps(furniture_list, indent=2),
            },
        ]
    }


# ---------------------------------------------------------------------------
#  Main pipeline
# ---------------------------------------------------------------------------

def prepare_dataset(
    output_dir: str,
    commercial_only: bool = False,
    max_samples: int | None = None,
) -> dict[str, int]:
    """
    Download, verify, and export the dataset.

    Returns a dict of counts: {split: {"total", "passed", "dropped"}}.
    """
    from pipelines.stage2_layout.geometry_verifier import verify_scene

    load_dataset = _import_datasets()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading {HF_DATASET_ID} from Hugging Face...")

    try:
        ds = load_dataset(HF_DATASET_ID, trust_remote_code=True)
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        logger.info("Falling back to loading from local JSON files if available...")
        # Fallback: look for local JSON files
        ds = _load_local_fallback(output_path)
        if ds is None:
            raise

    stats: dict[str, dict[str, int]] = {}

    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            # Try alternate naming
            alt = {"validation": "val", "test": "test"}.get(split_name, split_name)
            if alt not in ds:
                logger.warning(f"Split '{split_name}' not found, skipping.")
                continue
            split_name = alt

        split_data = ds[split_name]
        outfile = output_path / f"{split_name.replace('validation', 'val')}.jsonl"

        total = 0
        passed = 0
        dropped = 0

        with open(outfile, "w", encoding="utf-8") as fout:
            for sample in split_data:
                if max_samples and total >= max_samples:
                    break
                total += 1

                # Commercial filter: only keep Infinigen-sourced samples
                if commercial_only:
                    source = str(sample.get("source", "")).lower()
                    if INFINIGEN_TAG not in source:
                        dropped += 1
                        continue

                room = _parse_room(sample)
                if room is None:
                    dropped += 1
                    continue

                furniture = _parse_furniture(sample)
                if not furniture:
                    dropped += 1
                    continue

                # Run geometry verifier
                scene = SceneGraph(room=room, furniture=furniture)
                result = verify_scene(scene)
                if not result.passed:
                    logger.debug(
                        f"Dropping sample {sample.get('id', '?')}: "
                        f"{result.summary()}"
                    )
                    dropped += 1
                    continue

                # Export as ChatML JSONL
                chatml_row = _to_chatml(room, furniture)
                fout.write(json.dumps(chatml_row, ensure_ascii=False) + "\n")
                passed += 1

        stats[split_name] = {"total": total, "passed": passed, "dropped": dropped}
        logger.info(
            f"[{split_name}] total={total}  passed={passed}  dropped={dropped} → {outfile}"
        )

    # Write stats
    stats_file = output_path / "prep_stats.json"
    with open(stats_file, "w") as f:
        json.dump(stats, f, indent=2)
    logger.info(f"Stats saved to {stats_file}")

    return stats


def _load_local_fallback(output_path: Path) -> dict | None:
    """Try loading from local JSON files as a fallback."""
    local_dir = output_path / "raw"
    if not local_dir.exists():
        return None
    result = {}
    for split in ["train", "val", "test"]:
        fp = local_dir / f"{split}.json"
        if fp.exists():
            with open(fp) as f:
                result[split] = json.load(f)
    return result if result else None


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare M3DLayout dataset for QLoRA training."
    )
    parser.add_argument(
        "--output-dir", type=str, default="data/stage2",
        help="Output directory for JSONL files.",
    )
    parser.add_argument(
        "--commercial-only", action="store_true",
        help="Filter to Infinigen (BSD-3-Clause) subset only.",
    )
    parser.add_argument(
        "--max-samples", type=int, default=None,
        help="Limit number of samples per split (for debugging).",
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

    prepare_dataset(
        output_dir=args.output_dir,
        commercial_only=args.commercial_only,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
