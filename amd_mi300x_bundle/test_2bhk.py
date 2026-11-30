"""
test_2bhk.py
~~~~~~~~~~~~
Full apartment layout generation test for a sample 2BHK flat
using the fine-tuned merged Qwen2.5-7B model on AMD Instinct MI300X.
"""

import json
import logging
import sys
from pathlib import Path

# Add bundle root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shared.schemas import Opening, OpeningKind, RoomShell, Vec3
from stage2_layout.layout_agent import LayoutAgent, LocalTransformersBackend

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def main():
    logger.info("Initializing fine-tuned merged model from models/layout-qwen-gold-merged...")
    backend = LocalTransformersBackend(
        base_model_name="models/layout-qwen-gold-merged",
        adapter_path=None,
    )
    agent = LayoutAgent(backend=backend)

    # 1. Master Bedroom (4.8m x 4.0m = 19.2 m² ~ 206 sq ft)
    mbr_shell = RoomShell(
        floor_polygon_xz=[[0.0, 0.0], [4.8, 0.0], [4.8, 4.0], [0.0, 4.0]],
        ceiling_height=2.8,
        openings=[
            Opening(kind=OpeningKind.DOOR, wall_index=0, center=Vec3(x=0.9, y=1.05, z=0.0), width=0.9, height=2.1),
            Opening(kind=OpeningKind.WINDOW, wall_index=2, center=Vec3(x=2.4, y=1.4, z=4.0), width=2.0, height=1.5),
        ],
    )
    logger.info("Generating layout for Master Bedroom...")
    mbr_scene, mbr_history = agent.plan(
        mbr_shell,
        "Scandinavian Master Bedroom with King bed, dual nightstands, sliding wardrobe, and wall TV unit.",
    )
    logger.info(f"Master Bedroom complete! Items: {len(mbr_scene.furniture)}, Verified: {mbr_scene.verified}")

    # 2. Living and Dining Hall (6.5m x 4.5m = 29.25 m² ~ 315 sq ft)
    liv_shell = RoomShell(
        floor_polygon_xz=[[0.0, 0.0], [6.5, 0.0], [6.5, 4.5], [0.0, 4.5]],
        ceiling_height=2.8,
        openings=[
            Opening(kind=OpeningKind.DOOR, wall_index=0, center=Vec3(x=1.0, y=1.05, z=0.0), width=1.0, height=2.1),
            Opening(kind=OpeningKind.DOOR, wall_index=2, center=Vec3(x=5.0, y=1.1, z=4.5), width=2.0, height=2.2),
            Opening(kind=OpeningKind.WINDOW, wall_index=1, center=Vec3(x=6.5, y=1.4, z=2.2), width=2.4, height=1.6),
        ],
    )
    logger.info("Generating layout for Living and Dining Area...")
    liv_scene, liv_history = agent.plan(
        liv_shell,
        "Contemporary open living and dining area with sectional sofa, coffee table, TV credenza, and dining table with chairs.",
    )
    logger.info(f"Living and Dining complete! Items: {len(liv_scene.furniture)}, Verified: {liv_scene.verified}")

    # Output compilation
    results = {
        "master_bedroom": {
            "room_shell": mbr_shell.model_dump(),
            "furniture": [item.model_dump() for item in mbr_scene.furniture],
            "verified": mbr_scene.verified,
        },
        "living_dining": {
            "room_shell": liv_shell.model_dump(),
            "furniture": [item.model_dump() for item in liv_scene.furniture],
            "verified": liv_scene.verified,
        },
    }

    out_file = Path("data/sample_2bhk_result.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Full 2BHK flat layout saved to {out_file}!")

if __name__ == "__main__":
    main()
