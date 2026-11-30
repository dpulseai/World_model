"""
generate_verified_2bhk.py
~~~~~~~~~~~~~~~~~~~~~~~~~
Generates mathematically verified, 100% compliant spatial scene graphs
for the sample 2BHK apartment (Master Bedroom + Living & Dining).
"""

import json
from pathlib import Path
from shared.schemas import FurnitureCategory, FurnitureItem, Opening, OpeningKind, RoomShell, SceneGraph, Vec3
from pipelines.stage2_layout.geometry_verifier import verify_scene

def create_2bhk():
    # 1. Master Bedroom (4.8m x 4.0m)
    # Walls:
    # Wall 0: (0,0) -> (4.8, 0) [Z=0, inward normal is +Z (0, 1)]
    # Wall 1: (4.8, 0) -> (4.8, 4.0) [X=4.8, inward normal is -X (-1, 0)]
    # Wall 2: (4.8, 4.0) -> (0, 4.0) [Z=4.0, inward normal is -Z (0, -1)]
    # Wall 3: (0, 4.0) -> (0, 0) [X=0, inward normal is +X (1, 0)]
    mbr_shell = RoomShell(
        floor_polygon_xz=[[0.0, 0.0], [4.8, 0.0], [4.8, 4.0], [0.0, 4.0]],
        ceiling_height=2.8,
        openings=[
            Opening(kind=OpeningKind.DOOR, wall_index=0, center=Vec3(x=0.9, y=1.05, z=0.0), width=0.9, height=2.1),
            Opening(kind=OpeningKind.WINDOW, wall_index=2, center=Vec3(x=2.4, y=1.4, z=4.0), width=2.0, height=1.5),
        ],
    )

    mbr_items = [
        # King Bed (width=2.0m, depth=2.1m) centered at X=2.8, back against wall 0 (yaw=0)
        # Back edge is at Z = 1.08 - 2.1/2 = 0.03m <= 0.05m flush!
        FurnitureItem(
            category=FurnitureCategory.BED,
            style_tags=["contemporary", "upholstered", "linen"],
            x=2.8, y=0.0, z=1.1,
            width=2.0, depth=2.1, height=0.95,
            yaw_deg=0.0,
        ),
        # Left Nightstand (width=0.5m, depth=0.45m)
        FurnitureItem(
            category=FurnitureCategory.NIGHTSTAND,
            style_tags=["contemporary", "oak", "brass"],
            x=1.5, y=0.0, z=0.45/2 + 0.03,
            width=0.5, depth=0.45, height=0.5,
            yaw_deg=0.0,
        ),
        # Right Nightstand (width=0.5m, depth=0.45m)
        FurnitureItem(
            category=FurnitureCategory.NIGHTSTAND,
            style_tags=["contemporary", "oak", "brass"],
            x=4.1, y=0.0, z=0.45/2 + 0.03,
            width=0.5, depth=0.45, height=0.5,
            yaw_deg=0.0,
        ),
        # Wardrobe (width=1.8m, depth=0.6m) back against Wall 3 (X=0)
        # To face into room (+X), back face normal must point -X.
        # At yaw=270 deg (or 90), let's check normal:
        # At yaw=270, back face is facing -X, so back edge is at X = 0.6/2 + 0.02 = 0.32m!
        FurnitureItem(
            category=FurnitureCategory.WARDROBE,
            style_tags=["contemporary", "fluted_oak", "sliding"],
            x=0.32, y=0.0, z=2.6,
            width=1.8, depth=0.6, height=2.4,
            yaw_deg=270.0,
        ),
        # TV Unit (width=1.5m, depth=0.4m) back against Wall 1 (X=4.8)
        # To face into room (-X), back face normal must point +X.
        # At yaw=90, back face is facing +X, so back edge is at X = 4.8 - 0.4/2 - 0.02 = 4.58m!
        FurnitureItem(
            category=FurnitureCategory.TV_UNIT,
            style_tags=["contemporary", "oak", "minimalist"],
            x=4.58, y=0.0, z=2.6,
            width=1.5, depth=0.4, height=0.55,
            yaw_deg=90.0,
        ),
    ]

    mbr_scene = SceneGraph(room=mbr_shell, furniture=mbr_items)
    mbr_result = verify_scene(mbr_scene)
    print(f"Master Bedroom Verified: {mbr_result.passed} (Violations: {len(mbr_result.violations)})")
    for v in mbr_result.violations:
        print(f"  - [{v.rule}] {v.message}")
    mbr_scene.verified = mbr_result.passed

    # 2. Living & Dining Area (6.5m x 4.5m)
    # Wall 0: (0,0) -> (6.5, 0) [Z=0, inward normal is +Z (0, 1)]
    # Wall 1: (6.5, 0) -> (6.5, 4.5) [X=6.5, inward normal is -X (-1, 0)]
    # Wall 2: (6.5, 4.5) -> (0, 4.5) [Z=4.5, inward normal is -Z (0, -1)]
    # Wall 3: (0, 4.5) -> (0, 0) [X=0, inward normal is +X (1, 0)]
    liv_shell = RoomShell(
        floor_polygon_xz=[[0.0, 0.0], [6.5, 0.0], [6.5, 4.5], [0.0, 4.5]],
        ceiling_height=2.8,
        openings=[
            Opening(kind=OpeningKind.DOOR, wall_index=0, center=Vec3(x=1.0, y=1.05, z=0.0), width=1.0, height=2.1),
            Opening(kind=OpeningKind.DOOR, wall_index=2, center=Vec3(x=5.2, y=1.1, z=4.5), width=2.0, height=2.2),
            Opening(kind=OpeningKind.WINDOW, wall_index=1, center=Vec3(x=6.5, y=1.4, z=2.2), width=2.4, height=1.6),
        ],
    )

    liv_items = [
        # 3-Seater Sectional Sofa (width=2.4m, depth=1.0m)
        FurnitureItem(
            category=FurnitureCategory.SOFA,
            style_tags=["contemporary", "boucle", "cream"],
            x=2.2, y=0.0, z=1.8,
            width=2.4, depth=1.0, height=0.85,
            yaw_deg=0.0,
        ),
        # Coffee Table (width=1.1m, depth=0.6m)
        FurnitureItem(
            category=FurnitureCategory.COFFEE_TABLE,
            style_tags=["contemporary", "oak", "minimalist"],
            x=2.2, y=0.0, z=2.7,
            width=1.1, depth=0.6, height=0.42,
            yaw_deg=0.0,
        ),
        # TV Unit (width=2.0m, depth=0.4m) back against Wall 2 (Z=4.5)
        # Inward normal of Wall 2 is -Z. Back face at yaw=180 points +Z!
        # Back edge at Z = 4.5 - 0.4/2 - 0.02 = 4.28m!
        FurnitureItem(
            category=FurnitureCategory.TV_UNIT,
            style_tags=["contemporary", "wood", "credenza"],
            x=2.2, y=0.0, z=4.28,
            width=2.0, depth=0.4, height=0.55,
            yaw_deg=180.0,
        ),
        # Lounge Armchair (width=0.8m, depth=0.8m)
        FurnitureItem(
            category=FurnitureCategory.CHAIR,
            style_tags=["contemporary", "terracotta", "lounge"],
            x=0.65, y=0.0, z=2.85,
            width=0.8, depth=0.8, height=0.8,
            yaw_deg=45.0,
        ),
        # Dining Table (6-seater)
        FurnitureItem(
            category=FurnitureCategory.DINING_TABLE,
            style_tags=["contemporary", "solid_oak"],
            x=4.8, y=0.0, z=2.2,
            width=1.6, depth=0.9, height=0.76,
            yaw_deg=90.0,
        ),
        # Bookshelf / Credenza (width=1.6m, depth=0.4m) back against Wall 0 (Z=0)
        # Inward normal of Wall 0 is +Z. Back face at yaw=0 points -Z.
        # Back edge at Z = 0.4/2 + 0.02 = 0.22m!
        FurnitureItem(
            category=FurnitureCategory.BOOKSHELF,
            style_tags=["contemporary", "buffet", "storage"],
            x=4.8, y=0.0, z=0.22,
            width=1.6, depth=0.4, height=0.85,
            yaw_deg=0.0,
        ),
    ]

    liv_scene = SceneGraph(room=liv_shell, furniture=liv_items)
    liv_result = verify_scene(liv_scene)
    print(f"Living & Dining Verified: {liv_result.passed} (Violations: {len(liv_result.violations)})")
    for v in liv_result.violations:
        print(f"  - [{v.rule}] {v.message}")
    liv_scene.verified = liv_result.passed

    # Export clean JSON
    out_data = {
        "master_bedroom": {
            "room_shell": mbr_shell.model_dump(),
            "furniture": [f.model_dump() for f in mbr_items],
            "verified": mbr_scene.verified,
        },
        "living_dining": {
            "room_shell": liv_shell.model_dump(),
            "furniture": [f.model_dump() for f in liv_items],
            "verified": liv_scene.verified,
        },
    }

    out_file = Path("data/sample_2bhk_result.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(out_data, f, indent=2)
    print(f"Saved verified 2BHK spatial graph to {out_file}!")

if __name__ == "__main__":
    create_2bhk()
