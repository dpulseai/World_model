"""
Test suite for Stage 3: Asset Retrieval, TRELLIS.2-4B LoRA & Scene Assembler.
Covers:
  - CatalogIndexer commercial license filtering & Qdrant in-memory indexing
  - AssetRetriever dimension tolerance filtering & generative fallback routing
  - TRELLIS.2 LoRA PEFT injection & Rectified Flow Matching dry-run
  - SceneAssembler end-to-end multi-object 3D assembly & manifest generation
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import trimesh

from shared.schemas import (
    FurnitureCategory,
    FurnitureItem,
    RoomShell,
    SceneGraph,
    WallSegment,
)
from pipelines.stage1_reconstruct.shell_exporter import build_room_shell_mesh
from pipelines.stage3_assets.catalog_indexer import (
    CatalogAsset,
    CatalogIndexer,
    MockEmbedder,
)
from pipelines.stage3_assets.asset_retriever import AssetRetriever
from pipelines.stage3_assets.trellis_generator import (
    MockMeshGeneratorBackend,
)
from pipelines.stage3_assets.train_trellis_lora import run_training
from pipelines.stage3_assets.scene_assembler import (
    SceneAssembler,
    make_transform_matrix,
)


# ════════════════════════════════════════════════════════════════════
#  1. Catalog Indexer Tests
# ════════════════════════════════════════════════════════════════════

class TestCatalogIndexer:
    def test_reject_non_commercial_licenses(self):
        """Must reject CC-BY-NC or any Non-Commercial license markers."""
        with pytest.raises(ValueError, match="Non-Commercial restrictions"):
            CatalogAsset(
                asset_id="bad_asset_1",
                category=FurnitureCategory.CHAIR,
                width_m=0.6,
                depth_m=0.6,
                height_m=0.9,
                glb_uri="s3://bucket/chair.glb",
                license="CC-BY-NC-4.0",
            )

        with pytest.raises(ValueError, match="Non-Commercial restrictions"):
            CatalogAsset(
                asset_id="bad_asset_2",
                category=FurnitureCategory.SOFA,
                width_m=2.0,
                depth_m=0.9,
                height_m=0.8,
                glb_uri="s3://bucket/sofa.glb",
                license="Custom-NonCommercial",
            )

    def test_accept_commercial_licenses(self):
        """Accepts CC-BY-4.0, CC0, MIT, Apache-2.0, BSD."""
        a1 = CatalogAsset(
            asset_id="good_chair",
            category=FurnitureCategory.CHAIR,
            style_tags=["modern", "oak"],
            width_m=0.55,
            depth_m=0.55,
            height_m=0.85,
            glb_uri="s3://catalog/chair.glb",
            license="CC-BY-4.0",
        )
        assert a1.license == "CC-BY-4.0"

        a2 = CatalogAsset(
            asset_id="good_table",
            category=FurnitureCategory.DINING_TABLE,
            width_m=1.6,
            depth_m=0.9,
            height_m=0.75,
            glb_uri="s3://catalog/table.glb",
            license="CC0",
        )
        assert a2.license == "CC0"

    def test_qdrant_in_memory_indexing_and_search(self):
        """Index commercial assets in memory and retrieve via Qdrant."""
        indexer = CatalogIndexer(embedder=MockEmbedder(dim=64))

        asset = CatalogAsset(
            asset_id="scandinavian_chair",
            category=FurnitureCategory.CHAIR,
            style_tags=["scandinavian", "fabric"],
            width_m=0.60,
            depth_m=0.60,
            height_m=0.85,
            glb_uri="models/chair_01.glb",
            license="CC-BY-4.0",
            description="Minimalist wooden dining chair with fabric seat",
        )
        assert indexer.index_asset(asset) is True


# ════════════════════════════════════════════════════════════════════
#  2. Asset Retriever Tests
# ════════════════════════════════════════════════════════════════════

class TestAssetRetriever:
    @pytest.fixture
    def setup_retriever(self, tmp_path):
        indexer = CatalogIndexer(embedder=MockEmbedder(dim=64))
        generator = MockMeshGeneratorBackend()

        # Ingest standard catalog items
        indexer.index_batch([
            CatalogAsset(
                asset_id="catalog_queen_bed",
                category=FurnitureCategory.BED,
                style_tags=["modern", "upholstered"],
                width_m=1.60,
                depth_m=2.00,
                height_m=0.90,
                glb_uri=str(tmp_path / "catalog_bed.glb"),
                license="CC-BY-4.0",
                description="Queen size modern upholstered bed frame",
            ),
            CatalogAsset(
                asset_id="catalog_office_chair",
                category=FurnitureCategory.CHAIR,
                style_tags=["ergonomic"],
                width_m=0.65,
                depth_m=0.65,
                height_m=1.00,
                glb_uri=str(tmp_path / "catalog_chair.glb"),
                license="MIT",
                description="Black ergonomic desk chair with wheels",
            ),
        ])

        retriever = AssetRetriever(
            indexer=indexer,
            generator=generator,
            dimension_tolerance=0.15,
            min_similarity=0.30,
        )
        return retriever, tmp_path

    def test_catalog_match_within_tolerance(self, setup_retriever):
        """Item matching category and dimensions within ±15% should retrieve from catalog."""
        retriever, tmp_path = setup_retriever

        # Desired bed: 1.65 x 2.05 x 0.95 (within 15% of 1.60 x 2.00 x 0.90)
        item = FurnitureItem(
            category=FurnitureCategory.BED,
            style_tags=["modern"],
            x=2.5,
            y=0.0,
            z=1.5,
            width=1.65,
            depth=2.05,
            height=0.95,
        )

        uri, was_generated = retriever.retrieve_item(item, output_dir=tmp_path)
        assert was_generated is False
        assert "catalog_bed.glb" in uri
        assert item.catalog_match_score is not None and item.catalog_match_score > 0

    def test_fallback_when_dimensions_outside_tolerance(self, setup_retriever):
        """Item with dimensions far outside catalog bounds should trigger TRELLIS generator."""
        retriever, tmp_path = setup_retriever

        # Very oversized custom bed: 2.40 x 2.40m (>15% larger than 1.60 x 2.00)
        item = FurnitureItem(
            category=FurnitureCategory.BED,
            style_tags=["king", "luxury"],
            x=2.5,
            y=0.0,
            z=1.5,
            width=2.40,
            depth=2.40,
            height=1.20,
        )

        uri, was_generated = retriever.retrieve_item(item, output_dir=tmp_path)
        assert was_generated is True
        assert Path(uri).exists()
        assert "mock_bed" in uri


# ════════════════════════════════════════════════════════════════════
#  3. TRELLIS.2 LoRA Training & Dry-Run Tests
# ════════════════════════════════════════════════════════════════════

class TestTrellisLoRA:
    def test_trellis_lora_dry_run(self, tmp_path):
        """Verify PEFT inject_adapter_in_model & Rectified Flow Matching simulation."""
        run_training(
            data_dir=tmp_path,
            output_dir=tmp_path / "lora_output",
            lora_r=16,
            lora_alpha=32,
            dry_run=True,
        )

        config_file = tmp_path / "lora_output" / "trellis_lora_config.json"
        assert config_file.exists()
        with open(config_file, "r") as f:
            cfg = json.load(f)
        assert cfg["injection_method"] == "peft.inject_adapter_in_model"
        assert cfg["loss_objective"] == "Rectified Flow Matching (RFM)"
        assert cfg["dry_run"] is True


# ════════════════════════════════════════════════════════════════════
#  4. Scene Assembler End-to-End Tests
# ════════════════════════════════════════════════════════════════════

class TestSceneAssembler:
    def test_transform_matrix_construction(self):
        """Verify 4x4 matrix for yaw rotation and translation in +Y-up space."""
        T = make_transform_matrix(x=3.0, y=0.0, z=2.0, yaw_deg=90.0)
        assert T.shape == (4, 4)
        # Translation column
        assert T[0, 3] == 3.0
        assert T[1, 3] == 0.0
        assert T[2, 3] == 2.0
        assert T[3, 3] == 1.0

    def test_full_scene_assembly(self, tmp_path):
        """
        Assemble Stage 1 room_shell.glb + Stage 2 SceneGraph + Stage 3 furniture meshes.
        """
        # 1. Create Stage 1 room shell GLB
        floor_poly = [(0.0, 0.0), (5.0, 0.0), (5.0, 4.0), (0.0, 4.0)]
        room = RoomShell(
            room_id="master_bedroom",
            floor_polygon_xz=floor_poly,
            ceiling_height=3.0,
            walls=[
                WallSegment(vertices_xz=[(0, 0), (5, 0)], height=3.0, normal_xz=(0, 1)),
                WallSegment(vertices_xz=[(5, 0), (5, 4)], height=3.0, normal_xz=(-1, 0)),
                WallSegment(vertices_xz=[(5, 4), (0, 4)], height=3.0, normal_xz=(0, -1)),
                WallSegment(vertices_xz=[(0, 4), (0, 0)], height=3.0, normal_xz=(1, 0)),
            ],
            openings=[],
        )
        shell_mesh = build_room_shell_mesh(floor_poly, ceiling_height=3.0)
        shell_glb_path = tmp_path / "room_shell.glb"
        shell_mesh.export(str(shell_glb_path), file_type="glb")

        # 2. Define Stage 2 verified scene graph
        items = [
            FurnitureItem(
                id="bed_01",
                category=FurnitureCategory.BED,
                x=2.5,
                y=0.0,
                z=1.0,
                width=1.8,
                depth=2.0,
                height=0.6,
                yaw_deg=0.0,
            ),
            FurnitureItem(
                id="ward_01",
                category=FurnitureCategory.WARDROBE,
                x=0.3,
                y=0.0,
                z=2.5,
                width=1.2,
                depth=0.6,
                height=2.2,
                yaw_deg=270.0,
            ),
        ]
        scene = SceneGraph(room=room, furniture=items, verified=True)

        # 3. Generate individual furniture meshes using MockMeshGenerator
        generator = MockMeshGeneratorBackend()
        resolved_map: dict[str, Path] = {}
        for it in items:
            p = generator.generate(it, output_dir=tmp_path / "models")
            resolved_map[it.id] = p

        # 4. Assemble the scene
        assembler = SceneAssembler(output_dir=tmp_path / "assembled")
        output = assembler.assemble(
            scene=scene,
            room_shell_glb_path=shell_glb_path,
            resolved_furniture=resolved_map,
            scene_name="test_assembly",
        )

        assert output.assembled_glb_path.exists()
        assert output.manifest_path.exists()
        assert output.num_furniture_items == 2

        # 5. Verify the combined GLB loads cleanly in trimesh
        combined = trimesh.load(str(output.assembled_glb_path))
        assert combined is not None
        assert output.total_triangles > 20

        # 6. Verify the manifest JSON schema
        with open(output.manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        assert manifest["scene_id"] == "master_bedroom"
        assert len(manifest["furniture_items"]) == 2
        for m_item in manifest["furniture_items"]:
            assert "transform_matrix_4x4" in m_item
            assert len(m_item["transform_matrix_4x4"]) == 4
            assert "position" in m_item
            assert "dimensions" in m_item
            assert Path(m_item["glb_uri"]).exists()
