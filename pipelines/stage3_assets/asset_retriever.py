"""
pipelines.stage3_assets.asset_retriever
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Hybrid asset retrieval routing:
  1. Fast & Exact Path: Query Qdrant for semantic style similarity + hard
     payload range filters on metric dimensions (width, depth, height within ±15% tolerance).
  2. Fallback Path: Route custom or out-of-catalog items to the MeshGeneratorBackend
     (TRELLIS.2-4B custom 3D generator).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from qdrant_client.http import models as rest

from shared.schemas import FurnitureItem, SceneGraph
from pipelines.stage3_assets.catalog_indexer import CatalogIndexer

if TYPE_CHECKING:
    from pipelines.stage3_assets.trellis_generator import MeshGeneratorBackend

logger = logging.getLogger(__name__)

DEFAULT_DIMENSION_TOLERANCE = 0.15  # ±15% bounding box range tolerance
DEFAULT_MIN_SIMILARITY_SCORE = 0.45


class AssetRetriever:
    """
    Resolves FurnitureItem objects to 3D .glb models via catalog lookup or generative fallback.
    """

    def __init__(
        self,
        indexer: CatalogIndexer,
        generator: MeshGeneratorBackend,
        dimension_tolerance: float = DEFAULT_DIMENSION_TOLERANCE,
        min_similarity: float = DEFAULT_MIN_SIMILARITY_SCORE,
    ):
        self.indexer = indexer
        self.generator = generator
        self.tolerance = dimension_tolerance
        self.min_similarity = min_similarity

    def retrieve_item(
        self,
        item: FurnitureItem,
        output_dir: str | Path,
    ) -> tuple[str, bool]:
        """
        Resolve a single FurnitureItem to a .glb file.

        Returns
        -------
        tuple[str, bool]
            (glb_path_or_uri, was_generated)
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        tol = self.tolerance
        # Hard bounding-box dimension filters
        w_min, w_max = item.width * (1.0 - tol), item.width * (1.0 + tol)
        d_min, d_max = item.depth * (1.0 - tol), item.depth * (1.0 + tol)
        h_min, h_max = item.height * (1.0 - tol), item.height * (1.0 + tol)

        query_filter = rest.Filter(
            must=[
                rest.FieldCondition(
                    key="category",
                    match=rest.MatchValue(value=item.category.value),
                ),
                rest.FieldCondition(
                    key="width_m",
                    range=rest.Range(gte=w_min, lte=w_max),
                ),
                rest.FieldCondition(
                    key="depth_m",
                    range=rest.Range(gte=d_min, lte=d_max),
                ),
                rest.FieldCondition(
                    key="height_m",
                    range=rest.Range(gte=h_min, lte=h_max),
                ),
            ]
        )

        query_text = f"{item.category.value} {' '.join(item.style_tags)}"
        query_vector = self.indexer.embedder.embed_text(query_text)

        # Search Qdrant
        search_res = self.indexer.client.query_points(
            collection_name=self.indexer.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=1,
            with_payload=True,
        )

        points = search_res.points
        if points and points[0].score >= self.min_similarity:
            best_match = points[0]
            glb_uri = str(best_match.payload.get("glb_uri", ""))
            item.glb_url = glb_uri
            item.catalog_match_score = round(float(best_match.score), 3)
            logger.info(
                f"✅ Catalog match for {item.category.value} ({item.id}): "
                f"{best_match.payload.get('asset_id')} (score={item.catalog_match_score:.2f})"
            )
            return glb_uri, False

        # Fallback to custom 3D mesh generation
        logger.info(
            f"⚡ No catalog match for {item.category.value} ({item.id}) within dimensions "
            f"[{item.width:.2f}x{item.depth:.2f}x{item.height:.2f}m]. Triggering TRELLIS generator..."
        )
        gen_path = self.generator.generate(item, output_dir=output_dir)
        item.glb_url = str(gen_path)
        item.catalog_match_score = 0.0
        return str(gen_path), True

    def resolve_scene_graph(
        self,
        scene: SceneGraph,
        output_dir: str | Path,
    ) -> dict[str, str]:
        """
        Resolve all furniture items in a SceneGraph to .glb models.

        Returns
        -------
        dict[str, str]
            Map of {furniture_item_id: glb_path_or_uri}
        """
        resolved: dict[str, str] = {}
        for item in scene.furniture:
            uri, _ = self.retrieve_item(item, output_dir=output_dir)
            resolved[item.id] = uri
        return resolved
