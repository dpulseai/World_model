"""
pipelines.stage3_assets.catalog_indexer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Furniture catalog indexer backed by Qdrant vector database:
  - Stores high-dimensional semantic style embeddings + exact metric dimensions
    (width_m, depth_m, height_m) as payload fields.
  - Strictly enforces commercial-safe licensing (CC-BY, CC0, MIT, Apache, BSD),
    filtering out any Non-Commercial ("NC") licensed assets from ABO or Objaverse.
  - Pluggable `Embedder` protocol with `MockEmbedder` for deterministic in-memory
    testing without heavy PyTorch model downloads.
"""

from __future__ import annotations

import hashlib
import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

import numpy as np
from pydantic import BaseModel, Field, field_validator
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest

from shared.schemas import FurnitureCategory

logger = logging.getLogger(__name__)

# Constants
DEFAULT_COLLECTION_NAME = "furniture_catalog"
DEFAULT_VECTOR_DIM = 128
NON_COMMERCIAL_MARKERS = ("-nc", "nc-", "_nc", "non-commercial", "noncommercial")


class CatalogAsset(BaseModel):
    """Clean, metric, PBR-textured furniture asset in the catalog."""
    asset_id: str
    category: FurnitureCategory
    style_tags: list[str] = Field(default_factory=list)
    width_m: float = Field(..., gt=0, description="Metric width (X extent) in metres.")
    depth_m: float = Field(..., gt=0, description="Metric depth (Z extent) in metres.")
    height_m: float = Field(..., gt=0, description="Metric height (Y extent) in metres.")
    glb_uri: str = Field(..., description="URI or path to the clean .glb mesh.")
    license: str = Field(..., description="E.g., CC-BY-4.0, CC0, MIT, Apache-2.0")
    description: str = Field(default="", description="Descriptive text for semantic search.")

    @field_validator("license")
    @classmethod
    def validate_commercial_license(cls, v: str) -> str:
        """Reject non-commercial licenses (CC-BY-NC, etc.) to ensure SaaS compliance."""
        v_lower = v.lower()
        for marker in NON_COMMERCIAL_MARKERS:
            if marker in v_lower:
                raise ValueError(
                    f"Asset license '{v}' contains Non-Commercial restrictions ('{marker}'). "
                    "Only commercial-safe assets (CC-BY, CC0, MIT, Apache, BSD) are allowed."
                )
        return v


class Embedder(ABC):
    """Abstract interface for text embedding."""

    @abstractmethod
    def embed_text(self, text: str) -> list[float]:
        """Convert text into a normalized float vector."""
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimension of the embedding vector."""
        ...


class MockEmbedder(Embedder):
    """
    Fast, deterministic hash-based pseudo-embedder for CPU tests.
    Generates repeatable unit-normalized vectors without downloading neural models.
    """

    def __init__(self, dim: int = DEFAULT_VECTOR_DIM):
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_text(self, text: str) -> list[float]:
        # Hash text into deterministic pseudo-random vector
        words = text.lower().strip().split()
        vec = np.zeros(self._dim, dtype=np.float32)
        for w in words:
            h = int(hashlib.md5(w.encode("utf-8")).hexdigest(), 16)
            np.random.seed(h % (2**32))
            vec += np.random.normal(0, 1.0, self._dim)
        norm = np.linalg.norm(vec)
        if norm > 1e-6:
            vec /= norm
        return vec.tolist()


class SentenceTransformerEmbedder(Embedder):
    """Production embedder using sentence-transformers (e.g. all-MiniLM-L6-v2)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
        self._dim = 384

    @property
    def dimension(self) -> int:
        return self._dim

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-untyped]
            self._model = SentenceTransformer(self.model_name)
            self._dim = self._model.get_sentence_embedding_dimension()

    def embed_text(self, text: str) -> list[float]:
        self._load()
        emb = self._model.encode(text, normalize_embeddings=True)
        return emb.tolist()


class CatalogIndexer:
    """
    Indexes CatalogAsset items into Qdrant vector database.
    Supports in-memory mode (:memory:) for fast unit testing.
    """

    def __init__(
        self,
        client: QdrantClient | None = None,
        embedder: Embedder | None = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ):
        self.client = client or QdrantClient(":memory:")
        self.embedder = embedder or MockEmbedder()
        self.collection_name = collection_name
        self._init_collection()

    def _init_collection(self) -> None:
        """Create Qdrant collection if not already existing."""
        collections = self.client.get_collections().collections
        exists = any(c.name == self.collection_name for c in collections)
        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=rest.VectorParams(
                    size=self.embedder.dimension,
                    distance=rest.Distance.COSINE,
                ),
            )
            # Create payload indexes for fast range queries on metric dimensions
            for field_name in ["category", "width_m", "depth_m", "height_m"]:
                schema_type = (
                    rest.PayloadSchemaType.KEYWORD
                    if field_name == "category"
                    else rest.PayloadSchemaType.FLOAT
                )
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=schema_type,
                )
            logger.info(f"Initialized Qdrant collection: {self.collection_name}")

    def index_asset(self, asset: CatalogAsset) -> bool:
        """
        Embed and index a single CatalogAsset into Qdrant.
        Returns True if successful, False if rejected.
        """
        try:
            # Build semantic search text
            search_text = f"{asset.category.value} {' '.join(asset.style_tags)} {asset.description}"
            vector = self.embedder.embed_text(search_text)

            point_id = int(hashlib.md5(asset.asset_id.encode("utf-8")).hexdigest()[:15], 16)

            self.client.upsert(
                collection_name=self.collection_name,
                points=[
                    rest.PointStruct(
                        id=point_id,
                        vector=vector,
                        payload=asset.model_dump(),
                    )
                ],
            )
            return True
        except Exception as e:
            logger.error(f"Failed to index asset {asset.asset_id}: {e}")
            return False

    def index_batch(self, assets: Sequence[CatalogAsset]) -> int:
        """Index a batch of assets, skipping any that fail validation."""
        count = 0
        points: list[rest.PointStruct] = []
        for asset in assets:
            search_text = f"{asset.category.value} {' '.join(asset.style_tags)} {asset.description}"
            vector = self.embedder.embed_text(search_text)
            p_id = int(hashlib.md5(asset.asset_id.encode("utf-8")).hexdigest()[:15], 16)
            points.append(rest.PointStruct(id=p_id, vector=vector, payload=asset.model_dump()))
            count += 1

        if points:
            self.client.upsert(collection_name=self.collection_name, points=points)
        return count

    def ingest_catalog_json(self, json_path: str | Path) -> int:
        """
        Ingest assets from a JSON catalog file.
        Strictly filters out any non-commercial assets.
        """
        json_path = Path(json_path)
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        valid_assets: list[CatalogAsset] = []
        skipped = 0
        for item in data:
            try:
                asset = CatalogAsset(**item)
                valid_assets.append(asset)
            except Exception as e:
                logger.debug(f"Skipping asset {item.get('asset_id', '?')}: {e}")
                skipped += 1

        indexed = self.index_batch(valid_assets)
        logger.info(f"Ingested {indexed} commercial assets from {json_path.name} (skipped {skipped})")
        return indexed
