"""
shared.schemas — Canonical Pydantic v2 models for the Interior-Model pipeline.

Enforces strict schemas for RoomShell, FurnitureItem, and SceneGraph across
all AI pipeline stages and cloud training workflows.
"""

from __future__ import annotations

import enum
import uuid
from typing import Annotated

from pydantic import BaseModel, Field, field_validator, model_validator


# ════════════════════════════════════════════════════════════════════
#  Enums
# ════════════════════════════════════════════════════════════════════

class OpeningKind(str, enum.Enum):
    DOOR = "door"
    WINDOW = "window"


class FurnitureCategory(str, enum.Enum):
    """Coarse object categories the layout planner emits."""
    BED = "bed"
    WARDROBE = "wardrobe"
    NIGHTSTAND = "nightstand"
    DESK = "desk"
    CHAIR = "chair"
    DINING_TABLE = "dining_table"
    DINING_CHAIR = "dining_chair"
    SOFA = "sofa"
    COFFEE_TABLE = "coffee_table"
    TV_UNIT = "tv_unit"
    BOOKSHELF = "bookshelf"
    DRESSER = "dresser"
    RUG = "rug"
    FLOOR_LAMP = "floor_lamp"
    SIDE_TABLE = "side_table"
    OTHER = "other"


# Categories that MUST be flush against a wall normal.
WALL_ANCHORED_CATEGORIES: frozenset[FurnitureCategory] = frozenset({
    FurnitureCategory.WARDROBE,
    FurnitureCategory.TV_UNIT,
    FurnitureCategory.BOOKSHELF,
    FurnitureCategory.DRESSER,
})

# Categories whose surroundings require >=0.75 m clearance.
CLEARANCE_REQUIRED_CATEGORIES: frozenset[FurnitureCategory] = frozenset({
    FurnitureCategory.BED,
    FurnitureCategory.DINING_TABLE,
})


# ════════════════════════════════════════════════════════════════════
#  Stage 1 — Room Shell (LOCKED geometry)
# ════════════════════════════════════════════════════════════════════

class Vec3(BaseModel):
    """3-component vector in metres."""
    x: float
    y: float
    z: float


class WallSegment(BaseModel):
    """
    One wall defined by its 2-D floor-plan polygon vertices (Y-up ignored;
    vertices are (x, z) pairs). `height` is the floor-to-ceiling span.
    """
    vertices_xz: list[tuple[float, float]] = Field(
        ..., min_length=2,
        description="Ordered (x, z) polyline vertices in metres defining the wall baseline.",
    )
    height: float = Field(..., gt=0, description="Wall height in metres.")
    normal_xz: tuple[float, float] = Field(
        ...,
        description="Outward-facing unit normal in the XZ plane (into the room).",
    )


class Opening(BaseModel):
    """Door or window cut-out in a wall."""
    kind: OpeningKind
    wall_index: int = Field(..., ge=0, description="Index into RoomShell.walls[].")
    center: Vec3 = Field(..., description="Centre of the opening in room coords (metres).")
    width: float = Field(..., gt=0)
    height: float = Field(..., gt=0)
    # Door-specific: the 90-degree sweep arc as a 2-D polygon (x, z).
    swing_arc_xz: list[tuple[float, float]] | None = Field(
        default=None,
        description=(
            "For doors only: list of (x,z) vertices approximating the 90° swing arc polygon. "
            "Furniture must never overlap this region."
        ),
    )


class RoomShell(BaseModel):
    """
    Immutable metric room geometry exported by Stage 1.
    Downstream stages MUST NOT modify any field.
    """
    room_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    floor_polygon_xz: list[tuple[float, float]] = Field(
        ..., min_length=3,
        description="Closed floor outline as (x, z) vertices in metres (CCW winding).",
    )
    ceiling_height: float = Field(..., gt=0, description="Floor-to-ceiling height (m).")
    walls: list[WallSegment] = Field(default_factory=list)
    openings: list[Opening] = Field(default_factory=list)
    metric_scale_reference: str | None = Field(
        default=None,
        description="Human-readable note of the reference used to lock metric scale.",
    )
    glb_url: str | None = Field(
        default=None,
        description="URL / path to the locked room_shell.glb mesh.",
    )


# ════════════════════════════════════════════════════════════════════
#  Stage 2 — Furniture Items & Scene Graph
# ════════════════════════════════════════════════════════════════════

class FurnitureItem(BaseModel):
    """
    One piece of furniture placed by the layout planner.
    Position (x, y, z) is the centre of the object's base in room coordinates.
    Dimensions are axis-aligned BEFORE yaw rotation.
    """
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    category: FurnitureCategory
    style_tags: list[str] = Field(default_factory=list, max_length=10)
    # Position — centre of base
    x: float
    y: float = Field(default=0.0, description="Normally 0 (on the floor).")
    z: float
    # Metric dimensions in metres (axis-aligned before rotation)
    width: Annotated[float, Field(gt=0, description="Extent along local X.")]
    depth: Annotated[float, Field(gt=0, description="Extent along local Z.")]
    height: Annotated[float, Field(gt=0, description="Extent along Y (up).")]
    # Rotation
    yaw_deg: float = Field(
        default=0.0,
        ge=0.0,
        lt=360.0,
        description="Clock-wise rotation around Y-axis in degrees.",
    )
    # Filled after Stage 3
    glb_url: str | None = None
    catalog_match_score: float | None = Field(default=None, ge=0, le=1)

    @field_validator("style_tags", mode="before")
    @classmethod
    def _lowercase_tags(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            return [v.lower().strip()]
        if isinstance(v, (list, tuple)):
            return [str(t).lower().strip() for t in v]
        return []


class SceneGraph(BaseModel):
    """
    Complete scene = locked room shell + placed furniture.
    Validated by the deterministic geometry verifier before it leaves Stage 2.
    """
    room: RoomShell
    furniture: list[FurnitureItem] = Field(default_factory=list)
    style_prompt: str | None = Field(
        default=None,
        description="Customer style / functional brief (free text).",
    )
    verified: bool = Field(
        default=False,
        description="Set True only after the geometry verifier passes all checks.",
    )
    version: int = Field(default=1, ge=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> "SceneGraph":
        ids = [f.id for f in self.furniture]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate furniture IDs detected in scene graph.")
        return self
