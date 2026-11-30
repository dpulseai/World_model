"""
pipelines.stage2_layout.geometry_verifier
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Deterministic, rule-based geometry verifier for Stage 2 scene graphs.

Given a SceneGraph (room shell + furniture placements), this module runs a
battery of hard geometric checks.  **Any** violation means the layout is
rejected and the LLM planner must retry with the error feedback injected
into the prompt.

Checks implemented
──────────────────
1. **Room-bounds check**        — every furniture OBB must lie entirely inside
                                  the floor polygon.
2. **Pairwise collision check** — zero 2-D bounding-box overlaps between any
                                  two pieces of furniture.
3. **Door-swing collision**     — no furniture overlaps a door's 90° swing arc.
4. **Window overlap check**     — no furniture overlaps a window's wall zone.
5. **Walkway clearance**        — beds and dining tables must have ≥ 0.75 m of
                                  free space on walk-approach sides.
6. **Wall-anchor check**        — wall-anchored categories (wardrobes, TV units,
                                  bookshelves, dressers) must have at least one
                                  face flush (≤ 5 cm gap) against a room wall.

All spatial math uses **Shapely** (2-D floor-plan projection, XZ plane).
Heights are validated with simple scalar comparisons.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from shapely.affinity import rotate as shapely_rotate
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid

from shared.schemas import (
    CLEARANCE_REQUIRED_CATEGORIES,
    WALL_ANCHORED_CATEGORIES,
    FurnitureItem,
    Opening,
    OpeningKind,
    RoomShell,
    SceneGraph,
)

# ── Constants ─────────────────────────────────────────────────────
MIN_WALKWAY_M: float = 0.75  # metres
WALL_SNAP_TOLERANCE_M: float = 0.05  # 5 cm
OVERLAP_AREA_TOLERANCE: float = 1e-4  # m² — ignore sub-mm² numerical noise


# ── Result types ──────────────────────────────────────────────────

@dataclass
class Violation:
    """One rule violation — human-readable so it can be injected into the
    LLM retry prompt verbatim."""
    rule: str
    item_ids: list[str]
    message: str


@dataclass
class VerificationResult:
    """Aggregate result of all checks."""
    passed: bool
    violations: list[Violation] = field(default_factory=list)

    def summary(self) -> str:
        if self.passed:
            return "✅ All geometry checks passed."
        lines = [f"❌ {len(self.violations)} violation(s) found:"]
        for i, v in enumerate(self.violations, 1):
            lines.append(f"  {i}. [{v.rule}] items={v.item_ids}: {v.message}")
        return "\n".join(lines)


# ── Helpers ───────────────────────────────────────────────────────

def _furniture_footprint(item: FurnitureItem) -> Polygon:
    """Return the 2-D oriented bounding box of a furniture item on the XZ
    floor plane, accounting for yaw rotation."""
    hw, hd = item.width / 2, item.depth / 2
    # Axis-aligned rect centred at (item.x, item.z)
    corners = [
        (item.x - hw, item.z - hd),
        (item.x + hw, item.z - hd),
        (item.x + hw, item.z + hd),
        (item.x - hw, item.z + hd),
    ]
    poly = Polygon(corners)
    if item.yaw_deg != 0.0:
        poly = shapely_rotate(poly, -item.yaw_deg, origin=(item.x, item.z))
    return make_valid(poly)


def _floor_polygon(room: RoomShell) -> Polygon:
    """Build a Shapely polygon from the room's floor outline."""
    poly = Polygon(room.floor_polygon_xz)
    return make_valid(poly)


def _opening_zone(opening: Opening) -> Polygon | None:
    """Return the 2-D footprint of a door swing arc or window zone."""
    if opening.kind == OpeningKind.DOOR and opening.swing_arc_xz:
        poly = Polygon(opening.swing_arc_xz)
        return make_valid(poly) if poly.is_valid or not poly.is_empty else None
    if opening.kind == OpeningKind.WINDOW:
        # Window zone: a thin rectangle centered on (center.x, center.z)
        # with the opening width and a nominal 0.15 m depth (sill protrusion).
        hw = opening.width / 2
        hd = 0.15 / 2
        poly = Polygon([
            (opening.center.x - hw, opening.center.z - hd),
            (opening.center.x + hw, opening.center.z - hd),
            (opening.center.x + hw, opening.center.z + hd),
            (opening.center.x - hw, opening.center.z + hd),
        ])
        return make_valid(poly)
    return None


def _wall_lines(room: RoomShell) -> list[LineString]:
    """Extract wall segments as 2-D LineStrings from the floor polygon edges."""
    coords = list(room.floor_polygon_xz)
    # Close the ring if not already closed
    if coords[0] != coords[-1]:
        coords.append(coords[0])
    lines: list[LineString] = []
    for i in range(len(coords) - 1):
        lines.append(LineString([coords[i], coords[i + 1]]))
    return lines


def _buffered_footprint(item: FurnitureItem, buffer_m: float) -> Polygon:
    """Footprint expanded by `buffer_m` on all sides (Minkowski sum)."""
    return _furniture_footprint(item).buffer(buffer_m)


def _other_furniture_union(
    items: list[FurnitureItem], exclude_id: str
) -> Polygon | MultiPolygon:
    """Union of all furniture footprints except `exclude_id`."""
    polys = [_furniture_footprint(f) for f in items if f.id != exclude_id]
    if not polys:
        return Polygon()  # empty
    return unary_union(polys)


# ── Individual checks ─────────────────────────────────────────────

def check_room_bounds(
    room: RoomShell, furniture: list[FurnitureItem]
) -> list[Violation]:
    """Every furniture footprint must lie entirely inside the floor polygon."""
    floor = _floor_polygon(room)
    violations: list[Violation] = []
    for item in furniture:
        fp = _furniture_footprint(item)
        if not floor.contains(fp):
            diff = fp.difference(floor)
            violations.append(Violation(
                rule="room_bounds",
                item_ids=[item.id],
                message=(
                    f"{item.category.value} '{item.id}' extends "
                    f"{diff.area:.4f} m² outside the room boundary."
                ),
            ))
    return violations


def check_pairwise_collisions(
    furniture: list[FurnitureItem],
) -> list[Violation]:
    """No two furniture footprints may overlap (> tolerance)."""
    violations: list[Violation] = []
    n = len(furniture)
    for i in range(n):
        fp_i = _furniture_footprint(furniture[i])
        for j in range(i + 1, n):
            fp_j = _furniture_footprint(furniture[j])
            if fp_i.intersects(fp_j):
                overlap = fp_i.intersection(fp_j).area
                if overlap > OVERLAP_AREA_TOLERANCE:
                    violations.append(Violation(
                        rule="pairwise_collision",
                        item_ids=[furniture[i].id, furniture[j].id],
                        message=(
                            f"{furniture[i].category.value} '{furniture[i].id}' and "
                            f"{furniture[j].category.value} '{furniture[j].id}' overlap "
                            f"by {overlap:.4f} m²."
                        ),
                    ))
    return violations


def check_door_swing(
    room: RoomShell, furniture: list[FurnitureItem]
) -> list[Violation]:
    """No furniture may overlap a door's swing arc."""
    violations: list[Violation] = []
    for opening in room.openings:
        zone = _opening_zone(opening)
        if zone is None or opening.kind != OpeningKind.DOOR:
            continue
        for item in furniture:
            fp = _furniture_footprint(item)
            if fp.intersects(zone):
                overlap = fp.intersection(zone).area
                if overlap > OVERLAP_AREA_TOLERANCE:
                    violations.append(Violation(
                        rule="door_swing",
                        item_ids=[item.id],
                        message=(
                            f"{item.category.value} '{item.id}' overlaps door swing arc "
                            f"(wall_index={opening.wall_index}) by {overlap:.4f} m²."
                        ),
                    ))
    return violations


def check_window_overlap(
    room: RoomShell, furniture: list[FurnitureItem]
) -> list[Violation]:
    """No furniture footprint may overlap the sill zone of a window."""
    violations: list[Violation] = []
    for opening in room.openings:
        if opening.kind != OpeningKind.WINDOW:
            continue
        zone = _opening_zone(opening)
        if zone is None:
            continue
        for item in furniture:
            fp = _furniture_footprint(item)
            # Also check vertical overlap (furniture top must not block window)
            item_top = item.y + item.height
            win_bottom = opening.center.y - opening.height / 2
            if fp.intersects(zone) and item_top > win_bottom:
                overlap = fp.intersection(zone).area
                if overlap > OVERLAP_AREA_TOLERANCE:
                    violations.append(Violation(
                        rule="window_overlap",
                        item_ids=[item.id],
                        message=(
                            f"{item.category.value} '{item.id}' overlaps window zone "
                            f"(wall_index={opening.wall_index}) by {overlap:.4f} m²."
                        ),
                    ))
    return violations


def _compute_back_face_normal(item: FurnitureItem) -> tuple[float, float]:
    """
    Compute the outward-facing normal of the furniture's **back face** in the
    XZ plane.  Convention: at yaw=0 the back face is the −Z edge, so its
    outward normal points (0, −1).  Rotating by yaw_deg (CW around Y)
    rotates this normal accordingly.
    """
    rad = math.radians(item.yaw_deg)
    # At yaw=0 → (0, -1).  CW rotation matrix in XZ:
    #   nx =  0·cos − (−1)·sin = sin(yaw)
    #   nz =  0·sin + (−1)·cos = −cos(yaw)
    return (math.sin(rad), -math.cos(rad))


def _back_face_line(item: FurnitureItem) -> LineString:
    """
    Return the 2-D LineString of the furniture's back face (−Z edge before
    rotation), projected onto the XZ floor plane.
    """
    hw = item.width / 2
    hd = item.depth / 2
    # Back face at yaw=0 is the −Z edge: from (−hw, −hd) to (+hw, −hd)
    p1 = (-hw, -hd)
    p2 = (+hw, -hd)
    # Clockwise rotation in XZ plane: x' = x*cos(a) - z*sin(a), z' = x*sin(a) + z*cos(a)
    rad = math.radians(item.yaw_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)
    def xform(px: float, pz: float) -> tuple[float, float]:
        return (
            item.x + px * cos_a - pz * sin_a,
            item.z + px * sin_a + pz * cos_a,
        )
    return LineString([xform(*p1), xform(*p2)])


def check_walkway_clearance(
    room: RoomShell, furniture: list[FurnitureItem]
) -> list[Violation]:
    """
    Beds and dining tables must have ≥ MIN_WALKWAY_M free space on their
    **open** (non-wall) sides.

    A side is classified as "wall-adjacent" if the probe from the furniture
    edge hits the room boundary within MIN_WALKWAY_M.  Wall-adjacent sides
    are exempt (corner-placed beds touching 2 walls are fine).

    Violation triggers when **every non-wall side** is blocked by other
    furniture, or when there are **zero** open sides with sufficient
    clearance.
    """
    violations: list[Violation] = []
    floor = _floor_polygon(room)

    for item in furniture:
        if item.category not in CLEARANCE_REQUIRED_CATEGORIES:
            continue

        fp = _furniture_footprint(item)
        others = _other_furniture_union(furniture, item.id)

        # Probe 4 cardinal sides (front/back/left/right relative to item yaw)
        # plus 4 diagonals = 8 total.  We group into 4 "sides" of 2 probes each.
        cx, cz = item.x, item.z
        max_dim = max(item.width, item.depth)
        probe_len = max_dim / 2 + MIN_WALKWAY_M + 0.5

        # 4 cardinal directions: 0°, 90°, 180°, 270° (relative to item yaw)
        side_labels = ["front", "right", "back", "left"]
        side_wall_adjacent: list[bool] = []
        side_blocked: list[bool] = []

        for side_idx, base_angle in enumerate([0, 90, 180, 270]):
            rad = math.radians(base_angle + item.yaw_deg)
            dx = math.cos(rad) * probe_len
            dz = math.sin(rad) * probe_len
            probe_line = LineString([(cx, cz), (cx + dx, cz + dz)])

            fp_exit = fp.boundary.intersection(probe_line)
            if fp_exit.is_empty:
                side_wall_adjacent.append(False)
                side_blocked.append(False)
                continue

            if fp_exit.geom_type == "Point":
                exit_pt = fp_exit
            elif fp_exit.geom_type == "MultiPoint":
                from shapely.geometry import Point as _Pt
                exit_pt = min(fp_exit.geoms, key=lambda p: p.distance(_Pt(cx, cz)))
            else:
                side_wall_adjacent.append(False)
                side_blocked.append(False)
                continue

            wall_dist = floor.boundary.distance(exit_pt)
            is_wall_adj = wall_dist < MIN_WALKWAY_M
            side_wall_adjacent.append(is_wall_adj)

            if is_wall_adj:
                # Wall-adjacent → exempt from furniture-clearance check
                side_blocked.append(False)
            else:
                if not others.is_empty:
                    furn_dist = others.distance(exit_pt)
                    side_blocked.append(furn_dist < MIN_WALKWAY_M)
                else:
                    side_blocked.append(False)

        # Count open (non-wall) sides that have adequate clearance
        open_sides = sum(
            1 for wa, bl in zip(side_wall_adjacent, side_blocked)
            if not wa and not bl
        )
        non_wall_sides = sum(1 for wa in side_wall_adjacent if not wa)

        # Violation if ALL non-wall sides are blocked (or the item is hemmed
        # in by walls on all 4 sides, which means zero non-wall sides — but
        # that's geometrically impossible for beds).
        if non_wall_sides > 0 and open_sides == 0:
            violations.append(Violation(
                rule="walkway_clearance",
                item_ids=[item.id],
                message=(
                    f"{item.category.value} '{item.id}' has 0/{non_wall_sides} open sides "
                    f"with >= {MIN_WALKWAY_M}m clearance (wall-adjacent sides are exempt)."
                ),
            ))
        elif non_wall_sides == 0:
            # All 4 sides are wall-adjacent → check if ANY gap is >= MIN_WALKWAY
            # (extremely tight room)
            min_wall_gap = float("inf")
            for base_angle in [0, 90, 180, 270]:
                rad = math.radians(base_angle + item.yaw_deg)
                dx = math.cos(rad) * probe_len
                dz = math.sin(rad) * probe_len
                probe_line = LineString([(cx, cz), (cx + dx, cz + dz)])
                fp_exit = fp.boundary.intersection(probe_line)
                if fp_exit.is_empty:
                    continue
                if fp_exit.geom_type == "Point":
                    exit_pt = fp_exit
                elif fp_exit.geom_type == "MultiPoint":
                    from shapely.geometry import Point as _Pt
                    exit_pt = min(fp_exit.geoms, key=lambda p: p.distance(_Pt(cx, cz)))
                else:
                    continue
                min_wall_gap = min(min_wall_gap, floor.boundary.distance(exit_pt))
            if min_wall_gap < MIN_WALKWAY_M:
                violations.append(Violation(
                    rule="walkway_clearance",
                    item_ids=[item.id],
                    message=(
                        f"{item.category.value} '{item.id}' is hemmed in by walls on all "
                        f"sides with min gap {min_wall_gap:.2f}m < {MIN_WALKWAY_M}m."
                    ),
                ))

    return violations


def check_wall_anchor(
    room: RoomShell, furniture: list[FurnitureItem]
) -> list[Violation]:
    """
    Wall-anchored categories must satisfy BOTH conditions for at least one wall:
      1. **Proximity** — the item's back face is within WALL_SNAP_TOLERANCE_M of
         the wall line.
      2. **Normal alignment** — the item's back-face outward normal is roughly
         anti-parallel to the wall's inward normal (dot product ≤ −0.7, i.e.
         within ~45° of facing the wall).

    This prevents a wardrobe that is *near* a wall but rotated 90° (back face
    parallel to the wall instead of against it) from passing.
    """
    violations: list[Violation] = []
    wall_lines = _wall_lines(room)

    # Precompute wall inward normals from room.walls (if available) or from
    # edge perpendiculars.
    wall_normals: list[tuple[float, float]] = []
    if room.walls:
        wall_normals = [w.normal_xz for w in room.walls]
    else:
        # Derive from floor polygon edges
        coords = list(room.floor_polygon_xz)
        if coords[0] != coords[-1]:
            coords.append(coords[0])
        for i in range(len(coords) - 1):
            dx = coords[i + 1][0] - coords[i][0]
            dz = coords[i + 1][1] - coords[i][1]
            length = math.hypot(dx, dz)
            if length > 1e-9:
                # Inward normal for CCW polygon: rotate edge 90° CCW → (-dz, dx)
                wall_normals.append((-dz / length, dx / length))
            else:
                wall_normals.append((0.0, 0.0))

    for item in furniture:
        if item.category not in WALL_ANCHORED_CATEGORIES:
            continue

        back_face = _back_face_line(item)
        back_normal = _compute_back_face_normal(item)

        anchored = False
        for wl, wn in zip(wall_lines, wall_normals):
            # 1. Proximity: back face within tolerance of this wall line
            dist = back_face.distance(wl)
            if dist > WALL_SNAP_TOLERANCE_M:
                continue
            # 2. Normal alignment: back-face normal vs wall inward normal.
            #    The back face outward normal should be anti-parallel to the
            #    wall's inward normal (they point toward each other).
            #    dot ≤ -0.7 ≈ within 45°.
            dot = back_normal[0] * wn[0] + back_normal[1] * wn[1]
            if dot <= -0.7:
                anchored = True
                break

        if not anchored:
            violations.append(Violation(
                rule="wall_anchor",
                item_ids=[item.id],
                message=(
                    f"{item.category.value} '{item.id}' back face is not properly "
                    f"anchored against any wall (requires proximity ≤ {WALL_SNAP_TOLERANCE_M}m "
                    f"AND back-face normal aligned with wall inward normal)."
                ),
            ))
    return violations


def check_height_bounds(
    room: RoomShell, furniture: list[FurnitureItem]
) -> list[Violation]:
    """Furniture must not exceed the ceiling height."""
    violations: list[Violation] = []
    for item in furniture:
        top = item.y + item.height
        if top > room.ceiling_height + 0.01:  # 1 cm tolerance
            violations.append(Violation(
                rule="height_bounds",
                item_ids=[item.id],
                message=(
                    f"{item.category.value} '{item.id}' top at {top:.2f}m exceeds "
                    f"ceiling at {room.ceiling_height:.2f}m."
                ),
            ))
    return violations


# ── Main entry point ──────────────────────────────────────────────

def verify_scene(scene: SceneGraph) -> VerificationResult:
    """
    Run ALL geometry checks and return a VerificationResult.

    Usage in the retry loop::

        result = verify_scene(scene)
        if not result.passed:
            inject result.summary() into the LLM prompt and retry.
    """
    violations: list[Violation] = []

    violations.extend(check_room_bounds(scene.room, scene.furniture))
    violations.extend(check_pairwise_collisions(scene.furniture))
    violations.extend(check_door_swing(scene.room, scene.furniture))
    violations.extend(check_window_overlap(scene.room, scene.furniture))
    violations.extend(check_walkway_clearance(scene.room, scene.furniture))
    violations.extend(check_wall_anchor(scene.room, scene.furniture))
    violations.extend(check_height_bounds(scene.room, scene.furniture))

    return VerificationResult(
        passed=len(violations) == 0,
        violations=violations,
    )
