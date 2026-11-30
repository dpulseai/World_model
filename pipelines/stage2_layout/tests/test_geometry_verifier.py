"""
Test suite for the Stage 2 deterministic geometry verifier.

Covers every rule:
  - room_bounds          (furniture outside floor polygon)
  - pairwise_collision   (two items overlapping)
  - door_swing           (item in door arc)
  - window_overlap       (item blocking a window)
  - walkway_clearance    (bed/table hemmed in)
  - wall_anchor          (wardrobe/tv_unit floating mid-room)
  - height_bounds        (furniture taller than ceiling)
  - happy path           (valid layout passes all checks)
"""

from __future__ import annotations

import math

import pytest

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
from pipelines.stage2_layout.geometry_verifier import (
    MIN_WALKWAY_M,
    WALL_SNAP_TOLERANCE_M,
    VerificationResult,
    verify_scene,
    _furniture_footprint,
)


# ════════════════════════════════════════════════════════════════════
#  Fixtures — a simple 5m × 4m rectangular room
# ════════════════════════════════════════════════════════════════════

def _make_room(
    *,
    width: float = 5.0,
    depth: float = 4.0,
    ceiling: float = 3.0,
    openings: list[Opening] | None = None,
) -> RoomShell:
    """
    A rectangular room with origin at (0,0):

        (0,0)──────(5,0)
          │            │
          │   room     │
          │            │
        (0,4)──────(5,4)

    Y-axis is up; walls run in XZ plane.
    """
    floor = [(0, 0), (width, 0), (width, depth), (0, depth)]
    walls = [
        WallSegment(vertices_xz=[(0, 0), (width, 0)], height=ceiling, normal_xz=(0, 1)),
        WallSegment(vertices_xz=[(width, 0), (width, depth)], height=ceiling, normal_xz=(-1, 0)),
        WallSegment(vertices_xz=[(width, depth), (0, depth)], height=ceiling, normal_xz=(0, -1)),
        WallSegment(vertices_xz=[(0, depth), (0, 0)], height=ceiling, normal_xz=(1, 0)),
    ]
    return RoomShell(
        floor_polygon_xz=floor,
        ceiling_height=ceiling,
        walls=walls,
        openings=openings or [],
    )


def _item(
    category: FurnitureCategory = FurnitureCategory.CHAIR,
    x: float = 2.5,
    z: float = 2.0,
    w: float = 0.5,
    d: float = 0.5,
    h: float = 0.9,
    yaw: float = 0.0,
    item_id: str | None = None,
    y: float = 0.0,
) -> FurnitureItem:
    kw: dict = dict(
        category=category, x=x, z=z, width=w, depth=d, height=h,
        yaw_deg=yaw, y=y,
    )
    if item_id:
        kw["id"] = item_id
    return FurnitureItem(**kw)


def _scene(
    room: RoomShell | None = None,
    furniture: list[FurnitureItem] | None = None,
) -> SceneGraph:
    return SceneGraph(
        room=room or _make_room(),
        furniture=furniture or [],
    )


# ════════════════════════════════════════════════════════════════════
#  Tests
# ════════════════════════════════════════════════════════════════════


class TestHappyPath:
    """A valid layout with everything inside, no overlaps, proper clearance."""

    def test_empty_room_passes(self):
        result = verify_scene(_scene())
        assert result.passed
        assert result.violations == []

    def test_single_chair_centre(self):
        """One small chair in the middle of the room."""
        result = verify_scene(_scene(furniture=[
            _item(FurnitureCategory.CHAIR, x=2.5, z=2.0, w=0.5, d=0.5, h=0.9),
        ]))
        assert result.passed

    def test_valid_bedroom_layout(self):
        """Bed against north wall, wardrobe against west wall, nightstand near bed."""
        room = _make_room(width=5.0, depth=4.0, ceiling=3.0)
        furniture = [
            # Bed: 2.0×1.8m, centered at (2.5, 0.9) — against north wall
            _item(FurnitureCategory.BED, x=2.5, z=0.9, w=2.0, d=1.8, h=0.5, item_id="bed1"),
            # Wardrobe: 1.2×0.6m, against west wall, yaw=270 so back face faces west
            # yaw=270 → back normal = (sin270, −cos270) = (−1, 0); west wall inward = (1,0)
            # dot = −1 ≤ −0.7 ✓;  At yaw=270, width along Z, depth along X
            # half_depth=0.3, x=0.3 → back face at x=0.0 ✓
            _item(FurnitureCategory.WARDROBE, x=0.3, z=2.5, w=1.2, d=0.6, h=2.2,
                  yaw=270.0, item_id="ward1"),
            # Nightstand next to bed
            _item(FurnitureCategory.NIGHTSTAND, x=4.2, z=0.5, w=0.5, d=0.4, h=0.5, item_id="ns1"),
        ]
        result = verify_scene(_scene(room, furniture))
        assert result.passed, result.summary()


class TestRoomBounds:
    """Furniture partially or fully outside the floor polygon."""

    def test_item_half_outside_east_wall(self):
        item = _item(x=5.0, z=2.0, w=1.0, d=0.5)  # extends to x=5.5
        result = verify_scene(_scene(furniture=[item]))
        assert not result.passed
        rules = {v.rule for v in result.violations}
        assert "room_bounds" in rules

    def test_item_fully_outside(self):
        item = _item(x=10.0, z=10.0, w=0.5, d=0.5)
        result = verify_scene(_scene(furniture=[item]))
        assert not result.passed
        assert any(v.rule == "room_bounds" for v in result.violations)

    def test_item_touching_wall_inside(self):
        """Item flush against wall but fully inside — should pass bounds."""
        item = _item(x=0.25, z=2.0, w=0.5, d=0.5)  # left edge at x=0.0
        result = verify_scene(_scene(furniture=[item]))
        bounds_violations = [v for v in result.violations if v.rule == "room_bounds"]
        assert len(bounds_violations) == 0


class TestPairwiseCollision:
    """Two items overlapping on the XZ plane."""

    def test_two_overlapping_chairs(self):
        a = _item(x=2.5, z=2.0, w=1.0, d=1.0, item_id="a")
        b = _item(x=2.8, z=2.0, w=1.0, d=1.0, item_id="b")
        result = verify_scene(_scene(furniture=[a, b]))
        assert not result.passed
        assert any(v.rule == "pairwise_collision" for v in result.violations)

    def test_two_separated_chairs(self):
        a = _item(x=1.0, z=1.0, w=0.5, d=0.5, item_id="a")
        b = _item(x=4.0, z=3.0, w=0.5, d=0.5, item_id="b")
        result = verify_scene(_scene(furniture=[a, b]))
        collision_v = [v for v in result.violations if v.rule == "pairwise_collision"]
        assert len(collision_v) == 0

    def test_rotated_overlap(self):
        """Two items that only collide because one is rotated 45°."""
        a = _item(x=2.5, z=2.0, w=1.0, d=0.3, yaw=0.0, item_id="a")
        b = _item(x=2.5, z=2.0, w=1.0, d=0.3, yaw=90.0, item_id="b")
        # Both centred at same point, perpendicular — will overlap at centre
        result = verify_scene(_scene(furniture=[a, b]))
        assert any(v.rule == "pairwise_collision" for v in result.violations)

    def test_adjacent_no_collision(self):
        """Two items touching edge-to-edge but NOT overlapping."""
        a = _item(x=2.0, z=2.0, w=1.0, d=1.0, item_id="a")
        b = _item(x=3.0, z=2.0, w=1.0, d=1.0, item_id="b")  # left edge at 2.5 == right edge of a
        result = verify_scene(_scene(furniture=[a, b]))
        collision_v = [v for v in result.violations if v.rule == "pairwise_collision"]
        assert len(collision_v) == 0


class TestDoorSwing:
    """Furniture overlapping a door's 90° swing arc."""

    @staticmethod
    def _door_on_south_wall() -> Opening:
        """Door at centre of south wall (z=4.0), swinging inward (arc into room)."""
        # 0.9m-wide door centred at x=2.5, z=4.0.
        # Swing arc: quarter circle radius 0.9m into the room (z < 4.0).
        cx, cz = 2.5, 4.0
        r = 0.9
        # Approximate arc as polygon (fan of triangles)
        pts = [(cx, cz)]
        for deg in range(0, 95, 5):
            rad = math.radians(deg)
            pts.append((cx + r * math.sin(rad), cz - r * math.cos(rad)))
        pts.append((cx, cz))
        return Opening(
            kind=OpeningKind.DOOR,
            wall_index=2,
            center=Vec3(x=cx, y=1.05, z=cz),
            width=0.9,
            height=2.1,
            swing_arc_xz=pts,
        )

    def test_chair_in_swing_arc(self):
        door = self._door_on_south_wall()
        room = _make_room(openings=[door])
        # Place a chair right inside the arc
        chair = _item(x=2.7, z=3.5, w=0.5, d=0.5, item_id="blocker")
        result = verify_scene(_scene(room, [chair]))
        assert not result.passed
        assert any(v.rule == "door_swing" for v in result.violations)

    def test_chair_outside_swing_arc(self):
        door = self._door_on_south_wall()
        room = _make_room(openings=[door])
        # Place chair far from the door
        chair = _item(x=1.0, z=1.0, w=0.5, d=0.5, item_id="safe")
        result = verify_scene(_scene(room, [chair]))
        swing_v = [v for v in result.violations if v.rule == "door_swing"]
        assert len(swing_v) == 0


class TestWindowOverlap:
    """Furniture blocking a window zone."""

    @staticmethod
    def _window_on_east_wall() -> Opening:
        return Opening(
            kind=OpeningKind.WINDOW,
            wall_index=1,
            center=Vec3(x=5.0, y=1.5, z=2.0),
            width=1.2,
            height=1.2,
        )

    def test_bookshelf_blocks_window(self):
        window = self._window_on_east_wall()
        room = _make_room(openings=[window])
        # Tall bookshelf right at the window
        shelf = _item(
            FurnitureCategory.BOOKSHELF, x=4.75, z=2.0, w=0.5, d=1.0, h=1.8,
            item_id="shelf1",
        )
        result = verify_scene(_scene(room, [shelf]))
        assert any(v.rule == "window_overlap" for v in result.violations)

    def test_low_table_under_window_ok(self):
        """A table whose top is below the window sill — no violation."""
        window = self._window_on_east_wall()  # centre.y=1.5, h=1.2 → bottom=0.9m
        room = _make_room(openings=[window])
        table = _item(
            FurnitureCategory.SIDE_TABLE, x=4.85, z=2.0, w=0.3, d=0.4, h=0.5,
            item_id="lowtable",
        )
        # table top at 0.5m < window bottom at 0.9m → should pass window_overlap
        result = verify_scene(_scene(room, [table]))
        window_v = [v for v in result.violations if v.rule == "window_overlap"]
        assert len(window_v) == 0


class TestWalkwayClearance:
    """Beds and dining tables must have ≥ 0.75m clearance on open sides."""

    def test_bed_hemmed_in(self):
        """Bed surrounded by walls on all sides with < 0.75m gap."""
        room = _make_room(width=3.0, depth=3.0, ceiling=3.0)
        bed = _item(FurnitureCategory.BED, x=1.5, z=1.5, w=2.0, d=2.0, h=0.5, item_id="bed")
        # Bed fills almost the entire 3×3 room (2×2 bed in 3×3 room = 0.5m gap < 0.75m)
        result = verify_scene(_scene(room, [bed]))
        assert any(v.rule == "walkway_clearance" for v in result.violations)

    def test_bed_with_enough_space(self):
        """Bed in a large room — plenty of clearance."""
        room = _make_room(width=6.0, depth=5.0, ceiling=3.0)
        bed = _item(FurnitureCategory.BED, x=3.0, z=2.5, w=1.6, d=2.0, h=0.5, item_id="bed")
        result = verify_scene(_scene(room, [bed]))
        clearance_v = [v for v in result.violations if v.rule == "walkway_clearance"]
        assert len(clearance_v) == 0

    def test_dining_table_blocked(self):
        """Dining table hemmed in by chairs on all sides leaving no passage."""
        room = _make_room(width=3.0, depth=3.0, ceiling=3.0)
        table = _item(
            FurnitureCategory.DINING_TABLE, x=1.5, z=1.5, w=1.4, d=1.4, h=0.75,
            item_id="dtable",
        )
        # Pack 4 chairs tight around the table, filling the remaining space
        chairs = [
            _item(FurnitureCategory.CHAIR, x=0.3, z=1.5, w=0.5, d=0.5, h=0.9, item_id="c1"),
            _item(FurnitureCategory.CHAIR, x=2.7, z=1.5, w=0.5, d=0.5, h=0.9, item_id="c2"),
            _item(FurnitureCategory.CHAIR, x=1.5, z=0.3, w=0.5, d=0.5, h=0.9, item_id="c3"),
            _item(FurnitureCategory.CHAIR, x=1.5, z=2.7, w=0.5, d=0.5, h=0.9, item_id="c4"),
        ]
        result = verify_scene(_scene(room, [table, *chairs]))
        clearance_v = [v for v in result.violations if v.rule == "walkway_clearance"]
        assert len(clearance_v) > 0

    def test_corner_bed_two_walls_open_sides_clear(self):
        """
        Bed in a corner (2 sides against walls) but the 2 open sides have
        ≥ 0.75m clearance — should PASS.
        """
        room = _make_room(width=5.0, depth=5.0, ceiling=3.0)
        # 1.6×2.0 bed in the (0,0) corner.  Back against z=0 wall, left against x=0 wall.
        bed = _item(
            FurnitureCategory.BED, x=0.8, z=1.0, w=1.6, d=2.0, h=0.5, item_id="corner_bed",
        )
        result = verify_scene(_scene(room, [bed]))
        clearance_v = [v for v in result.violations if v.rule == "walkway_clearance"]
        assert len(clearance_v) == 0, (
            f"Corner bed with open sides clear should pass, got: "
            + "; ".join(v.message for v in clearance_v)
        )

    def test_corner_bed_open_sides_blocked(self):
        """
        Bed in a corner (2 wall sides) but the 2 open sides are blocked by
        furniture — should FAIL.
        """
        room = _make_room(width=4.0, depth=4.0, ceiling=3.0)
        bed = _item(
            FurnitureCategory.BED, x=0.8, z=1.0, w=1.6, d=2.0, h=0.5, item_id="corner_bed",
        )
        # Block the two open sides with large furniture right up against the bed
        blockers = [
            _item(FurnitureCategory.WARDROBE, x=1.9, z=1.0, w=0.6, d=2.0, h=2.2, item_id="b1"),
            _item(FurnitureCategory.DRESSER, x=0.8, z=2.3, w=1.6, d=0.6, h=0.8, item_id="b2"),
        ]
        result = verify_scene(_scene(room, [bed, *blockers]))
        clearance_v = [v for v in result.violations if v.rule == "walkway_clearance"]
        assert len(clearance_v) > 0


class TestWallAnchor:
    """Wall-anchored items must have back face flush AND aligned with wall normal."""

    def test_wardrobe_floating_mid_room(self):
        wardrobe = _item(
            FurnitureCategory.WARDROBE, x=2.5, z=2.0, w=1.2, d=0.6, h=2.2,
            item_id="ward_float",
        )
        result = verify_scene(_scene(furniture=[wardrobe]))
        assert any(v.rule == "wall_anchor" for v in result.violations)

    def test_wardrobe_against_wall(self):
        """Wardrobe pushed flush against the north wall (z=0), back face facing wall."""
        wardrobe = _item(
            FurnitureCategory.WARDROBE, x=2.5, z=0.3, w=1.2, d=0.6, h=2.2,
            item_id="ward_wall",
        )
        # depth=0.6 → half-depth=0.3, z=0.3 → back face at z=0.0 (the wall)
        # yaw=0 → back face normal = (0, -1), north wall inward normal = (0, 1)
        # dot = -1 ≤ -0.7 ✓
        result = verify_scene(_scene(furniture=[wardrobe]))
        anchor_v = [v for v in result.violations if v.rule == "wall_anchor"]
        assert len(anchor_v) == 0

    def test_tv_unit_slightly_off_wall(self):
        """TV unit 10cm off the wall — should fail (> 5cm tolerance)."""
        tv = _item(
            FurnitureCategory.TV_UNIT, x=2.5, z=0.4, w=1.5, d=0.4, h=0.5,
            item_id="tv_off",
        )
        # depth=0.4 → half-depth=0.2, z=0.4 → back face at z=0.2 (10cm from wall at z=0)
        result = verify_scene(_scene(furniture=[tv]))
        anchor_v = [v for v in result.violations if v.rule == "wall_anchor"]
        assert len(anchor_v) == 1

    def test_wardrobe_near_wall_but_rotated_90(self):
        """
        Wardrobe close to north wall BUT rotated 90° so its back face is
        parallel to the wall (facing east, not into the wall). Should FAIL
        because the back-face normal doesn't align with the wall's inward
        normal.
        """
        wardrobe = _item(
            FurnitureCategory.WARDROBE, x=2.5, z=0.3, w=1.2, d=0.6, h=2.2,
            yaw=90.0, item_id="ward_rotated",
        )
        # yaw=90 → back face normal = (sin(90°), −cos(90°)) = (1, 0)
        # North wall (z=0) inward normal = (0, 1) → dot = 0 (not ≤ -0.7)
        result = verify_scene(_scene(furniture=[wardrobe]))
        anchor_v = [v for v in result.violations if v.rule == "wall_anchor"]
        assert len(anchor_v) == 1, (
            "Wardrobe near wall but rotated 90° — back face not aligned, should fail."
        )

    def test_wardrobe_against_east_wall_yaw_90(self):
        """
        Wardrobe against the east wall (x=5), rotated 90° so its back face
        faces the wall. Should PASS.
        """
        # yaw=90 → back face normal = (1, 0).  East wall inward normal = (-1, 0).
        # dot = -1 ≤ -0.7 ✓
        # At yaw=90, width/depth swap: a 1.2×0.6 item becomes 0.6 wide × 1.2 deep
        # visually.  Back face at yaw=90 faces +X.  Place so right edge ≈ x=5.
        wardrobe = _item(
            FurnitureCategory.WARDROBE, x=4.7, z=2.0, w=1.2, d=0.6, h=2.2,
            yaw=90.0, item_id="ward_east",
        )
        result = verify_scene(_scene(furniture=[wardrobe]))
        anchor_v = [v for v in result.violations if v.rule == "wall_anchor"]
        assert len(anchor_v) == 0, (
            "Wardrobe against east wall with correct yaw should pass."
        )

    def test_chair_mid_room_no_anchor_needed(self):
        """Chairs are NOT wall-anchored — should pass even if mid-room."""
        chair = _item(FurnitureCategory.CHAIR, x=2.5, z=2.0, w=0.5, d=0.5, h=0.9)
        result = verify_scene(_scene(furniture=[chair]))
        anchor_v = [v for v in result.violations if v.rule == "wall_anchor"]
        assert len(anchor_v) == 0


class TestHeightBounds:
    """Furniture must not exceed ceiling height."""

    def test_tall_bookshelf_exceeds_ceiling(self):
        room = _make_room(ceiling=2.5)
        shelf = _item(
            FurnitureCategory.BOOKSHELF, x=0.3, z=2.0, w=0.6, d=0.8, h=2.6,
            item_id="tallshelf",
        )
        result = verify_scene(_scene(room, [shelf]))
        assert any(v.rule == "height_bounds" for v in result.violations)

    def test_normal_height_ok(self):
        room = _make_room(ceiling=3.0)
        shelf = _item(
            FurnitureCategory.BOOKSHELF, x=0.3, z=2.0, w=0.6, d=0.8, h=2.2,
            item_id="okshelf",
        )
        result = verify_scene(_scene(room, [shelf]))
        height_v = [v for v in result.violations if v.rule == "height_bounds"]
        assert len(height_v) == 0


class TestFootprintRotation:
    """Verify that yaw rotation produces correct oriented bounding boxes."""

    def test_90_degree_rotation_swaps_axes(self):
        item = _item(x=2.0, z=2.0, w=2.0, d=1.0, yaw=90.0)
        fp = _furniture_footprint(item)
        bounds = fp.bounds  # (minx, miny, maxx, maxy) in Shapely
        # After 90° rotation a 2.0×1.0 rect becomes 1.0×2.0
        x_extent = bounds[2] - bounds[0]
        z_extent = bounds[3] - bounds[1]
        assert abs(x_extent - 1.0) < 0.01
        assert abs(z_extent - 2.0) < 0.01


class TestSummary:
    """VerificationResult.summary() output."""

    def test_pass_message(self):
        result = verify_scene(_scene())
        assert "✅" in result.summary()

    def test_fail_message(self):
        item = _item(x=10.0, z=10.0, w=1.0, d=1.0)
        result = verify_scene(_scene(furniture=[item]))
        assert "❌" in result.summary()
        assert "room_bounds" in result.summary()


class TestMultipleViolations:
    """Ensure multiple independent violations are all reported."""

    def test_overlap_and_out_of_bounds(self):
        a = _item(x=2.5, z=2.0, w=1.0, d=1.0, item_id="a")
        b = _item(x=2.5, z=2.0, w=1.0, d=1.0, item_id="b")  # same position → collision
        c = _item(x=10.0, z=10.0, w=0.5, d=0.5, item_id="c")  # out of bounds
        result = verify_scene(_scene(furniture=[a, b, c]))
        assert not result.passed
        rules = {v.rule for v in result.violations}
        assert "pairwise_collision" in rules
        assert "room_bounds" in rules


class TestEdgeCases:
    """Corner cases and numerical robustness."""

    def test_l_shaped_room(self):
        """Non-rectangular L-shaped floor polygon."""
        floor = [
            (0, 0), (4, 0), (4, 2), (2, 2), (2, 4), (0, 4),
        ]
        room = RoomShell(
            floor_polygon_xz=floor,
            ceiling_height=3.0,
            walls=[],
            openings=[],
        )
        # Chair inside the L — should pass
        chair = _item(x=1.0, z=1.0, w=0.5, d=0.5, item_id="in_L")
        result = verify_scene(_scene(room, [chair]))
        bounds_v = [v for v in result.violations if v.rule == "room_bounds"]
        assert len(bounds_v) == 0

        # Chair in the missing quadrant (3.0, 3.0) — should fail
        bad = _item(x=3.0, z=3.0, w=0.5, d=0.5, item_id="outside_L")
        result2 = verify_scene(_scene(room, [bad]))
        assert any(v.rule == "room_bounds" for v in result2.violations)

    def test_zero_furniture_passes(self):
        assert verify_scene(_scene(furniture=[])).passed
