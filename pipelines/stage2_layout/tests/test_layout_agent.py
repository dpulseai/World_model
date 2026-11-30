"""
Test suite for the layout_agent neuro-symbolic retry loop.

Uses MockBackend to simulate LLM responses and verify:
  1. Happy path: valid layout on first attempt.
  2. Retry loop: first attempt has violations → agent retries with error
     feedback → second attempt passes.
  3. All retries fail: agent returns verified=False after max attempts.
  4. Parse error handling: LLM returns garbage → agent retries.
  5. Violation feedback injection: retry prompt contains the exact
     violation summary from the verifier.
"""

from __future__ import annotations

import json
import math

import pytest

from shared.schemas import (
    FurnitureCategory,
    Opening,
    OpeningKind,
    RoomShell,
    Vec3,
    WallSegment,
)
from pipelines.stage2_layout.layout_agent import (
    LayoutAgent,
    MockBackend,
    _extract_json_array,
    _parse_furniture_list,
)


# ════════════════════════════════════════════════════════════════════
#  Fixtures
# ════════════════════════════════════════════════════════════════════

def _make_room(
    width: float = 5.0, depth: float = 4.0, ceiling: float = 3.0,
) -> RoomShell:
    floor = [(0, 0), (width, 0), (width, depth), (0, depth)]
    walls = [
        WallSegment(vertices_xz=[(0, 0), (width, 0)], height=ceiling, normal_xz=(0, 1)),
        WallSegment(vertices_xz=[(width, 0), (width, depth)], height=ceiling, normal_xz=(-1, 0)),
        WallSegment(vertices_xz=[(width, depth), (0, depth)], height=ceiling, normal_xz=(0, -1)),
        WallSegment(vertices_xz=[(0, depth), (0, 0)], height=ceiling, normal_xz=(1, 0)),
    ]
    return RoomShell(
        floor_polygon_xz=floor, ceiling_height=ceiling, walls=walls, openings=[],
    )


def _valid_furniture_json() -> str:
    """A simple valid layout: one chair in the centre of a 5×4 room."""
    return json.dumps([
        {
            "category": "chair",
            "style_tags": ["modern"],
            "x": 2.5, "y": 0.0, "z": 2.0,
            "width": 0.5, "depth": 0.5, "height": 0.9,
            "yaw_deg": 0.0,
        }
    ])


def _colliding_furniture_json() -> str:
    """Two chairs at the exact same position → pairwise_collision."""
    return json.dumps([
        {
            "category": "chair", "style_tags": [],
            "x": 2.5, "y": 0.0, "z": 2.0,
            "width": 1.0, "depth": 1.0, "height": 0.9, "yaw_deg": 0.0,
        },
        {
            "category": "chair", "style_tags": [],
            "x": 2.5, "y": 0.0, "z": 2.0,
            "width": 1.0, "depth": 1.0, "height": 0.9, "yaw_deg": 0.0,
        },
    ])


def _out_of_bounds_furniture_json() -> str:
    """Chair placed outside the room."""
    return json.dumps([
        {
            "category": "chair", "style_tags": [],
            "x": 10.0, "y": 0.0, "z": 10.0,
            "width": 0.5, "depth": 0.5, "height": 0.9, "yaw_deg": 0.0,
        },
    ])


# ════════════════════════════════════════════════════════════════════
#  Unit Tests — JSON extraction
# ════════════════════════════════════════════════════════════════════

class TestJsonExtraction:
    def test_plain_json_array(self):
        result = _extract_json_array('[{"x": 1}]')
        assert result == [{"x": 1}]

    def test_markdown_fenced(self):
        text = "Here is the layout:\n```json\n[{\"x\": 1}]\n```\nDone."
        result = _extract_json_array(text)
        assert result == [{"x": 1}]

    def test_no_array_raises(self):
        with pytest.raises(ValueError, match="No JSON array"):
            _extract_json_array("Sorry, I can't do that.")


# ════════════════════════════════════════════════════════════════════
#  Integration Tests — Retry loop
# ════════════════════════════════════════════════════════════════════

class TestLayoutAgentHappyPath:
    def test_valid_first_attempt(self):
        """LLM returns a valid layout on the first call → verified=True, 1 attempt."""
        mock = MockBackend(responses=[_valid_furniture_json()])
        agent = LayoutAgent(backend=mock, max_retries=3)
        room = _make_room()

        result = agent.plan(room, "Modern living room")

        assert result.scene.verified is True
        assert result.attempts == 1
        assert result.final_verification.passed
        assert len(result.all_violations) == 0
        assert mock.call_count == 1


class TestLayoutAgentRetry:
    def test_retry_fixes_violation(self):
        """
        First attempt: colliding furniture → violation.
        Second attempt: valid layout → passes.
        """
        mock = MockBackend(responses=[
            _colliding_furniture_json(),  # Attempt 1: collisions
            _valid_furniture_json(),      # Attempt 2: fixed
        ])
        agent = LayoutAgent(backend=mock, max_retries=3)
        room = _make_room()

        result = agent.plan(room, "Bedroom")

        assert result.scene.verified is True
        assert result.attempts == 2
        assert mock.call_count == 2
        assert len(result.all_violations) == 1  # 1 failed attempt recorded

    def test_violation_feedback_injected_in_retry_prompt(self):
        """The retry prompt must contain the violation summary."""
        mock = MockBackend(responses=[
            _out_of_bounds_furniture_json(),  # Attempt 1: out of bounds
            _valid_furniture_json(),          # Attempt 2: fixed
        ])
        agent = LayoutAgent(backend=mock, max_retries=3)
        room = _make_room()

        agent.plan(room, "Office")

        # Check that the second call's messages contain the violation feedback
        assert mock.call_count == 2
        second_call_messages = mock.call_history[1]
        # The last user message should contain the violation feedback
        last_user_msg = [m for m in second_call_messages if m["role"] == "user"][-1]
        assert "PREVIOUS ATTEMPT FAILED" in last_user_msg["content"]
        assert "room_bounds" in last_user_msg["content"]

    def test_all_retries_exhausted(self):
        """
        All 3 attempts return colliding furniture → verified=False.
        """
        mock = MockBackend(responses=[
            _colliding_furniture_json(),
            _colliding_furniture_json(),
            _colliding_furniture_json(),
        ])
        agent = LayoutAgent(backend=mock, max_retries=3)
        room = _make_room()

        result = agent.plan(room, "Dining room")

        assert result.scene.verified is False
        assert result.attempts == 3
        assert not result.final_verification.passed
        assert len(result.all_violations) == 3


class TestLayoutAgentParseErrors:
    def test_garbage_then_valid(self):
        """
        First response is not JSON → parse error → retry.
        Second response is valid → passes.
        """
        mock = MockBackend(responses=[
            "I'm not sure what you want, here's some text.",
            _valid_furniture_json(),
        ])
        agent = LayoutAgent(backend=mock, max_retries=3)
        room = _make_room()

        result = agent.plan(room, "Living room")

        assert result.scene.verified is True
        assert result.attempts == 2
        assert mock.call_count == 2
        # First attempt should be recorded as a parse error
        assert "Parse error" in result.all_violations[0]

    def test_markdown_wrapped_json(self):
        """LLM wraps JSON in markdown fences — should still parse."""
        wrapped = f"```json\n{_valid_furniture_json()}\n```"
        mock = MockBackend(responses=[wrapped])
        agent = LayoutAgent(backend=mock, max_retries=3)
        room = _make_room()

        result = agent.plan(room, "Kitchen")

        assert result.scene.verified is True
        assert result.attempts == 1


class TestLayoutAgentEmptyRoom:
    def test_empty_furniture_valid(self):
        """An empty furniture list is technically valid (passes all checks)."""
        mock = MockBackend(responses=["[]"])
        agent = LayoutAgent(backend=mock, max_retries=3)
        room = _make_room()

        result = agent.plan(room, "Empty room")

        assert result.scene.verified is True
        assert len(result.scene.furniture) == 0


class TestLayoutAgentMultipleViolationTypes:
    def test_out_of_bounds_then_collision_then_valid(self):
        """
        Attempt 1: out-of-bounds → retry with feedback.
        Attempt 2: collision → retry with new feedback.
        Attempt 3: valid → pass.
        """
        mock = MockBackend(responses=[
            _out_of_bounds_furniture_json(),
            _colliding_furniture_json(),
            _valid_furniture_json(),
        ])
        agent = LayoutAgent(backend=mock, max_retries=3)
        room = _make_room()

        result = agent.plan(room, "Studio apartment")

        assert result.scene.verified is True
        assert result.attempts == 3
        assert len(result.all_violations) == 2
        assert "room_bounds" in result.all_violations[0]
        assert "pairwise_collision" in result.all_violations[1]
