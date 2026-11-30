"""
Test suite for pipelines.stage2_layout.dataset_prep.
Tests data parsing, commercial filtering, and ChatML conversion.
"""

from __future__ import annotations

import json
import pytest

from shared.schemas import FurnitureCategory, OpeningKind
from pipelines.stage2_layout.dataset_prep import (
    _category_from_str,
    _parse_room,
    _parse_furniture,
    _to_chatml,
)


class TestDatasetPrepParsing:
    def test_category_mapping(self):
        assert _category_from_str("wardrobe") == FurnitureCategory.WARDROBE
        assert _category_from_str("closet") == FurnitureCategory.WARDROBE
        assert _category_from_str("bed") == FurnitureCategory.BED
        assert _category_from_str("night_stand") == FurnitureCategory.NIGHTSTAND
        assert _category_from_str("sofa") == FurnitureCategory.SOFA
        assert _category_from_str("couch") == FurnitureCategory.SOFA
        assert _category_from_str("unknown_xyz") == FurnitureCategory.OTHER

    def test_parse_valid_room(self):
        raw_sample = {
            "id": "room_001",
            "floor_polygon": [[0.0, 0.0], [5.0, 0.0], [5.0, 4.0], [0.0, 4.0]],
            "ceiling_height": 2.8,
            "openings": [
                {
                    "type": "door",
                    "wall_index": 0,
                    "center": [2.5, 1.05, 0.0],
                    "width": 0.9,
                    "height": 2.1,
                }
            ],
        }
        room = _parse_room(raw_sample)
        assert room is not None
        assert room.room_id == "room_001"
        assert room.ceiling_height == 2.8
        assert len(room.walls) == 4
        assert len(room.openings) == 1
        assert room.openings[0].kind == OpeningKind.DOOR

    def test_parse_invalid_room_returns_none(self):
        raw_sample = {
            "id": "bad_room",
            "floor_polygon": [[0.0, 0.0]],  # Not enough points
        }
        assert _parse_room(raw_sample) is None

    def test_parse_furniture(self):
        raw_sample = {
            "objects": [
                {
                    "category": "bed",
                    "style_tags": ["modern", "minimalist"],
                    "x": 2.5,
                    "y": 0.0,
                    "z": 1.0,
                    "width": 1.8,
                    "depth": 2.0,
                    "height": 0.6,
                    "yaw_deg": 0.0,
                },
                {
                    "category": "wardrobe",
                    "x": 0.3,
                    "z": 2.0,
                    "width": 1.2,
                    "depth": 0.6,
                    "height": 2.2,
                    "yaw_deg": 270.0,
                },
            ]
        }
        items = _parse_furniture(raw_sample)
        assert len(items) == 2
        assert items[0].category == FurnitureCategory.BED
        assert items[0].style_tags == ["modern", "minimalist"]
        assert items[1].category == FurnitureCategory.WARDROBE
        assert items[1].yaw_deg == 270.0

    def test_to_chatml(self):
        raw_room = {
            "id": "room_chatml",
            "floor_polygon": [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]],
            "ceiling_height": 2.8,
        }
        room = _parse_room(raw_room)
        assert room is not None
        items = _parse_furniture({
            "objects": [
                {
                    "category": "chair",
                    "style_tags": ["oak"],
                    "x": 2.0,
                    "y": 0.0,
                    "z": 2.0,
                    "width": 0.5,
                    "depth": 0.5,
                    "height": 0.8,
                    "yaw_deg": 45.0,
                }
            ]
        })
        chatml = _to_chatml(room, items)
        assert "messages" in chatml
        assert len(chatml["messages"]) == 3
        roles = [m["role"] for m in chatml["messages"]]
        assert roles == ["system", "user", "assistant"]

        # Assistant content must parse back into valid JSON
        assistant_json = json.loads(chatml["messages"][2]["content"])
        assert len(assistant_json) == 1
        assert assistant_json[0]["category"] == "chair"
        assert assistant_json[0]["yaw_deg"] == 45.0
