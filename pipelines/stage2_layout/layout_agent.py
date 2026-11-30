"""
pipelines.stage2_layout.layout_agent
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Neuro-symbolic inference wrapper for the layout planner.

Takes a RoomShell + user prompt → calls LLM (vLLM / Ollama / local) →
parses output as a list of FurnitureItem → validates with the
deterministic geometry verifier → if violations, injects error summary
into the prompt and retries (max 3 attempts).

Usage
-----
    from pipelines.stage2_layout.layout_agent import LayoutAgent

    agent = LayoutAgent(backend="ollama", model="qwen2.5:7b")
    scene = agent.plan(room_shell, "Modern bedroom for a couple")
    assert scene.verified
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from shared.schemas import (
    FurnitureCategory,
    FurnitureItem,
    RoomShell,
    SceneGraph,
)
from pipelines.stage2_layout.geometry_verifier import VerificationResult, verify_scene

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
#  Constants
# ---------------------------------------------------------------------------

MAX_RETRIES = 3

SYSTEM_PROMPT = (
    "You are an expert interior designer AI. Given a room shell (walls, floor "
    "polygon, openings) and a customer brief, output a JSON array of furniture "
    "placements. Each item must have: category, style_tags, x, y, z, width, "
    "depth, height, yaw_deg. All dimensions in metres.\n\n"
    "Rules:\n"
    "- Zero bounding-box collisions between furniture.\n"
    "- ≥0.75m walkway clearance around beds and dining tables.\n"
    "- No overlap with door swing arcs or window zones.\n"
    "- Wall-anchored items (wardrobes, TV units, bookshelves, dressers) must "
    "have their back face flush against a wall, aligned with the wall's inward "
    "normal.\n"
    "- No furniture may exceed the ceiling height.\n\n"
    "Output ONLY a valid JSON array. No markdown, no explanation."
)


# ---------------------------------------------------------------------------
#  LLM Backend abstraction
# ---------------------------------------------------------------------------

class LLMBackend(ABC):
    """Abstract interface for calling an LLM."""

    @abstractmethod
    def chat(self, messages: list[dict[str, str]]) -> str:
        """Send chat messages and return the assistant response text."""
        ...


class VLLMBackend(LLMBackend):
    """Call a vLLM-served model via OpenAI-compatible API."""

    def __init__(self, base_url: str = "http://localhost:8000/v1", model: str = "default"):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def chat(self, messages: list[dict[str, str]]) -> str:
        import httpx
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            json={"model": self.model, "messages": messages, "temperature": 0.3},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


class OllamaBackend(LLMBackend):
    """Call Ollama's local API."""

    def __init__(self, model: str = "qwen2.5:7b", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")

    def chat(self, messages: list[dict[str, str]]) -> str:
        import httpx
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={"model": self.model, "messages": messages, "stream": False},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]


class MockBackend(LLMBackend):
    """
    For testing: returns pre-programmed responses in sequence.
    After exhausting the queue, returns an empty JSON array.
    """

    def __init__(self, responses: list[str] | None = None):
        self.responses: list[str] = responses or []
        self.call_count = 0
        self.call_history: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]]) -> str:
        self.call_history.append(messages)
        idx = self.call_count
        self.call_count += 1
        if idx < len(self.responses):
            return self.responses[idx]
        return "[]"


# ---------------------------------------------------------------------------
#  Parsing helpers
# ---------------------------------------------------------------------------

def _extract_json_array(text: str) -> list[dict[str, Any]]:
    """
    Extract a JSON array from LLM output, stripping markdown fences and
    surrounding text.
    """
    # Strip markdown code fences
    cleaned = text.strip()
    if "```" in cleaned:
        # Extract content between first ``` and last ```
        parts = cleaned.split("```")
        # Take the first code block
        for part in parts[1:]:
            # Remove optional language tag
            lines = part.strip().split("\n", 1)
            if len(lines) > 1 and lines[0].strip().lower() in ("json", "jsonl", ""):
                candidate = lines[1].strip()
            else:
                candidate = part.strip()
            if candidate.startswith("["):
                cleaned = candidate
                break

    # Find the JSON array
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON array found in LLM output: {text[:200]}")

    return json.loads(cleaned[start:end + 1])


def _parse_furniture_list(raw: list[dict[str, Any]]) -> list[FurnitureItem]:
    """Parse raw dicts into FurnitureItem instances."""
    items: list[FurnitureItem] = []
    for obj in raw:
        cat_str = str(obj.get("category", "other")).lower().strip()
        try:
            cat = FurnitureCategory(cat_str)
        except ValueError:
            cat = FurnitureCategory.OTHER

        yaw = float(obj.get("yaw_deg", 0.0)) % 360

        items.append(FurnitureItem(
            category=cat,
            style_tags=obj.get("style_tags", []),
            x=float(obj["x"]),
            y=float(obj.get("y", 0.0)),
            z=float(obj["z"]),
            width=float(obj["width"]),
            depth=float(obj["depth"]),
            height=float(obj["height"]),
            yaw_deg=yaw,
        ))
    return items


# ---------------------------------------------------------------------------
#  Layout Agent
# ---------------------------------------------------------------------------

@dataclass
class PlanResult:
    """Result of a planning attempt."""
    scene: SceneGraph
    attempts: int
    final_verification: VerificationResult
    all_violations: list[str] = field(default_factory=list)


class LayoutAgent:
    """
    Neuro-symbolic layout planner with automatic retry on geometry violations.

    Parameters
    ----------
    backend : LLMBackend
        The LLM inference backend to use.
    max_retries : int
        Maximum retry attempts when geometry verification fails.
    """

    def __init__(
        self,
        backend: LLMBackend,
        max_retries: int = MAX_RETRIES,
    ):
        self.backend = backend
        self.max_retries = max_retries

    def _build_user_prompt(
        self,
        room: RoomShell,
        brief: str,
        violation_feedback: str | None = None,
    ) -> str:
        """Build the user message, optionally with violation feedback for retry."""
        room_dict = {
            "floor_polygon_xz": room.floor_polygon_xz,
            "ceiling_height": room.ceiling_height,
            "openings": [
                {
                    "kind": o.kind.value,
                    "center": {"x": o.center.x, "y": o.center.y, "z": o.center.z},
                    "width": o.width,
                    "height": o.height,
                    "wall_index": o.wall_index,
                    "swing_arc_xz": o.swing_arc_xz,
                }
                for o in room.openings
            ],
        }

        prompt = (
            f"Room shell:\n```json\n{json.dumps(room_dict, indent=2)}\n```\n"
            f"Design brief: {brief}"
        )

        if violation_feedback:
            prompt += (
                f"\n\n⚠️ PREVIOUS ATTEMPT FAILED geometry verification. "
                f"Fix ALL of these violations:\n{violation_feedback}\n\n"
                f"Output a corrected JSON array."
            )

        return prompt

    def plan(self, room: RoomShell, brief: str) -> PlanResult:
        """
        Generate a furniture layout for the given room and brief.

        Calls the LLM, validates with the geometry verifier, and retries
        up to max_retries times if violations are found.
        """
        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
        ]

        all_violations: list[str] = []
        violation_feedback: str | None = None

        for attempt in range(1, self.max_retries + 1):
            user_msg = self._build_user_prompt(room, brief, violation_feedback)
            messages.append({"role": "user", "content": user_msg})

            logger.info(f"Layout attempt {attempt}/{self.max_retries}")

            # Call LLM
            try:
                raw_response = self.backend.chat(messages)
            except Exception as e:
                logger.error(f"LLM call failed: {e}")
                messages.append({
                    "role": "assistant",
                    "content": "[]",
                })
                violation_feedback = f"LLM call failed: {e}. Try again."
                all_violations.append(f"Attempt {attempt}: LLM error: {e}")
                continue

            # Parse response
            try:
                raw_items = _extract_json_array(raw_response)
                furniture = _parse_furniture_list(raw_items)
            except (json.JSONDecodeError, ValueError, KeyError, TypeError) as e:
                logger.warning(f"Failed to parse LLM output: {e}")
                messages.append({"role": "assistant", "content": raw_response})
                violation_feedback = (
                    f"Your output was not valid JSON. Error: {e}. "
                    f"Output ONLY a valid JSON array."
                )
                all_violations.append(f"Attempt {attempt}: Parse error: {e}")
                continue

            messages.append({"role": "assistant", "content": raw_response})

            # Build scene and verify
            scene = SceneGraph(room=room, furniture=furniture)
            result = verify_scene(scene)

            if result.passed:
                logger.info(f"✅ Layout verified on attempt {attempt}")
                scene.verified = True
                return PlanResult(
                    scene=scene,
                    attempts=attempt,
                    final_verification=result,
                    all_violations=all_violations,
                )

            # Collect violations for retry
            violation_summary = result.summary()
            violation_feedback = violation_summary
            all_violations.append(f"Attempt {attempt}: {violation_summary}")
            logger.warning(
                f"Attempt {attempt} failed verification:\n{violation_summary}"
            )

        # All retries exhausted
        logger.error(
            f"❌ Layout planning failed after {self.max_retries} attempts."
        )
        # Return the last scene with verified=False
        final_scene = SceneGraph(room=room, furniture=furniture, verified=False)
        return PlanResult(
            scene=final_scene,
            attempts=self.max_retries,
            final_verification=result,
            all_violations=all_violations,
        )


# ---------------------------------------------------------------------------
#  Convenience factory
# ---------------------------------------------------------------------------

def create_agent(
    backend: str = "ollama",
    model: str = "qwen2.5:7b",
    base_url: str | None = None,
    max_retries: int = MAX_RETRIES,
) -> LayoutAgent:
    """
    Create a LayoutAgent with the specified backend.

    Parameters
    ----------
    backend : str
        One of "vllm", "ollama", or "mock".
    model : str
        Model name / ID.
    base_url : str, optional
        Override the default API URL.
    """
    if backend == "vllm":
        url = base_url or "http://localhost:8000/v1"
        return LayoutAgent(VLLMBackend(base_url=url, model=model), max_retries)
    elif backend == "ollama":
        url = base_url or "http://localhost:11434"
        return LayoutAgent(OllamaBackend(model=model, base_url=url), max_retries)
    elif backend == "mock":
        return LayoutAgent(MockBackend(), max_retries)
    else:
        raise ValueError(f"Unknown backend: {backend}")
