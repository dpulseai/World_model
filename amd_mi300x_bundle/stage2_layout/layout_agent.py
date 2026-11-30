"""
stage2_layout.layout_agent
~~~~~~~~~~~~~~~~~~~~~~~~~~

Neuro-symbolic inference wrapper for interior layout planning.

Workflow:
  1. RoomShell + user brief -> Format ChatML prompt.
  2. Call LLM (Local bfloat16 HuggingFace pipeline, vLLM endpoint, or Mock).
  3. Parse raw output into validated FurnitureItem instances.
  4. Run deterministic Shapely geometry verifier (verify_scene).
  5. If violations: inject exact failure summaries into the prompt and retry (max 3x).
  6. Return verified SceneGraph.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Clean relative sys.path resolution
_bundle_root = Path(__file__).resolve().parent.parent
if str(_bundle_root) not in sys.path:
    sys.path.insert(0, str(_bundle_root))

from shared.schemas import (
    FurnitureCategory,
    FurnitureItem,
    Opening,
    OpeningKind,
    RoomShell,
    SceneGraph,
)
from stage2_layout.geometry_verifier import VerificationResult, verify_scene

logger = logging.getLogger(__name__)

MAX_RETRIES = 3

SYSTEM_PROMPT = (
    "You are an expert interior designer AI. Given a room shell (walls, floor "
    "polygon, openings) and a customer brief, output a JSON array of furniture "
    "placements. Each item must have: category, style_tags, x, y, z, width, "
    "depth, height, yaw_deg. All dimensions in metres.\n\n"
    "Rules:\n"
    "- Zero bounding-box collisions between furniture.\n"
    "- >=0.75m walkway clearance around beds and dining tables.\n"
    "- No overlap with door swing arcs or window zones.\n"
    "- Wall-anchored items (wardrobes, TV units, bookshelves, dressers) must "
    "have their back face flush against a wall, aligned with the wall's inward normal.\n"
    "- No furniture may exceed the ceiling height.\n\n"
    "Output ONLY a valid JSON array. No markdown, no explanation."
)


# ---------------------------------------------------------------------------
#  LLM Backends
# ---------------------------------------------------------------------------

class LLMBackend(ABC):
    @abstractmethod
    def chat(self, messages: list[dict[str, str]]) -> str:
        """Send chat messages and return assistant response text."""
        ...


class LocalTransformersBackend(LLMBackend):
    """Direct in-process transformers inference in native bfloat16."""

    def __init__(
        self,
        base_model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        adapter_path: str | None = None,
        device: str = "auto",
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info(f"Loading local model: {base_model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32

        model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=dtype,
            device_map=device if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )

        if adapter_path and Path(adapter_path).exists():
            from peft import PeftModel
            logger.info(f"Applying LoRA adapter from {adapter_path}...")
            model = PeftModel.from_pretrained(model, adapter_path)

        self.model = model
        self.model.eval()

    def chat(self, messages: list[dict[str, str]]) -> str:
        import torch
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer([prompt_text], return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=True,
                temperature=0.3,
                top_p=0.9,
            )
        generated_ids = outputs[0][inputs.input_ids.shape[1] :]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True)


class VLLMBackend(LLMBackend):
    """OpenAI-compatible vLLM server backend."""

    def __init__(self, base_url: str = "http://localhost:8000/v1", model: str = "default"):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def chat(self, messages: list[dict[str, str]]) -> str:
        import urllib.request
        payload = json.dumps({
            "model": self.model,
            "messages": messages,
            "temperature": 0.3,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]


class MockBackend(LLMBackend):
    """Deterministic mock backend for zero-GPU testing and unit verification."""

    def __init__(self, should_fail_first: bool = False):
        self.call_count = 0
        self.should_fail_first = should_fail_first

    def chat(self, messages: list[dict[str, str]]) -> str:
        self.call_count += 1

        # Simulate deliberate violation on first call if requested
        if self.should_fail_first and self.call_count == 1:
            # Overlapping wardrobe and bed
            bad_layout = [
                {
                    "category": "wardrobe",
                    "style_tags": ["modern"],
                    "x": 0.8,
                    "y": 0.0,
                    "z": 0.31,
                    "width": 1.0,
                    "depth": 0.6,
                    "height": 2.0,
                    "yaw_deg": 0.0,
                },
                {
                    "category": "bed",
                    "style_tags": ["modern"],
                    "x": 1.0,  # Overlaps wardrobe!
                    "y": 0.0,
                    "z": 0.5,
                    "width": 1.4,
                    "depth": 2.0,
                    "height": 1.0,
                    "yaw_deg": 0.0,
                },
            ]
            return json.dumps(bad_layout)

        # Perfect verified layout (placed flush against wall z=0 with yaw=0)
        clean_layout = [
            {
                "category": "wardrobe",
                "style_tags": ["modern", "wood"],
                "x": 0.8,
                "y": 0.0,
                "z": 0.31,
                "width": 1.0,
                "depth": 0.6,
                "height": 2.0,
                "yaw_deg": 0.0,
            },
            {
                "category": "bed",
                "style_tags": ["modern", "fabric"],
                "x": 2.2,
                "y": 0.0,
                "z": 1.05,
                "width": 1.4,
                "depth": 2.0,
                "height": 1.0,
                "yaw_deg": 0.0,
            },
            {
                "category": "nightstand",
                "style_tags": ["minimalist"],
                "x": 3.4,
                "y": 0.0,
                "z": 0.25,
                "width": 0.45,
                "depth": 0.45,
                "height": 0.55,
                "yaw_deg": 0.0,
            },
        ]
        return json.dumps(clean_layout)


# ---------------------------------------------------------------------------
#  Layout Agent
# ---------------------------------------------------------------------------

@dataclass
class PlanningAttempt:
    attempt: int
    raw_response: str
    items_count: int
    result: VerificationResult


class LayoutAgent:
    """Orchestrates neuro-symbolic layout planning with verifier-in-the-loop."""

    def __init__(self, backend: LLMBackend):
        self.backend = backend

    def _build_initial_prompt(self, room: RoomShell, style_prompt: str) -> list[dict[str, str]]:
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
                }
                for o in room.openings
            ],
        }

        user_content = (
            f"Room shell geometry:\n```json\n{json.dumps(room_dict, indent=2)}\n```\n"
            f"Design brief: {style_prompt}"
        )

        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

    def _parse_response(self, text: str) -> list[FurnitureItem]:
        # Strip code markdown fences if present
        cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip())
        cleaned = re.sub(r"\s*```$", "", cleaned.strip())

        try:
            raw_items = json.loads(cleaned)
        except json.JSONDecodeError:
            # Fallback: locate bracketed JSON array
            match = re.search(r"\[\s*\{.*\}\s*\]", text, re.DOTALL)
            if not match:
                raise ValueError("Could not parse JSON array from model output.")
            raw_items = json.loads(match.group(0))

        if not isinstance(raw_items, list):
            raise ValueError(f"Expected JSON array, got {type(raw_items).__name__}")

        items: list[FurnitureItem] = []
        for d in raw_items:
            cat_str = str(d.get("category", "other")).lower().strip().replace(" ", "_")
            cat = FurnitureCategory(cat_str) if cat_str in FurnitureCategory._value2member_map_ else FurnitureCategory.OTHER
            yaw = float(d.get("yaw_deg", 0.0)) % 360.0

            item = FurnitureItem(
                category=cat,
                style_tags=d.get("style_tags", []),
                x=float(d["x"]),
                y=float(d.get("y", 0.0)),
                z=float(d["z"]),
                width=float(d["width"]),
                depth=float(d["depth"]),
                height=float(d["height"]),
                yaw_deg=yaw,
            )
            items.append(item)

        return items

    def plan(
        self,
        room: RoomShell,
        style_prompt: str = "Modern functional bedroom",
    ) -> tuple[SceneGraph, list[PlanningAttempt]]:
        messages = self._build_initial_prompt(room, style_prompt)
        history: list[PlanningAttempt] = []

        for attempt in range(1, MAX_RETRIES + 1):
            logger.info(f"Layout planning attempt {attempt}/{MAX_RETRIES}...")
            raw_text = self.backend.chat(messages)

            try:
                furniture = self._parse_response(raw_text)
            except Exception as e:
                logger.warning(f"Attempt {attempt}: failed to parse output ({e})")
                err_result = VerificationResult(passed=False, violations=[])
                history.append(PlanningAttempt(attempt, raw_text, 0, err_result))

                # Inject retry error prompt
                messages.append({"role": "assistant", "content": raw_text})
                messages.append({
                    "role": "user",
                    "content": f"Your output was not valid JSON ({e}). Output ONLY a valid JSON array of furniture items.",
                })
                continue

            scene = SceneGraph(room=room, furniture=furniture, style_prompt=style_prompt)
            result = verify_scene(scene)
            history.append(PlanningAttempt(attempt, raw_text, len(furniture), result))

            if result.passed:
                logger.info(f"Layout verified successfully on attempt {attempt}!")
                scene.verified = True
                return scene, history

            logger.warning(f"Attempt {attempt} failed {len(result.violations)} checks: {result.summary()}")

            if attempt < MAX_RETRIES:
                messages.append({"role": "assistant", "content": raw_text})
                feedback = (
                    f"The layout failed geometric verification:\n{result.summary()}\n\n"
                    f"Fix every violation listed above and output the revised JSON array."
                )
                messages.append({"role": "user", "content": feedback})

        # Return best effort if all retries exhausted
        logger.error(f"Failed to produce a valid layout after {MAX_RETRIES} attempts.")
        last_scene = SceneGraph(room=room, furniture=furniture, style_prompt=style_prompt, verified=False)
        return last_scene, history


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    poly = [(0.0, 0.0), (4.5, 0.0), (4.5, 5.0), (0.0, 5.0)]
    room = RoomShell(floor_polygon_xz=poly, ceiling_height=2.8)

    agent = LayoutAgent(backend=MockBackend(should_fail_first=True))
    scene, history = agent.plan(room, "Contemporary master bedroom")

    print("\n" + "=" * 50)
    print(f"Final Verified: {scene.verified}")
    print(f"Attempts taken: {len(history)}")
    print(f"Placed items:   {len(scene.furniture)}")
    for f in scene.furniture:
        print(f"  - {f.category.value}: pos=({f.x}, {f.z}), yaw={f.yaw_deg}°")


if __name__ == "__main__":
    main()
