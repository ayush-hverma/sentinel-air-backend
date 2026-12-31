"""Offline unit tests for perception validation, caching, and text frames."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from pipeline.perceive import (
    PerceptionError,
    build_text_perception,
    perceive_clip,
    validate_perception_json,
)


def test_malformed_model_output_is_rejected() -> None:
    with pytest.raises(PerceptionError):
        validate_perception_json("not json at all")

    with pytest.raises(PerceptionError):
        validate_perception_json(json.dumps(["a", "list"]))

    with pytest.raises(PerceptionError):
        validate_perception_json(json.dumps({"summary": "Missing frames"}))

    with pytest.raises(PerceptionError):
        validate_perception_json(
            json.dumps(
                {
                    "summary": "Valid summary",
                    "frames": [{"index": 0, "description": "", "objects": []}],
                }
            )
        )

    with pytest.raises(PerceptionError):
        validate_perception_json(
            json.dumps(
                {
                    "summary": "Missing frame 1",
                    "frames": [{"index": 0, "description": "Only frame 0", "objects": []}],
                }
            ),
            expected_indices=[0, 1],
        )


def test_valid_model_output_with_code_fences_is_accepted() -> None:
    raw = """```json
    {
      "summary": "A blue truck passes the main gate.",
      "frames": [
        {
          "index": 0,
          "description": "Blue truck entering gate.",
          "objects": [{"type": "truck", "colour": "blue", "action": "entering"}]
        }
      ]
    }
    ```"""
    parsed = validate_perception_json(raw, expected_indices=[0])
    assert parsed.summary == "A blue truck passes the main gate."
    assert parsed.frames[0].objects[0].type == "truck"
    assert parsed.frames[0].objects[0].colour == "blue"


def test_perceive_clip_uses_cache_without_calling_model(tmp_path: Path) -> None:
    cache_path = tmp_path / "sample.json"
    calls = 0

    def fake_model(_frames: list[dict[str, object]], _zone: str) -> str:
        nonlocal calls
        calls += 1
        return json.dumps(
            {
                "summary": "Blue truck at gate.",
                "frames": [
                    {
                        "index": 0,
                        "description": "Blue truck enters.",
                        "objects": [{"type": "truck", "colour": "blue", "action": "entering"}],
                    }
                ],
            }
        )

    sampled = [{"index": 0, "timestamp": "2026-06-01T10:00:00", "image_path": None}]
    first = perceive_clip("sample", "gate", "2026-06-01T10:00:00", "video", sampled, cache_path=cache_path, model_fn=fake_model)
    second = perceive_clip("sample", "gate", "2026-06-01T10:00:00", "video", sampled, cache_path=cache_path, model_fn=fake_model)

    assert calls == 1
    assert first["summary"] == second["summary"]


def test_valid_model_output_with_box_2d_and_legacy_missing_box() -> None:
    raw = """{
      "summary": "A white truck and a person.",
      "frames": [
        {
          "index": 0,
          "description": "Truck driving with person near gate.",
          "objects": [
            {"type": "truck", "colour": "white", "action": "moving", "box_2d": [320, 410, 610, 780]},
            {"type": "person", "colour": "dark", "action": "walking", "box_2d": [900, 100, 800, 200]},
            {"type": "car", "colour": "blue", "action": "parked"}
          ]
        }
      ]
    }"""
    parsed = validate_perception_json(raw, expected_indices=[0])
    objs = parsed.frames[0].objects
    assert objs[0].bbox == [320.0, 410.0, 610.0, 780.0]
    assert objs[1].bbox is None  # inverted ymax <= ymin ignored safely
    assert objs[2].bbox is None  # legacy output without box_2d still accepted


def test_build_text_perception_extracts_objects() -> None:
    result = build_text_perception(
        "text_1",
        "gate",
        "2026-06-01T00:01:00",
        [
            {"description": "Person loitering at gate"},
            {"description": "Blue truck entering driveway"},
        ],
    )
    assert len(result["frames"]) == 2
    assert result["frames"][0]["objects"][0]["type"] == "person"
    assert result["frames"][0]["objects"][0]["action"] == "loitering"
    assert result["frames"][1]["objects"][0]["type"] == "truck"
    assert result["frames"][1]["objects"][0]["colour"] == "blue"
