"""Unit tests for store, rules, memory, and query behavior.

All tests run offline using saved JSON/dicts and never call the VLM API.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from pipeline.memory import record_clip_in_memory
from pipeline.rules import TimeWindow, evaluate_visit_rules, is_time_in_window, load_rules
from pipeline.store import Store

RULES_PATH = ROOT / "data" / "rules.yaml"


def _make_store(tmp_path: Path) -> Store:
    return Store(tmp_path / "test.db")


def test_blue_truck_logged_with_correct_time_and_zone(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    rules = load_rules(RULES_PATH)

    frames = [
        {
            "timestamp": "2026-06-01T12:00:00",
            "description": "Blue truck parked at garage.",
            "image_path": None,
            "objects": [{"type": "truck", "colour": "blue", "action": "parked"}],
        }
    ]
    ctxs = record_clip_in_memory(
        store, "clip_garage_1", "garage", "2026-06-01T12:00:00", "text", "Blue truck at garage.", frames, rules.visit_gap_seconds
    )
    evaluate_visit_rules(store, rules, ctxs)

    stored = store.query_frames(obj="blue truck", zone="garage")
    assert len(stored) == 1
    assert stored[0]["timestamp"] == "2026-06-01T12:00:00"
    assert stored[0]["zone"] == "garage"
    assert stored[0]["objects"][0]["type"] == "truck"
    assert stored[0]["objects"][0]["colour"] == "blue"


def test_two_truck_visits_give_visit_count_two(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    rules = load_rules(RULES_PATH)

    clip1 = [
        {
            "timestamp": "2026-06-01T10:00:00",
            "description": "Blue truck enters gate.",
            "objects": [{"type": "truck", "colour": "blue", "action": "entering"}],
        }
    ]
    clip2 = [
        {
            "timestamp": "2026-06-01T10:15:00",
            "description": "Blue truck returns to gate.",
            "objects": [{"type": "truck", "colour": "blue", "action": "entering"}],
        }
    ]

    ctxs1 = record_clip_in_memory(
        store, "clip_1", "gate", "2026-06-01T10:00:00", "text", "First visit.", clip1, rules.visit_gap_seconds
    )
    alerts1 = evaluate_visit_rules(store, rules, ctxs1)
    assert all(a["rule"] != "repeat_vehicle_visit" for a in alerts1)

    ctxs2 = record_clip_in_memory(
        store, "clip_2", "gate", "2026-06-01T10:15:00", "text", "Second visit.", clip2, rules.visit_gap_seconds
    )
    alerts2 = evaluate_visit_rules(store, rules, ctxs2)

    entity = store.find_entity("truck", "blue", "gate")
    assert entity is not None
    assert entity["visits"] == 2
    assert any(a["rule"] == "repeat_vehicle_visit" for a in alerts2)


def test_two_clips_within_visit_gap_merge_to_one_visit(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    rules = load_rules(RULES_PATH)

    ctxs1 = record_clip_in_memory(
        store,
        "clip_a",
        "gate",
        "2026-06-01T10:00:00",
        "text",
        "First.",
        [{"timestamp": "2026-06-01T10:00:00", "description": "Truck.", "objects": [{"type": "truck", "colour": "blue", "action": "moving"}]}],
        rules.visit_gap_seconds,
    )
    evaluate_visit_rules(store, rules, ctxs1)

    ctxs2 = record_clip_in_memory(
        store,
        "clip_b",
        "gate",
        "2026-06-01T10:00:30",
        "text",
        "Second.",
        [{"timestamp": "2026-06-01T10:00:30", "description": "Truck.", "objects": [{"type": "truck", "colour": "blue", "action": "moving"}]}],
        rules.visit_gap_seconds,
    )
    evaluate_visit_rules(store, rules, ctxs2)

    entity = store.find_entity("truck", "blue", "gate")
    assert entity is not None
    assert entity["visits"] == 1


def test_person_at_gate_midnight_alert_vs_noon_no_alert(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    rules = load_rules(RULES_PATH)

    night_frames = [
        {
            "timestamp": "2026-06-01T00:01:00",
            "description": "Person standing at the main gate.",
            "objects": [{"type": "person", "colour": "dark", "action": "standing"}],
        }
    ]
    noon_frames = [
        {
            "timestamp": "2026-06-01T12:00:00",
            "description": "Person standing at the main gate.",
            "objects": [{"type": "person", "colour": "dark", "action": "standing"}],
        }
    ]

    night_ctxs = record_clip_in_memory(
        store, "clip_night", "gate", "2026-06-01T00:01:00", "text", "Night person.", night_frames, rules.visit_gap_seconds
    )
    night_alerts = evaluate_visit_rules(store, rules, night_ctxs)
    assert any(a["rule"] == "person_at_gate_after_hours" for a in night_alerts)

    noon_ctxs = record_clip_in_memory(
        store, "clip_noon", "gate", "2026-06-01T12:00:00", "text", "Noon person.", noon_frames, rules.visit_gap_seconds
    )
    noon_alerts = evaluate_visit_rules(store, rules, noon_ctxs)
    assert noon_alerts == []


def test_midnight_crossing_window() -> None:
    window = TimeWindow(start="22:00", end="05:00")
    assert is_time_in_window("2026-06-01T22:00:00", window) is True
    assert is_time_in_window("2026-06-01T23:45:00", window) is True
    assert is_time_in_window("2026-06-01T00:01:00", window) is True
    assert is_time_in_window("2026-06-01T05:00:00", window) is True
    assert is_time_in_window("2026-06-01T12:00:00", window) is False
    assert is_time_in_window("2026-06-01T21:59:00", window) is False


def test_person_loitering_dwell_alert_and_dedup(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    rules = load_rules(RULES_PATH)

    frames = [
        {
            "timestamp": f"2026-06-01T14:00:{sec:02d}",
            "description": f"Person waiting near yard at second {sec}.",
            "objects": [{"type": "person", "colour": "red", "action": "waiting"}],
        }
        for sec in range(0, 12)
    ]
    ctxs = record_clip_in_memory(
        store, "clip_loiter", "yard", "2026-06-01T14:00:00", "video", "Loitering person.", frames, rules.visit_gap_seconds
    )
    first_alerts = evaluate_visit_rules(store, rules, ctxs)
    second_alerts = evaluate_visit_rules(store, rules, ctxs)

    assert len([a for a in first_alerts if a["rule"] == "person_loitering"]) == 1
    assert second_alerts == []


def test_truck_query_returns_only_truck_frames(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    rules = load_rules(RULES_PATH)

    frames = [
        {
            "timestamp": "2026-06-01T09:00:00",
            "description": "Blue truck arriving at driveway.",
            "objects": [{"type": "truck", "colour": "blue", "action": "arriving"}],
        },
        {
            "timestamp": "2026-06-01T09:00:05",
            "description": "No truck visible; a person walks past.",
            "objects": [{"type": "person", "colour": "white", "action": "walking"}],
        },
        {
            "timestamp": "2026-06-01T09:00:10",
            "description": "Silver car parked near driveway.",
            "objects": [{"type": "car", "colour": "silver", "action": "parked"}],
        },
    ]
    record_clip_in_memory(
        store, "clip_mixed", "driveway", "2026-06-01T09:00:00", "text", "Mixed traffic.", frames, rules.visit_gap_seconds
    )

    truck_frames = store.query_frames(obj="truck")
    assert len(truck_frames) == 1
    assert truck_frames[0]["timestamp"] == "2026-06-01T09:00:00"
    assert truck_frames[0]["objects"][0]["type"] == "truck"


def test_rerun_clip_is_idempotent(tmp_path: Path) -> None:
    store = _make_store(tmp_path)
    rules = load_rules(RULES_PATH)
    frames = [
        {
            "timestamp": "2026-06-01T11:00:00",
            "description": "Yellow truck parked in yard.",
            "objects": [{"type": "truck", "colour": "yellow", "action": "parked"}],
        }
    ]
    for _ in range(2):
        ctxs = record_clip_in_memory(
            store, "clip_same", "yard", "2026-06-01T11:00:00", "video", "Yard trucks.", frames, rules.visit_gap_seconds
        )
        evaluate_visit_rules(store, rules, ctxs)

    assert store.get_counts()["frames"] == 1
    entity = store.find_entity("truck", "yellow", "yard")
    assert entity is not None
    assert entity["visits"] == 1
