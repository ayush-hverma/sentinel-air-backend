"""Deterministic YAML rule engine. Never lets a model create, suppress, or re-rank alerts."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from pipeline.store import Store


class TimeWindow(BaseModel):
    start: str
    end: str


class RuleConfig(BaseModel):
    id: str
    name: str
    description: str = ""
    object_types: list[str] = Field(default_factory=list)
    zones: list[str] = Field(default_factory=list)
    time_window: TimeWindow | None = None
    min_dwell_seconds: float = 0.0
    min_visits: int = 1
    severity: str = "medium"
    action: str


class RulesFile(BaseModel):
    visit_gap_seconds: int = 60
    zones: list[str] = Field(default_factory=list)
    rules: list[RuleConfig] = Field(default_factory=list)


def load_rules(path: str | Path) -> RulesFile:
    """Load and validate rules.yaml."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return RulesFile.model_validate(raw)


def _parse_hhmm(value: str) -> int:
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid HH:MM time value: {value!r}")
    hour, minute = int(parts[0]), int(parts[1])
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"Out-of-range HH:MM time value: {value!r}")
    return hour * 60 + minute


def parse_iso_timestamp(value: str) -> datetime:
    """Parse ISO-8601 timestamp (supports trailing Z)."""
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    return datetime.fromisoformat(normalized)


def is_time_in_window(ts: str | datetime, window: TimeWindow) -> bool:
    """Check if timestamp falls within an HH:MM window (supports crossing midnight)."""
    dt = parse_iso_timestamp(ts) if isinstance(ts, str) else ts
    current = dt.hour * 60 + dt.minute
    start = _parse_hhmm(window.start)
    end = _parse_hhmm(window.end)
    if start <= end:
        return start <= current <= end
    # Window crosses midnight (e.g. 22:00 to 05:00)
    return current >= start or current <= end


def evaluate_visit_rules(
    store: Store,
    rules_file: RulesFile,
    visit_contexts: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate all configured rules against visit contexts and persist new alerts.

    Returns the list of newly created alerts.
    """
    created: list[dict[str, Any]] = []

    for ctx in visit_contexts:
        obj_type = str(ctx["type"]).strip().lower()
        zone = str(ctx["zone"]).strip().lower()
        dwell_seconds = float(ctx["dwell_seconds"])
        visits = int(ctx["visits"])
        frame_timestamps: list[str] = list(ctx["frame_timestamps"])
        frame_ids: list[int] = list(ctx["frame_ids"])
        entity_id = str(ctx["entity_id"])
        visit_key = str(ctx["visit_key"])

        for rule in rules_file.rules:
            allowed_types = [t.strip().lower() for t in rule.object_types]
            if allowed_types and obj_type not in allowed_types:
                continue

            allowed_zones = [z.strip().lower() for z in rule.zones]
            if allowed_zones and zone not in allowed_zones:
                continue

            if dwell_seconds < rule.min_dwell_seconds:
                continue

            if visits < rule.min_visits:
                continue

            trigger_time = str(ctx["first_ts"])
            if rule.time_window is not None:
                matched_ts = next(
                    (ts for ts in frame_timestamps if is_time_in_window(ts, rule.time_window)),
                    None,
                )
                if matched_ts is None:
                    continue
                trigger_time = matched_ts

            alert_id = store.insert_alert(
                time=trigger_time,
                rule=rule.id,
                severity=rule.severity,
                entity_id=entity_id,
                visit=visit_key,
                frame_ids=frame_ids,
                action=rule.action,
            )
            if alert_id is not None:
                created.append(
                    {
                        "id": alert_id,
                        "time": trigger_time,
                        "rule": rule.id,
                        "severity": rule.severity,
                        "entity_id": entity_id,
                        "visit": visit_key,
                        "frame_ids": frame_ids,
                        "action": rule.action,
                    }
                )

    return created
