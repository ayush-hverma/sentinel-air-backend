"""Entity matching, cross-clip visit counting, and dwell-time computation.

Known limitation: entities are matched strictly on (type, colour, zone).
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from pipeline.rules import parse_iso_timestamp
from pipeline.store import Store


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    return cleaned or "unknown"


def make_entity_id(obj_type: str, colour: str, zone: str) -> str:
    return f"ent_{_slug(colour)}_{_slug(obj_type)}_{_slug(zone)}"


def _compute_visits_from_observations(
    observations: list[dict[str, Any]],
    visit_gap_seconds: int,
) -> tuple[str, str, int]:
    """Group observations by clip, merge adjacent clips within visit_gap_seconds."""
    by_clip: dict[str, list[tuple[datetime, str]]] = {}
    for obs in observations:
        ts_str = str(obs["timestamp"])
        dt = parse_iso_timestamp(ts_str)
        clip = str(obs["clip"])
        by_clip.setdefault(clip, []).append((dt, ts_str))

    intervals: list[tuple[datetime, str, datetime, str]] = []
    for items in by_clip.values():
        items.sort(key=lambda pair: pair[0])
        intervals.append((items[0][0], items[0][1], items[-1][0], items[-1][1]))

    intervals.sort(key=lambda iv: iv[0])
    merged_count = 0
    prev_end: datetime | None = None
    for start_dt, _start_str, end_dt, _end_str in intervals:
        if prev_end is None or (start_dt - prev_end).total_seconds() > visit_gap_seconds:
            merged_count += 1
            prev_end = end_dt
        else:
            if end_dt > prev_end:
                prev_end = end_dt

    first_seen = intervals[0][1]
    last_seen = max(intervals, key=lambda iv: iv[2])[3]
    return first_seen, last_seen, merged_count


def _recompute_entity(store: Store, entity_id: str, visit_gap_seconds: int) -> dict[str, Any] | None:
    observations = store.get_entity_observations(entity_id)
    if not observations:
        store.delete_orphan_entity(entity_id)
        return None
    first_seen, last_seen, visits = _compute_visits_from_observations(
        observations,
        visit_gap_seconds,
    )
    store.update_entity_stats(entity_id, first_seen, last_seen, visits)
    return {
        "entity_id": entity_id,
        "first_seen": first_seen,
        "last_seen": last_seen,
        "visits": visits,
    }


def record_clip_in_memory(
    store: Store,
    clip_id: str,
    zone: str,
    start_time: str,
    source: str,
    summary: str,
    frames: list[dict[str, Any]],
    visit_gap_seconds: int,
) -> list[dict[str, Any]]:
    """Persist a clip's frames and detected objects, update entity memory, return visit contexts.

    Both video clips and text frames flow through this exact function.
    """
    norm_zone = zone.strip().lower()
    processed_at = datetime.now(timezone.utc).isoformat()

    # Make re-running the same clip idempotent.
    previously_affected = set(store.delete_clip_data(clip_id))
    store.upsert_clip(clip_id, norm_zone, start_time, source, summary, processed_at)

    touched_entities: dict[str, dict[str, Any]] = {}

    for frame in frames:
        timestamp = str(frame["timestamp"])
        description = str(frame["description"]).strip()
        image_path = frame.get("image_path")
        frame_id = store.insert_frame(
            clip=clip_id,
            timestamp=timestamp,
            zone=norm_zone,
            description=description,
            image_path=image_path,
        )

        # Deduplicate identical entity mentions within the same frame.
        seen_in_frame: set[str] = set()
        for obj in frame.get("objects", []):
            obj_type = str(obj.get("type", "")).strip().lower()
            if not obj_type:
                continue
            colour = str(obj.get("colour") or "unknown").strip().lower() or "unknown"
            action = str(obj.get("action") or "").strip()

            existing = store.find_entity(obj_type, colour, norm_zone)
            if existing:
                entity_id = str(existing["id"])
            else:
                entity_id = make_entity_id(obj_type, colour, norm_zone)
                store.upsert_entity(
                    entity_id=entity_id,
                    obj_type=obj_type,
                    colour=colour,
                    zone=norm_zone,
                    first_seen=timestamp,
                    last_seen=timestamp,
                    visits=1,
                )

            store.insert_object(
                frame_id=frame_id,
                entity_id=entity_id,
                obj_type=obj_type,
                colour=colour,
                action=action,
                bbox=obj.get("bbox") or obj.get("box_2d"),
            )

            ctx = touched_entities.setdefault(
                entity_id,
                {
                    "entity_id": entity_id,
                    "type": obj_type,
                    "colour": colour,
                    "zone": norm_zone,
                    "clip": clip_id,
                    "visit_key": clip_id,
                    "frame_ids": [],
                    "frame_timestamps": [],
                },
            )
            if entity_id not in seen_in_frame:
                ctx["frame_ids"].append(frame_id)
                ctx["frame_timestamps"].append(timestamp)
                seen_in_frame.add(entity_id)

    # Recompute stats for previously affected entities that may no longer appear in this clip.
    for orphan_id in previously_affected - set(touched_entities.keys()):
        _recompute_entity(store, orphan_id, visit_gap_seconds)

    visit_contexts: list[dict[str, Any]] = []
    for entity_id, ctx in touched_entities.items():
        stats = _recompute_entity(store, entity_id, visit_gap_seconds)
        if not stats:
            continue
        parsed_ts = sorted(parse_iso_timestamp(t) for t in ctx["frame_timestamps"])
        dwell_seconds = (parsed_ts[-1] - parsed_ts[0]).total_seconds() if len(parsed_ts) > 1 else 0.0
        sorted_ts_pairs = sorted(
            zip(ctx["frame_timestamps"], ctx["frame_ids"]),
            key=lambda p: parse_iso_timestamp(p[0]),
        )
        ctx["frame_timestamps"] = [p[0] for p in sorted_ts_pairs]
        ctx["frame_ids"] = [p[1] for p in sorted_ts_pairs]
        ctx["first_ts"] = ctx["frame_timestamps"][0]
        ctx["last_ts"] = ctx["frame_timestamps"][-1]
        ctx["dwell_seconds"] = dwell_seconds
        ctx["visits"] = stats["visits"]
        visit_contexts.append(ctx)

    return visit_contexts
