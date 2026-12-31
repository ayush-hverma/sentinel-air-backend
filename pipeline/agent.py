"""Database-grounded summaries and follow-up Q&A.

Every answer comes strictly from SQLite records and cites exact frame IDs.
If the database has no answer, the agent says so explicitly.
"""

from __future__ import annotations

import re
from typing import Any

from pipeline.store import Store

_STOP_WORDS = {
    "a",
    "an",
    "the",
    "was",
    "were",
    "is",
    "are",
    "in",
    "on",
    "at",
    "to",
    "of",
    "for",
    "with",
    "any",
    "there",
    "what",
    "which",
    "when",
    "where",
    "who",
    "how",
    "many",
    "show",
    "me",
    "list",
    "all",
    "video",
    "clip",
    "clips",
    "frame",
    "frames",
    "seen",
    "spotted",
    "detected",
    "did",
    "do",
    "does",
    "has",
    "have",
    "about",
    "tell",
    "by",
    "from",
    "during",
    "near",
}


def build_summary(store: Store) -> dict[str, Any]:
    """Build a structured, database-grounded overview summary."""
    counts = store.get_counts()
    clips = store.list_clips()
    entities = store.list_entities()
    alerts = store.list_alerts()

    if counts["frames"] == 0:
        headline = "No frames indexed yet. Run a sample clip, upload a video, or submit text frames to begin."
    else:
        alert_text = f"{counts['alerts']} alert(s)" if counts["alerts"] else "no alerts"
        headline = (
            f"Indexed {counts['frames']} frame(s) across {counts['clips']} clip(s), "
            f"tracking {counts['entities']} entity(ies) with {alert_text}."
        )

    clip_summaries = [
        {
            "id": c["id"],
            "zone": c["zone"],
            "start_time": c["start_time"],
            "source": c["source"],
            "frame_count": c["frame_count"],
            "summary": c["summary"],
        }
        for c in clips
    ]

    return {
        "headline": headline,
        "counts": counts,
        "clips": clip_summaries,
        "entities": entities,
        "alerts": alerts,
    }


def _collect_frame_ids_for_entity(events: list[dict[str, Any]], entity_id: str) -> list[int]:
    ids: list[int] = []
    seen: set[int] = set()
    for ev in events:
        fid = int(ev["frame_id"])
        if ev["entity_id"] == entity_id and fid not in seen:
            ids.append(fid)
            seen.add(fid)
    return ids


def _format_citations(frame_ids: list[int], limit: int = 8) -> str:
    if not frame_ids:
        return ""
    shown = frame_ids[:limit]
    refs = ", ".join(f"#{fid}" for fid in shown)
    extra = f" (+{len(frame_ids) - limit} more)" if len(frame_ids) > limit else ""
    return f" [Frames: {refs}{extra}]"


def answer_question(store: Store, question: str) -> dict[str, Any]:
    """Answer a follow-up question strictly from SQLite records, citing frame IDs."""
    q = question.strip()
    if not q:
        return {
            "question": question,
            "answer": "Please enter a question about the indexed frames, objects, visits, or alerts.",
            "frame_ids": [],
            "grounded": False,
        }

    counts = store.get_counts()
    if counts["frames"] == 0:
        return {
            "question": q,
            "answer": "No footage or events are indexed yet, so I cannot answer that question.",
            "frame_ids": [],
            "grounded": False,
        }

    ql = q.lower()
    tokens = [t for t in re.findall(r"[a-z0-9_]+", ql) if t not in _STOP_WORDS]
    # Normalize simple plurals (e.g. trucks -> truck, cars -> car, people -> person)
    normalized_tokens: list[str] = []
    for tok in tokens:
        if tok == "people":
            normalized_tokens.append("person")
        elif len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            normalized_tokens.append(tok[:-1])
        else:
            normalized_tokens.append(tok)

    alerts = store.list_alerts()
    entities = store.list_entities()
    events = store.list_events()
    frames = store.query_frames()

    # 1. Alert-focused questions
    if any(word in ql for word in ("alert", "warning", "danger", "security", "suspicious", "loiter", "after hours", "midnight", "incident")):
        if not alerts:
            return {
                "question": q,
                "answer": "No security or safety alerts are currently active in the event log.",
                "frame_ids": [],
                "grounded": True,
            }
        lines: list[str] = []
        cited: list[int] = []
        for a in alerts:
            fids = [int(x) for x in a.get("frame_ids", [])]
            cited.extend(fids)
            lines.append(
                f"- [{a['severity'].upper()}] {a['rule'].replace('_', ' ')} for {a['entity_id']} at {a['time']} "
                f"(recommended: {a['action']}){_format_citations(fids)}"
            )
        unique_cited = sorted(set(cited))
        return {
            "question": q,
            "answer": f"Found {len(alerts)} active alert(s):\n" + "\n".join(lines),
            "frame_ids": unique_cited,
            "grounded": True,
        }

    # 2. Broad inventory questions ("what objects were in the video?")
    if any(phrase in ql for phrase in ("what object", "which object", "everything", "overview", "summarize", "summary")):
        if not entities:
            return {
                "question": q,
                "answer": "Frames are indexed, but no objects were logged in the database.",
                "frame_ids": [],
                "grounded": True,
            }
        lines = []
        cited = []
        for ent in entities:
            fids = _collect_frame_ids_for_entity(events, str(ent["id"]))
            cited.extend(fids)
            lines.append(
                f"- {ent['colour']} {ent['type']} in {ent['zone']}: "
                f"{ent['visits']} visit(s), {ent['first_seen']} to {ent['last_seen']}"
                f"{_format_citations(fids)}"
            )
        return {
            "question": q,
            "answer": f"Tracked {len(entities)} entity(ies) across {counts['frames']} frame(s):\n" + "\n".join(lines),
            "frame_ids": sorted(set(cited)),
            "grounded": True,
        }

    # 3. Targeted lookup matching entity type, colour, zone, or frame description keywords
    known_types = {str(e["type"]).lower() for e in entities}
    known_colours = {str(e["colour"]).lower() for e in entities}
    known_zones = {str(f["zone"]).lower() for f in frames}

    req_types = [t for t in normalized_tokens if t in known_types]
    req_colours = [t for t in normalized_tokens if t in known_colours]
    req_zones = [t for t in normalized_tokens if t in known_zones]

    if req_types or req_colours or req_zones:
        matched_entities = [
            e
            for e in entities
            if (not req_types or str(e["type"]).lower() in req_types)
            and (not req_colours or str(e["colour"]).lower() in req_colours)
            and (not req_zones or str(e["zone"]).lower() in req_zones)
        ]
        matched_frames = [
            f
            for f in frames
            if (not req_zones or str(f["zone"]).lower() in req_zones)
            and (
                not (req_types or req_colours)
                or any(
                    (not req_types or str(o["type"]).lower() in req_types)
                    and (not req_colours or str(o["colour"]).lower() in req_colours)
                    for o in f.get("objects", [])
                )
            )
        ]

        if not matched_frames and not matched_entities:
            return {
                "question": q,
                "answer": "The database has no matching records for that combination of object, colour, and zone.",
                "frame_ids": [],
                "grounded": True,
            }

        lines = []
        cited = [int(f["id"]) for f in matched_frames]
        if matched_entities:
            for ent in matched_entities:
                fids = _collect_frame_ids_for_entity(events, str(ent["id"]))
                lines.append(
                    f"- {ent['colour']} {ent['type']} in {ent['zone']}: "
                    f"{ent['visits']} visit(s), seen {ent['first_seen']} to {ent['last_seen']}"
                    f"{_format_citations(fids)}"
                )
        else:
            for f in matched_frames[:8]:
                lines.append(f"- Frame #{f['id']} ({f['timestamp']}, {f['zone']}): {f['description']}")

        header = f"Matched {len(matched_frames)} frame(s)"
        if matched_entities:
            header += f" and {len(matched_entities)} entity(ies)"
        return {
            "question": q,
            "answer": f"{header} in the database:\n" + "\n".join(lines),
            "frame_ids": sorted(set(cited)),
            "grounded": True,
        }

    # 4. Fallback keyword search over frame descriptions and actions
    if normalized_tokens:
        desc_matches = []
        for f in frames:
            haystack = " ".join(
                [str(f["description"]), str(f["zone"])]
                + [f"{o['colour']} {o['type']} {o['action']}" for o in f.get("objects", [])]
            ).lower()
            if all(tok in haystack for tok in normalized_tokens):
                desc_matches.append(f)

        if desc_matches:
            cited = [int(f["id"]) for f in desc_matches]
            lines = [
                f"- Frame #{f['id']} ({f['timestamp']}, {f['zone']}): {f['description']}"
                for f in desc_matches[:8]
            ]
            return {
                "question": q,
                "answer": f"Found {len(desc_matches)} matching frame(s):\n" + "\n".join(lines),
                "frame_ids": cited,
                "grounded": True,
            }

    return {
        "question": q,
        "answer": (
            "No matching records were found for that question. "
            "Try asking about specific objects (e.g. truck, car, person), zones, visits, or alerts."
        ),
        "frame_ids": [],
        "grounded": False,
    }
