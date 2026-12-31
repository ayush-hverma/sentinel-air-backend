"""Single-request VLM perception with strict Pydantic validation and disk caching.

Core rule: the vision model ONLY describes what it sees.
It never creates, suppresses, or re-ranks alerts.
"""

from __future__ import annotations

import json
import os
import re
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field, ValidationError, model_validator

from pipeline.rules import parse_iso_timestamp

PERCEPTION_PROMPT = """You are a visual description module for a fixed-property security drone.
You will receive a sequence of frames sampled at 1 frame per second from a single clip.
Describe ONLY what is visually present in each frame. Do NOT assess risk, raise alerts,
suggest actions, or mention security rules.

Return strictly valid JSON matching this exact schema (no markdown, no commentary):
{
  "summary": "One concise factual sentence describing the clip.",
  "frames": [
    {
      "index": 0,
      "description": "One concise factual sentence describing this frame.",
      "objects": [
        {
          "type": "truck|car|van|pickup|person|motorcycle|trailer|other",
          "colour": "single lowercase colour word or unknown",
          "action": "short verb phrase such as parked, moving, entering, walking, standing",
          "box_2d": [ymin, xmin, ymax, xmax]
        }
      ]
    }
  ]
}

Rules:
- Include one entry in "frames" for every input image, using the exact input index.
- Use simple singular lowercase object types (e.g. "truck", "car", "person").
- Only list clearly visible people and vehicles. Use [] if none are visible.
- Provide "box_2d" as four integers [ymin, xmin, ymax, xmax] normalized to 0-1000 for each object's tight bounding box in that frame.
- Keep "summary" to one factual sentence.
"""

_KNOWN_COLOURS = {
    "blue",
    "red",
    "white",
    "black",
    "silver",
    "grey",
    "gray",
    "yellow",
    "green",
    "brown",
    "orange",
    "purple",
    "dark",
    "light",
}

_KNOWN_TYPES = {
    "truck",
    "car",
    "van",
    "pickup",
    "vehicle",
    "person",
    "motorcycle",
    "bike",
    "trailer",
}

_KNOWN_ACTIONS = [
    "loitering",
    "walking",
    "running",
    "standing",
    "waiting",
    "parked",
    "entering",
    "exiting",
    "leaving",
    "driving",
    "moving",
    "turning",
    "stopped",
    "arriving",
]


def normalize_bbox(raw: Any) -> list[float] | None:
    """Validate and clamp a normalized [ymin, xmin, ymax, xmax] box in 0..1000."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        vals = [max(0.0, min(1000.0, float(v))) for v in raw]
    except (TypeError, ValueError):
        return None
    ymin, xmin, ymax, xmax = vals
    if ymax <= ymin or xmax <= xmin:
        return None
    return [round(ymin, 1), round(xmin, 1), round(ymax, 1), round(xmax, 1)]


class PerceivedObject(BaseModel):
    type: str = Field(min_length=1)
    colour: str = "unknown"
    action: str = ""
    bbox: list[float] | None = None

    @model_validator(mode="before")
    @classmethod
    def accept_box_2d(cls, data: Any) -> Any:
        if isinstance(data, dict):
            item = dict(data)
            raw_box = item.get("bbox") if item.get("bbox") is not None else item.get("box_2d")
            item["bbox"] = normalize_bbox(raw_box)
            return item
        return data


class PerceivedFrame(BaseModel):
    index: int = Field(ge=0)
    description: str = Field(min_length=1)
    objects: list[PerceivedObject] = Field(default_factory=list)


class ClipPerception(BaseModel):
    summary: str = Field(min_length=1)
    frames: list[PerceivedFrame] = Field(min_length=1)


class PerceptionError(Exception):
    """Structured error raised when VLM call or output validation fails."""

    def __init__(self, message: str, kind: str = "perception_error") -> None:
        super().__init__(message)
        self.kind = kind


def _strip_code_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def validate_perception_json(raw_text: str, expected_indices: list[int] | None = None) -> ClipPerception:
    """Parse and strictly validate raw model JSON output."""
    if not raw_text or not raw_text.strip():
        raise PerceptionError("Model returned an empty response.", kind="invalid_output")

    cleaned = _strip_code_fences(raw_text)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise PerceptionError(
            f"Model output was not valid JSON: {exc.msg}",
            kind="invalid_output",
        ) from exc

    if not isinstance(payload, dict):
        raise PerceptionError(
            "Model output must be a JSON object with 'summary' and 'frames'.",
            kind="invalid_output",
        )

    try:
        parsed = ClipPerception.model_validate(payload)
    except ValidationError as exc:
        raise PerceptionError(
            f"Model output did not match expected schema: {exc.errors()[0].get('msg', 'invalid field')}",
            kind="invalid_output",
        ) from exc

    if expected_indices is not None:
        seen = {f.index for f in parsed.frames}
        missing = [idx for idx in expected_indices if idx not in seen]
        if missing:
            raise PerceptionError(
                f"Model output is missing descriptions for frame index(es): {missing}",
                kind="invalid_output",
            )

    return parsed


def _call_gemini_for_clip(
    sampled_frames: list[dict[str, Any]],
    zone: str,
) -> str:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise PerceptionError(
            "Live video analysis is not enabled in this environment. "
            "Use archived demo feeds or simulated event entries instead.",
            kind="missing_config",
        )

    model_id = os.getenv("GEMINI_MODEL", "").strip()
    if not model_id:
        raise PerceptionError(
            "Visual analysis service is not fully configured in this environment.",
            kind="missing_config",
        )

    try:
        import google.generativeai as genai
    except ImportError as exc:
        raise PerceptionError(
            "Visual analysis runtime is unavailable on this server.",
            kind="missing_config",
        ) from exc

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_id)

    parts: list[Any] = [
        PERCEPTION_PROMPT,
        f"Clip context: zone={zone}, frame_count={len(sampled_frames)}.",
    ]
    for frame in sampled_frames:
        img_path = Path(str(frame["image_path"]))
        if not img_path.exists():
            continue
        parts.append(f"Frame index={frame['index']} timestamp={frame['timestamp']}")
        parts.append(
            {
                "mime_type": "image/jpeg",
                "data": img_path.read_bytes(),
            }
        )

    try:
        response = model.generate_content(
            parts,
            generation_config={"response_mime_type": "application/json", "temperature": 0.1},
        )
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        lower = msg.lower()
        if "429" in msg or "quota" in lower or "resourceexhausted" in lower or "rate limit" in lower:
            raise PerceptionError(
                "Analysis capacity is temporarily reached. Please wait a moment and try again, or inspect indexed demo footage.",
                kind="quota_exceeded",
            ) from exc
        if "api key" in lower or "401" in msg or "403" in msg or "permission" in lower:
            raise PerceptionError(
                "Visual analysis service rejected the server credentials. Please verify server configuration.",
                kind="auth_error",
            ) from exc
        raise PerceptionError("Visual analysis request failed. Please try again shortly.", kind="api_error") from exc

    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise PerceptionError("Visual analysis returned no usable output for this clip.", kind="invalid_output")
    return text


def load_cached_perception(cache_path: str | Path) -> dict[str, Any] | None:
    """Load and validate a cached clip JSON file, if it exists."""
    path = Path(cache_path)
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "frames" not in raw or "summary" not in raw:
        raise PerceptionError(f"Cache file {path.name} is malformed.", kind="invalid_output")
    return raw


def save_cached_perception(cache_path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def perceive_clip(
    clip_id: str,
    zone: str,
    start_time: str,
    source: str,
    sampled_frames: list[dict[str, Any]],
    cache_path: str | Path | None = None,
    use_cache: bool = True,
    model_fn: Callable[[list[dict[str, Any]], str], str] | None = None,
) -> dict[str, Any]:
    """Run perception for one clip (one VLM request) with caching and validation."""
    if use_cache and cache_path is not None:
        cached = load_cached_perception(cache_path)
        if cached is not None:
            return cached

    caller = model_fn or _call_gemini_for_clip
    expected_indices = [int(f["index"]) for f in sampled_frames]
    raw_text = caller(sampled_frames, zone)
    parsed = validate_perception_json(raw_text, expected_indices=expected_indices)

    by_index = {f.index: f for f in parsed.frames}
    merged_frames: list[dict[str, Any]] = []
    for sample in sampled_frames:
        idx = int(sample["index"])
        pf = by_index[idx]
        merged_frames.append(
            {
                "index": idx,
                "timestamp": str(sample["timestamp"]),
                "description": pf.description.strip(),
                "image_path": sample.get("image_path"),
                "objects": [
                    {
                        "type": o.type.strip().lower(),
                        "colour": (o.colour or "unknown").strip().lower() or "unknown",
                        "action": o.action.strip(),
                        "bbox": o.bbox,
                    }
                    for o in pf.objects
                ],
            }
        )

    payload: dict[str, Any] = {
        "clip_id": clip_id,
        "zone": zone.strip().lower(),
        "start_time": start_time,
        "source": source,
        "model": os.getenv("GEMINI_MODEL", "custom") if model_fn is None else "injected",
        "summary": parsed.summary.strip(),
        "frames": merged_frames,
    }

    if cache_path is not None:
        save_cached_perception(cache_path, payload)
    return payload


def extract_objects_from_text(text: str) -> list[dict[str, str]]:
    """Lightweight deterministic object parser for offline text-frame input."""
    tokens = re.findall(r"[a-z]+", text.lower())
    objects: list[dict[str, str]] = []
    action = next((act for act in _KNOWN_ACTIONS if act in tokens), "")

    for i, token in enumerate(tokens):
        if token in _KNOWN_TYPES:
            colour = "unknown"
            # Look up to 2 words before the object type (e.g. "blue ford truck")
            for back in (1, 2):
                if i - back >= 0 and tokens[i - back] in _KNOWN_COLOURS:
                    colour = tokens[i - back]
                    break
            objects.append(
                {
                    "type": token,
                    "colour": colour,
                    "action": action,
                }
            )
    return objects


def build_text_perception(
    clip_id: str,
    zone: str,
    start_time: str,
    entries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Convert typed text frames into the exact same structure as perceived video clips."""
    base_dt = parse_iso_timestamp(start_time)
    frames: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        desc = str(entry.get("description", "")).strip()
        if not desc:
            continue
        ts_raw = entry.get("timestamp")
        ts = str(ts_raw).strip() if ts_raw else (base_dt + timedelta(seconds=idx)).isoformat(timespec="seconds")
        explicit_objs = entry.get("objects")
        if explicit_objs:
            objs = [
                {
                    "type": str(o["type"]).strip().lower(),
                    "colour": str(o.get("colour") or "unknown").strip().lower() or "unknown",
                    "action": str(o.get("action") or "").strip(),
                }
                for o in explicit_objs
                if str(o.get("type", "")).strip()
            ]
        else:
            objs = extract_objects_from_text(desc)

        frames.append(
            {
                "index": idx,
                "timestamp": ts,
                "description": desc,
                "image_path": None,
                "objects": objs,
            }
        )

    if not frames:
        raise PerceptionError("At least one non-empty text frame is required.", kind="invalid_input")

    summary = f"{len(frames)} text frame(s) logged in {zone.strip().lower()} starting at {frames[0]['timestamp']}."
    return {
        "clip_id": clip_id,
        "zone": zone.strip().lower(),
        "start_time": start_time,
        "source": "text",
        "model": "text-input",
        "summary": summary,
        "frames": frames,
    }
