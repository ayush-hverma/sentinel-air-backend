"""Video frame sampling (1 frame/s) and simulated telemetry join."""

from __future__ import annotations

import json
import math
from datetime import timedelta
from pathlib import Path
from typing import Any

import cv2

from pipeline.rules import parse_iso_timestamp

MAX_UPLOAD_DURATION_SECONDS = 20.0
MAX_UPLOAD_SIZE_BYTES = 20 * 1024 * 1024
MAX_FRAME_WIDTH = 960
JPEG_QUALITY = 82


class IngestError(Exception):
    """Raised when a video clip cannot be read or fails validation."""


def load_telemetry(path: str | Path) -> list[dict[str, Any]]:
    """Read clip telemetry metadata from data/telemetry.json."""
    telemetry_path = Path(path)
    if not telemetry_path.exists():
        return []
    raw = json.loads(telemetry_path.read_text(encoding="utf-8"))
    clips = raw.get("clips", [])
    if not isinstance(clips, list):
        raise IngestError("telemetry.json must contain a 'clips' list.")
    return clips


def get_video_duration_seconds(video_path: str | Path) -> float:
    """Inspect duration of an MP4 file using OpenCV."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise IngestError(f"Could not open video file: {Path(video_path).name}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        if fps <= 0.0 or frame_count <= 0.0:
            raise IngestError("Video has invalid FPS or zero frames.")
        return frame_count / fps
    finally:
        cap.release()


def _resize_if_wide(frame: Any, max_width: int = MAX_FRAME_WIDTH) -> Any:
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    scale = max_width / float(width)
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(frame, (max_width, new_height), interpolation=cv2.INTER_AREA)


def sample_video_frames(
    video_path: str | Path,
    clip_id: str,
    zone: str,
    start_time: str,
    frames_root: str | Path,
    enforce_upload_limits: bool = False,
) -> list[dict[str, Any]]:
    """Sample 1 frame/second from video, write JPEGs, and join timestamps + zone."""
    src = Path(video_path)
    if not src.exists():
        raise IngestError(f"Video file not found: {src.name}")

    if enforce_upload_limits and src.stat().st_size > MAX_UPLOAD_SIZE_BYTES:
        raise IngestError("Uploaded file exceeds the 20 MB limit.")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        cap.release()
        raise IngestError(f"Could not open video file: {src.name}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0.0 or frame_count <= 0:
            raise IngestError("Video has invalid FPS or zero frames.")

        duration_s = frame_count / fps
        if enforce_upload_limits and duration_s > MAX_UPLOAD_DURATION_SECONDS:
            raise IngestError(
                f"Video is {duration_s:.1f}s long, exceeding the {MAX_UPLOAD_DURATION_SECONDS:.0f}s limit."
            )

        base_dt = parse_iso_timestamp(start_time)
        out_dir = Path(frames_root) / clip_id
        out_dir.mkdir(parents=True, exist_ok=True)
        norm_zone = zone.strip().lower()

        sampled: list[dict[str, Any]] = []
        total_seconds = max(1, int(math.floor(duration_s)))
        for sec in range(total_seconds):
            target_frame = min(frame_count - 1, int(round(sec * fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
            ok, image = cap.read()
            if not ok or image is None:
                continue

            resized = _resize_if_wide(image)
            out_path = out_dir / f"frame_{sec:03d}.jpg"
            cv2.imwrite(str(out_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])

            ts = (base_dt + timedelta(seconds=sec)).isoformat(timespec="seconds")
            sampled.append(
                {
                    "index": sec,
                    "timestamp": ts,
                    "zone": norm_zone,
                    "image_path": str(out_path),
                }
            )

        if not sampled:
            raise IngestError("No readable frames could be extracted from the video.")
        return sampled
    finally:
        cap.release()
