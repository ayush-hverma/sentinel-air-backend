"""Pipeline orchestration, background job tracking, and startup cache rebuild."""

from __future__ import annotations

import os
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pipeline.agent import answer_question, build_summary
from pipeline.ingest import (
    MAX_UPLOAD_DURATION_SECONDS,
    MAX_UPLOAD_SIZE_BYTES,
    IngestError,
    get_video_duration_seconds,
    load_telemetry,
    sample_video_frames,
)
from pipeline.memory import record_clip_in_memory
from pipeline.perceive import (
    PerceptionError,
    build_text_perception,
    load_cached_perception,
    perceive_clip,
)
from pipeline.rules import RulesFile, evaluate_visit_rules, load_rules, parse_iso_timestamp
from pipeline.store import Store

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent


def _resolve_data_dir() -> Path:
    """Locate the data directory for both repo-root and backend-only deployments."""
    env_dir = os.getenv("DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    for candidate in (BACKEND_DIR / "data", REPO_ROOT / "data"):
        if (candidate / "rules.yaml").is_file():
            return candidate
    return BACKEND_DIR / "data"


DATA_DIR = _resolve_data_dir()
CLIPS_DIR = DATA_DIR / "clips"
CACHE_DIR = DATA_DIR / "cache"
TELEMETRY_PATH = DATA_DIR / "telemetry.json"
RULES_PATH = DATA_DIR / "rules.yaml"
RUNTIME_DIR = DATA_DIR / ".runtime"
DB_PATH = Path(os.getenv("DB_PATH", str(RUNTIME_DIR / "drone.db")))
FRAMES_DIR = RUNTIME_DIR / "frames"
UPLOADS_DIR = RUNTIME_DIR / "uploads"


@dataclass
class JobState:
    id: str
    kind: str
    clip_id: str
    status: str = "queued"
    message: str = "Queued for processing."
    error: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    result: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "clip_id": self.clip_id,
            "status": self.status,
            "message": self.message,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "result": self.result,
        }


class PipelineContext:
    """Shared app context for store, rules, telemetry, and background job state."""

    def __init__(
        self,
        data_dir: Path = DATA_DIR,
        db_path: Path = DB_PATH,
        frames_dir: Path = FRAMES_DIR,
        uploads_dir: Path = UPLOADS_DIR,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.clips_dir = self.data_dir / "clips"
        self.cache_dir = self.data_dir / "cache"
        self.telemetry_path = self.data_dir / "telemetry.json"
        self.rules_path = self.data_dir / "rules.yaml"
        self.frames_dir = Path(frames_dir)
        self.uploads_dir = Path(uploads_dir)
        self.db_path = Path(db_path)

        self.clips_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

        self.store = Store(self.db_path)
        self.rules: RulesFile = load_rules(self.rules_path)
        self.jobs: dict[str, JobState] = {}
        self._lock = threading.Lock()

    def reload_rules(self) -> RulesFile:
        self.rules = load_rules(self.rules_path)
        return self.rules

    def get_sample_clips(self) -> list[dict[str, Any]]:
        telemetry = load_telemetry(self.telemetry_path)
        processed = {c["id"]: c for c in self.store.list_clips()}
        items: list[dict[str, Any]] = []
        for entry in telemetry:
            clip_id = str(entry["id"])
            filename = str(entry["filename"])
            video_path = self.clips_dir / filename
            cache_path = self.cache_dir / f"{clip_id}.json"
            proc = processed.get(clip_id)
            cache_has_boxes = False
            if cache_path.exists():
                try:
                    cached = load_cached_perception(cache_path)
                    if cached:
                        cache_has_boxes = any(
                            bool(o.get("bbox") or o.get("box_2d"))
                            for f in cached.get("frames", [])
                            for o in f.get("objects", [])
                        )
                except (OSError, ValueError, PerceptionError):
                    cache_has_boxes = False
            items.append(
                {
                    "id": clip_id,
                    "filename": filename,
                    "label": entry.get("label", clip_id),
                    "zone": entry["zone"],
                    "start_time": entry["start_time"],
                    "simulated_altitude_m": entry.get("simulated_altitude_m"),
                    "simulated_lat": entry.get("simulated_lat"),
                    "simulated_lon": entry.get("simulated_lon"),
                    "video_available": video_path.exists(),
                    "cached": cache_path.exists(),
                    "has_boxes": cache_has_boxes,
                    "processed": proc is not None,
                    "frame_count": int(proc["frame_count"]) if proc else 0,
                    "summary": str(proc["summary"]) if proc else "",
                }
            )
        return items

    def find_sample_clip(self, clip_id: str) -> dict[str, Any] | None:
        return next((c for c in self.get_sample_clips() if c["id"] == clip_id), None)

    def create_job(self, kind: str, clip_id: str) -> JobState:
        job = JobState(id=uuid.uuid4().hex[:12], kind=kind, clip_id=clip_id)
        with self._lock:
            self.jobs[job.id] = job
        return job

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self.jobs.get(job_id)
            return job.to_dict() if job else None

    def _update_job(
        self,
        job_id: str,
        status: str,
        message: str,
        error: str | None = None,
        result: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            job = self.jobs.get(job_id)
            if not job:
                return
            job.status = status
            job.message = message
            job.error = error
            job.result = result
            job.updated_at = datetime.now(timezone.utc).isoformat()

    def _apply_perception(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.reload_rules()
        visit_contexts = record_clip_in_memory(
            store=self.store,
            clip_id=str(payload["clip_id"]),
            zone=str(payload["zone"]),
            start_time=str(payload["start_time"]),
            source=str(payload.get("source", "video")),
            summary=str(payload.get("summary", "")),
            frames=list(payload.get("frames", [])),
            visit_gap_seconds=self.rules.visit_gap_seconds,
        )
        new_alerts = evaluate_visit_rules(self.store, self.rules, visit_contexts)
        return {
            "clip_id": payload["clip_id"],
            "frame_count": len(payload.get("frames", [])),
            "new_alerts": len(new_alerts),
            "summary": payload.get("summary", ""),
        }

    def _resolve_frame_image_path(self, clip_id: str, index: int, stored_path: str | None) -> str | None:
        if stored_path:
            candidate = Path(stored_path)
            if candidate.exists():
                return str(candidate)
        local = self.frames_dir / clip_id / f"frame_{index:03d}.jpg"
        return str(local) if local.exists() else None

    def rebuild_from_cache(self) -> int:
        """Rebuild SQLite database from committed data/cache/*.json at startup."""
        self.store.reset()
        telemetry_map = {str(c["id"]): c for c in load_telemetry(self.telemetry_path)}
        cache_files = sorted(self.cache_dir.glob("*.json"))
        cached_payloads: list[dict[str, Any]] = []

        for path in cache_files:
            try:
                payload = load_cached_perception(path)
            except (OSError, ValueError, PerceptionError):
                continue
            if not payload:
                continue
            clip_id = str(payload.get("clip_id") or path.stem)
            payload["clip_id"] = clip_id
            cached_payloads.append(payload)

        # Replay chronologically so visit history is deterministic.
        def _sort_key(item: dict[str, Any]) -> str:
            return str(item.get("start_time") or "")

        cached_payloads.sort(key=_sort_key)

        loaded = 0
        for payload in cached_payloads:
            clip_id = str(payload["clip_id"])
            tel = telemetry_map.get(clip_id)
            frames = list(payload.get("frames", []))

            # Re-extract JPEG thumbnails if missing on disk and sample clip exists.
            needs_frames = any(
                not self._resolve_frame_image_path(clip_id, int(f.get("index", i)), f.get("image_path"))
                for i, f in enumerate(frames)
            )
            if needs_frames and tel is not None:
                video_path = self.clips_dir / str(tel["filename"])
                if video_path.exists():
                    try:
                        sample_video_frames(
                            video_path=video_path,
                            clip_id=clip_id,
                            zone=str(tel["zone"]),
                            start_time=str(tel["start_time"]),
                            frames_root=self.frames_dir,
                            enforce_upload_limits=False,
                        )
                    except IngestError:
                        pass

            for i, f in enumerate(frames):
                idx = int(f.get("index", i))
                f["image_path"] = self._resolve_frame_image_path(clip_id, idx, f.get("image_path"))

            self._apply_perception(payload)
            loaded += 1

        return loaded

    def run_sample_clip_job(self, job_id: str, clip_id: str, refresh: bool = False) -> None:
        self._update_job(job_id, "running", f"Processing sample clip '{clip_id}'...")
        try:
            clip = self.find_sample_clip(clip_id)
            if not clip:
                raise IngestError(f"Unknown sample clip: {clip_id}")

            cache_path = self.cache_dir / f"{clip_id}.json"
            video_path = self.clips_dir / str(clip["filename"])
            sampled_frames: list[dict[str, Any]] = []

            if cache_path.exists() and not refresh:
                payload = load_cached_perception(cache_path)
                if payload is None:
                    raise PerceptionError("Cached clip could not be loaded.")
                # Ensure frame thumbnails exist for the UI.
                if video_path.exists():
                    missing_img = any(
                        not self._resolve_frame_image_path(clip_id, int(f.get("index", i)), f.get("image_path"))
                        for i, f in enumerate(payload.get("frames", []))
                    )
                    if missing_img:
                        sample_video_frames(
                            video_path=video_path,
                            clip_id=clip_id,
                            zone=str(clip["zone"]),
                            start_time=str(clip["start_time"]),
                            frames_root=self.frames_dir,
                            enforce_upload_limits=False,
                        )
                for i, f in enumerate(payload.get("frames", [])):
                    idx = int(f.get("index", i))
                    f["image_path"] = self._resolve_frame_image_path(clip_id, idx, f.get("image_path"))
            else:
                if not video_path.exists():
                    raise IngestError(f"Sample video file not found: {clip['filename']}")
                self._update_job(job_id, "running", "Sampling footage at 1 frame/sec...")
                sampled_frames = sample_video_frames(
                    video_path=video_path,
                    clip_id=clip_id,
                    zone=str(clip["zone"]),
                    start_time=str(clip["start_time"]),
                    frames_root=self.frames_dir,
                    enforce_upload_limits=False,
                )
                self._update_job(job_id, "running", "Analyzing frames and detecting objects...")
                payload = perceive_clip(
                    clip_id=clip_id,
                    zone=str(clip["zone"]),
                    start_time=str(clip["start_time"]),
                    source="sample",
                    sampled_frames=sampled_frames,
                    cache_path=cache_path,
                    use_cache=not refresh,
                )

            result = self._apply_perception(payload)
            source_note = "loaded from archive" if cache_path.exists() and not sampled_frames else "analyzed and archived"
            self._update_job(
                job_id,
                "done",
                f"Feed '{clip_id}' {source_note} ({result['frame_count']} frames, {result['new_alerts']} new alert(s)).",
                result=result,
            )
        except (IngestError, PerceptionError) as exc:
            self._update_job(job_id, "failed", str(exc), error=str(exc))
        except Exception as exc:  # noqa: BLE001
            self._update_job(job_id, "failed", f"Unexpected error: {exc}", error=str(exc))

    def run_uploaded_clip_job(
        self,
        job_id: str,
        clip_id: str,
        video_path: Path,
        zone: str,
        start_time: str,
    ) -> None:
        self._update_job(job_id, "running", "Sampling uploaded video at 1 fps...")
        try:
            sampled_frames = sample_video_frames(
                video_path=video_path,
                clip_id=clip_id,
                zone=zone,
                start_time=start_time,
                frames_root=self.frames_dir,
                enforce_upload_limits=True,
            )
            self._update_job(job_id, "running", "Analyzing frames and detecting objects...")
            payload = perceive_clip(
                clip_id=clip_id,
                zone=zone,
                start_time=start_time,
                source="upload",
                sampled_frames=sampled_frames,
                cache_path=None,
                use_cache=False,
            )
            result = self._apply_perception(payload)
            self._update_job(
                job_id,
                "done",
                f"Upload processed ({result['frame_count']} frames, {result['new_alerts']} new alert(s)).",
                result=result,
            )
        except (IngestError, PerceptionError) as exc:
            self._update_job(job_id, "failed", str(exc), error=str(exc))
        except Exception as exc:  # noqa: BLE001
            self._update_job(job_id, "failed", f"Unexpected error: {exc}", error=str(exc))

    def run_text_frames_job(
        self,
        job_id: str,
        clip_id: str,
        zone: str,
        start_time: str,
        entries: list[dict[str, Any]],
    ) -> None:
        self._update_job(job_id, "running", "Indexing text frames...")
        try:
            payload = build_text_perception(clip_id, zone, start_time, entries)
            result = self._apply_perception(payload)
            self._update_job(
                job_id,
                "done",
                f"Indexed {result['frame_count']} text frame(s) ({result['new_alerts']} new alert(s)).",
                result=result,
            )
        except (PerceptionError, ValueError) as exc:
            self._update_job(job_id, "failed", str(exc), error=str(exc))
        except Exception as exc:  # noqa: BLE001
            self._update_job(job_id, "failed", f"Unexpected error: {exc}", error=str(exc))

    def validate_upload_file(self, video_path: Path) -> None:
        if video_path.stat().st_size > MAX_UPLOAD_SIZE_BYTES:
            raise IngestError("Uploaded file exceeds the 20 MB limit.")
        duration = get_video_duration_seconds(video_path)
        if duration > MAX_UPLOAD_DURATION_SECONDS:
            raise IngestError(
                f"Video is {duration:.1f}s long, exceeding the {MAX_UPLOAD_DURATION_SECONDS:.0f}s limit."
            )

    def validate_start_time(self, start_time: str) -> str:
        parse_iso_timestamp(start_time)
        return start_time.strip()

    def get_health(self) -> dict[str, Any]:
        api_ready = bool(os.getenv("GEMINI_API_KEY", "").strip())
        model_ready = bool(os.getenv("GEMINI_MODEL", "").strip())
        return {
            "status": "ok",
            "zones": self.rules.zones,
            "visit_gap_seconds": self.rules.visit_gap_seconds,
            "counts": self.store.get_counts(),
            "vision_enabled": api_ready and model_ready,
            "gemini_configured": api_ready,
            "gemini_model_configured": model_ready,
        }

    def get_policies(self) -> dict[str, Any]:
        self.reload_rules()
        return {
            "visit_gap_seconds": self.rules.visit_gap_seconds,
            "zones": self.rules.zones,
            "rules": [r.model_dump() for r in self.rules.rules],
        }

    def get_summary(self) -> dict[str, Any]:
        return build_summary(self.store)

    def ask(self, question: str) -> dict[str, Any]:
        return answer_question(self.store, question)

    def resolve_safe_image_path(self, frame_id: int) -> Path | None:
        frame = self.store.get_frame(frame_id)
        if not frame or not frame.get("image_path"):
            return None
        path = Path(str(frame["image_path"])).resolve()
        allowed_roots = [self.frames_dir.resolve(), self.data_dir.resolve()]
        if not any(root in path.parents or path == root for root in allowed_roots):
            return None
        return path if path.exists() else None
