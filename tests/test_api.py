"""API integration tests using FastAPI TestClient and isolated temp directories."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import create_app
from pipeline.runner import PipelineContext


def _make_context(tmp_path: Path) -> PipelineContext:
    data_dir = tmp_path / "data"
    (data_dir / "clips").mkdir(parents=True)
    (data_dir / "cache").mkdir(parents=True)
    (data_dir / "rules.yaml").write_text(
        (ROOT / "data" / "rules.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (data_dir / "telemetry.json").write_text(
        json.dumps({"clips": []}),
        encoding="utf-8",
    )
    return PipelineContext(
        data_dir=data_dir,
        db_path=tmp_path / "test.db",
        frames_dir=tmp_path / "frames",
        uploads_dir=tmp_path / "uploads",
    )


def test_text_frames_alerts_query_and_ask(tmp_path: Path) -> None:
    ctx = _make_context(tmp_path)
    with TestClient(create_app(ctx)) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert "gate" in health.json()["zones"]

        # Night person at gate -> alert
        res = client.post(
            "/api/text-frames",
            json={
                "clip_id": "night_gate",
                "zone": "gate",
                "start_time": "2026-06-01T00:01:00",
                "frames": [{"description": "Person standing at gate"}],
            },
        )
        assert res.status_code == 202
        job_id = res.json()["job_id"]
        job = client.get(f"/api/jobs/{job_id}").json()
        assert job["status"] == "done"

        # Daytime blue truck at garage -> no alert
        res2 = client.post(
            "/api/text-frames",
            json={
                "clip_id": "day_garage",
                "zone": "garage",
                "start_time": "2026-06-01T12:00:00",
                "frames": [{"description": "Blue truck parked at garage"}],
            },
        )
        assert res2.status_code == 202

        alerts = client.get("/api/alerts").json()
        assert len(alerts) == 1
        assert alerts[0]["rule"] == "person_at_gate_after_hours"

        truck_frames = client.get("/api/frames", params={"object": "truck"}).json()
        assert len(truck_frames) == 1
        assert truck_frames[0]["zone"] == "garage"

        ask_truck = client.post("/api/ask", json={"question": "Where was the blue truck?"}).json()
        assert ask_truck["grounded"] is True
        assert truck_frames[0]["id"] in ask_truck["frame_ids"]

        ask_missing = client.post("/api/ask", json={"question": "Was there a helicopter?"}).json()
        assert ask_missing["frame_ids"] == []
        assert "no matching records" in ask_missing["answer"].lower()

        policies = client.get("/api/policies")
        assert policies.status_code == 200
        assert len(policies.json()["rules"]) >= 1


def test_startup_rebuilds_from_cache(tmp_path: Path) -> None:
    ctx = _make_context(tmp_path)
    cache_payload = {
        "clip_id": "cached_demo",
        "zone": "gate",
        "start_time": "2026-06-01T00:02:00",
        "source": "sample",
        "model": "test",
        "summary": "Cached night gate clip.",
        "frames": [
            {
                "index": 0,
                "timestamp": "2026-06-01T00:02:00",
                "description": "Person at main gate.",
                "image_path": None,
                "objects": [{"type": "person", "colour": "dark", "action": "standing"}],
            }
        ],
    }
    (ctx.cache_dir / "cached_demo.json").write_text(json.dumps(cache_payload), encoding="utf-8")

    with TestClient(create_app(ctx)) as client:
        summary = client.get("/api/summary").json()
        assert summary["counts"]["frames"] == 1
        assert summary["counts"]["alerts"] == 1
