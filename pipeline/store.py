"""All SQLite persistence lives in this module."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS frames (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    clip TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    zone TEXT NOT NULL,
    description TEXT NOT NULL,
    image_path TEXT
);

CREATE TABLE IF NOT EXISTS entities (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL,
    colour TEXT NOT NULL,
    zone TEXT NOT NULL,
    first_seen TEXT NOT NULL,
    last_seen TEXT NOT NULL,
    visits INTEGER NOT NULL DEFAULT 1,
    UNIQUE(type, colour, zone)
);

CREATE TABLE IF NOT EXISTS objects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id INTEGER NOT NULL,
    entity_id TEXT NOT NULL,
    type TEXT NOT NULL,
    colour TEXT NOT NULL,
    action TEXT NOT NULL DEFAULT '',
    bbox TEXT,
    FOREIGN KEY (frame_id) REFERENCES frames(id) ON DELETE CASCADE,
    FOREIGN KEY (entity_id) REFERENCES entities(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    time TEXT NOT NULL,
    rule TEXT NOT NULL,
    severity TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    visit TEXT NOT NULL,
    frame_ids TEXT NOT NULL,
    action TEXT NOT NULL,
    UNIQUE(rule, entity_id, visit),
    FOREIGN KEY (entity_id) REFERENCES entities(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS clips (
    id TEXT PRIMARY KEY,
    zone TEXT NOT NULL,
    start_time TEXT NOT NULL,
    source TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    processed_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_frames_clip ON frames(clip);
CREATE INDEX IF NOT EXISTS idx_frames_zone ON frames(zone);
CREATE INDEX IF NOT EXISTS idx_frames_timestamp ON frames(timestamp);
CREATE INDEX IF NOT EXISTS idx_objects_frame_id ON objects(frame_id);
CREATE INDEX IF NOT EXISTS idx_objects_type ON objects(type);
CREATE INDEX IF NOT EXISTS idx_objects_entity_id ON objects(entity_id);
CREATE INDEX IF NOT EXISTS idx_alerts_entity_id ON alerts(entity_id);
"""


def _parse_bbox(raw: Any) -> list[float] | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        vals = [float(v) for v in raw]
    except (TypeError, ValueError):
        return None
    if vals[2] <= vals[0] or vals[3] <= vals[1]:
        return None
    return vals


class Store:
    """Thin SQLite wrapper. All SQL statements in the app live here."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            # Safe migration for existing databases created before bbox column existed.
            cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(objects)").fetchall()}
            if "bbox" not in cols:
                conn.execute("ALTER TABLE objects ADD COLUMN bbox TEXT")

    def reset(self) -> None:
        """Clear all rows across tables (used when rebuilding from cache)."""
        with self._connect() as conn:
            conn.executescript(
                """
                DELETE FROM alerts;
                DELETE FROM objects;
                DELETE FROM frames;
                DELETE FROM entities;
                DELETE FROM clips;
                DELETE FROM sqlite_sequence WHERE name IN ('frames', 'objects', 'alerts');
                """
            )

    def upsert_clip(
        self,
        clip_id: str,
        zone: str,
        start_time: str,
        source: str,
        summary: str,
        processed_at: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO clips (id, zone, start_time, source, summary, processed_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    zone = excluded.zone,
                    start_time = excluded.start_time,
                    source = excluded.source,
                    summary = excluded.summary,
                    processed_at = excluded.processed_at
                """,
                (clip_id, zone, start_time, source, summary, processed_at),
            )

    def delete_clip_data(self, clip_id: str) -> list[str]:
        """Delete frames/objects/alerts for a clip before re-running it.

        Returns affected entity IDs so callers can recompute entity stats.
        """
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT DISTINCT o.entity_id
                FROM objects o
                JOIN frames f ON f.id = o.frame_id
                WHERE f.clip = ?
                """,
                (clip_id,),
            ).fetchall()
            affected = [str(r["entity_id"]) for r in rows]
            conn.execute("DELETE FROM alerts WHERE visit = ?", (clip_id,))
            conn.execute("DELETE FROM frames WHERE clip = ?", (clip_id,))
            conn.execute("DELETE FROM clips WHERE id = ?", (clip_id,))
            return affected

    def delete_orphan_entity(self, entity_id: str) -> None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM objects WHERE entity_id = ?",
                (entity_id,),
            ).fetchone()
            if row and int(row["cnt"]) == 0:
                conn.execute("DELETE FROM alerts WHERE entity_id = ?", (entity_id,))
                conn.execute("DELETE FROM entities WHERE id = ?", (entity_id,))

    def list_clips(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.zone, c.start_time, c.source, c.summary, c.processed_at,
                       COUNT(f.id) AS frame_count
                FROM clips c
                LEFT JOIN frames f ON f.clip = c.id
                GROUP BY c.id
                ORDER BY c.start_time ASC, c.id ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def insert_frame(
        self,
        clip: str,
        timestamp: str,
        zone: str,
        description: str,
        image_path: str | None = None,
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO frames (clip, timestamp, zone, description, image_path)
                VALUES (?, ?, ?, ?, ?)
                """,
                (clip, timestamp, zone, description, image_path),
            )
            return int(cur.lastrowid)

    def get_frame(self, frame_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, clip, timestamp, zone, description, image_path FROM frames WHERE id = ?",
                (frame_id,),
            ).fetchone()
            if not row:
                return None
            frame = dict(row)
            objs = conn.execute(
                """
                SELECT entity_id, type, colour, action, bbox
                FROM objects
                WHERE frame_id = ?
                ORDER BY id ASC
                """,
                (frame_id,),
            ).fetchall()
            frame["objects"] = [
                {
                    "entity_id": o["entity_id"],
                    "type": o["type"],
                    "colour": o["colour"],
                    "action": o["action"],
                    "bbox": _parse_bbox(o["bbox"]),
                }
                for o in objs
            ]
            return frame

    def find_entity(self, obj_type: str, colour: str, zone: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, type, colour, zone, first_seen, last_seen, visits
                FROM entities
                WHERE type = ? AND colour = ? AND zone = ?
                """,
                (obj_type, colour, zone),
            ).fetchone()
            return dict(row) if row else None

    def upsert_entity(
        self,
        entity_id: str,
        obj_type: str,
        colour: str,
        zone: str,
        first_seen: str,
        last_seen: str,
        visits: int,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO entities (id, type, colour, zone, first_seen, last_seen, visits)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    first_seen = excluded.first_seen,
                    last_seen = excluded.last_seen,
                    visits = excluded.visits
                """,
                (entity_id, obj_type, colour, zone, first_seen, last_seen, visits),
            )

    def update_entity_stats(
        self,
        entity_id: str,
        first_seen: str,
        last_seen: str,
        visits: int,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE entities
                SET first_seen = ?, last_seen = ?, visits = ?
                WHERE id = ?
                """,
                (first_seen, last_seen, visits, entity_id),
            )

    def list_entities(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, type, colour, zone, first_seen, last_seen, visits
                FROM entities
                ORDER BY first_seen ASC, id ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def insert_object(
        self,
        frame_id: int,
        entity_id: str,
        obj_type: str,
        colour: str,
        action: str,
        bbox: list[float] | None = None,
    ) -> int:
        parsed_bbox = _parse_bbox(bbox)
        bbox_json = json.dumps(parsed_bbox) if parsed_bbox is not None else None
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO objects (frame_id, entity_id, type, colour, action, bbox)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (frame_id, entity_id, obj_type, colour, action, bbox_json),
            )
            return int(cur.lastrowid)

    def get_entity_observations(self, entity_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT f.id AS frame_id, f.clip, f.timestamp, f.zone, o.action
                FROM objects o
                JOIN frames f ON f.id = o.frame_id
                WHERE o.entity_id = ?
                ORDER BY f.timestamp ASC, f.id ASC
                """,
                (entity_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def insert_alert(
        self,
        time: str,
        rule: str,
        severity: str,
        entity_id: str,
        visit: str,
        frame_ids: list[int],
        action: str,
    ) -> int | None:
        """Insert an alert if (rule, entity_id, visit) has not fired yet."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO alerts (time, rule, severity, entity_id, visit, frame_ids, action)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (time, rule, severity, entity_id, visit, json.dumps(frame_ids), action),
            )
            if cur.rowcount == 0:
                return None
            return int(cur.lastrowid)

    def list_alerts(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT a.id, a.time, a.rule, a.severity, a.entity_id, a.visit, a.frame_ids, a.action,
                       e.type AS entity_type, e.colour AS entity_colour, e.zone AS entity_zone,
                       e.visits AS entity_visits
                FROM alerts a
                LEFT JOIN entities e ON e.id = a.entity_id
                ORDER BY a.time DESC, a.id DESC
                """
            ).fetchall()
            result: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["frame_ids"] = json.loads(item["frame_ids"])
                result.append(item)
            return result

    def query_frames(
        self,
        obj: str | None = None,
        zone: str | None = None,
        from_ts: str | None = None,
        to_ts: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []

        if zone and zone.strip():
            clauses.append("LOWER(f.zone) = LOWER(?)")
            params.append(zone.strip())

        if from_ts and from_ts.strip():
            clauses.append("f.timestamp >= ?")
            params.append(from_ts.strip())

        if to_ts and to_ts.strip():
            clauses.append("f.timestamp <= ?")
            params.append(to_ts.strip())

        if obj and obj.strip():
            tokens = obj.strip().lower().split()
            if len(tokens) == 1:
                clauses.append(
                    """
                    EXISTS (
                        SELECT 1 FROM objects o2
                        WHERE o2.frame_id = f.id
                          AND LOWER(o2.type) = ?
                    )
                    """
                )
                params.append(tokens[0])
            else:
                # e.g. "blue truck" -> colour = "blue" AND type = "truck"
                clauses.append(
                    """
                    EXISTS (
                        SELECT 1 FROM objects o2
                        WHERE o2.frame_id = f.id
                          AND LOWER(o2.colour) = ?
                          AND LOWER(o2.type) = ?
                    )
                    """
                )
                params.extend([tokens[0], tokens[-1]])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT f.id, f.clip, f.timestamp, f.zone, f.description, f.image_path
            FROM frames f
            {where_sql}
            ORDER BY f.timestamp ASC, f.id ASC
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            frames: list[dict[str, Any]] = []
            for r in rows:
                frame = dict(r)
                objs = conn.execute(
                    """
                    SELECT entity_id, type, colour, action, bbox
                    FROM objects
                    WHERE frame_id = ?
                    ORDER BY id ASC
                    """,
                    (frame["id"],),
                ).fetchall()
                frame["objects"] = [
                    {
                        "entity_id": o["entity_id"],
                        "type": o["type"],
                        "colour": o["colour"],
                        "action": o["action"],
                        "bbox": _parse_bbox(o["bbox"]),
                    }
                    for o in objs
                ]
                frames.append(frame)
            return frames

    def list_events(self) -> list[dict[str, Any]]:
        """Return chronological object-level events joined with frame context."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT o.id, o.frame_id, o.entity_id, o.type, o.colour, o.action, o.bbox,
                       f.clip, f.timestamp, f.zone, f.description, f.image_path,
                       e.visits
                FROM objects o
                JOIN frames f ON f.id = o.frame_id
                JOIN entities e ON e.id = o.entity_id
                ORDER BY f.timestamp ASC, f.id ASC, o.id ASC
                """
            ).fetchall()
            events: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["bbox"] = _parse_bbox(item.get("bbox"))
                events.append(item)
            return events

    def get_counts(self) -> dict[str, int]:
        with self._connect() as conn:
            return {
                "clips": int(conn.execute("SELECT COUNT(*) FROM clips").fetchone()[0]),
                "frames": int(conn.execute("SELECT COUNT(*) FROM frames").fetchone()[0]),
                "objects": int(conn.execute("SELECT COUNT(*) FROM objects").fetchone()[0]),
                "entities": int(conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0]),
                "alerts": int(conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]),
            }
