import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Generator

from core.models import (
    AlertInput, DetectionInput, EventInput, FrameInput, ObservationInput,
    SceneAnalysisInput, TelemetryInput, ZoneInput,
)

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "droneguard.db"


def _stamp(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.astimezone()
    return value.isoformat(timespec="microseconds" if value.microsecond else "seconds")


def _aware(value: datetime) -> datetime:
    return value.astimezone() if value.tzinfo is None else value


class Database:
    def __init__(self, path: str | Path = DB_PATH) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS videos (
                    id TEXT PRIMARY KEY, filename TEXT NOT NULL, file_path TEXT NOT NULL,
                    created_at TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'upload',
                    analysis_status TEXT NOT NULL DEFAULT 'pending',
                    analysis_mode TEXT NOT NULL DEFAULT 'simulated',
                    fps REAL, duration_s REAL, width INTEGER, height INTEGER,
                    capture_start_at TEXT
                );
                CREATE TABLE IF NOT EXISTS frames (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, video_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL, description TEXT NOT NULL,
                    image_path TEXT, simulated INTEGER NOT NULL,
                    video_offset_s REAL NOT NULL DEFAULT 0, width INTEGER, height INTEGER,
                    FOREIGN KEY(video_id) REFERENCES videos(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_id TEXT NOT NULL, frame_id INTEGER NOT NULL,
                    timestamp TEXT NOT NULL, class_id INTEGER NOT NULL,
                    class_name TEXT NOT NULL, confidence REAL NOT NULL,
                    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
                    frame_width INTEGER NOT NULL, frame_height INTEGER NOT NULL,
                    tracking_id INTEGER, smoothed_class_name TEXT,
                    FOREIGN KEY(video_id) REFERENCES videos(id) ON DELETE CASCADE,
                    FOREIGN KEY(frame_id) REFERENCES frames(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS monitored_zones (
                    video_id TEXT PRIMARY KEY, name TEXT NOT NULL,
                    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
                    loiter_threshold_s INTEGER NOT NULL DEFAULT 60,
                    FOREIGN KEY(video_id) REFERENCES videos(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS telemetry (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, video_id TEXT, source TEXT NOT NULL DEFAULT 'simulated',
                    timestamp TEXT NOT NULL,
                    latitude REAL NOT NULL, longitude REAL NOT NULL, altitude_m REAL NOT NULL,
                    speed_mps REAL NOT NULL, flight_mode TEXT NOT NULL, battery_pct REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS observations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, video_id TEXT NOT NULL,
                    frame_id INTEGER, timestamp TEXT NOT NULL, object_id TEXT NOT NULL,
                    object_type TEXT NOT NULL, zone TEXT NOT NULL, activity TEXT NOT NULL,
                    description TEXT NOT NULL, simulated INTEGER NOT NULL,
                    FOREIGN KEY(video_id) REFERENCES videos(id) ON DELETE CASCADE,
                    FOREIGN KEY(frame_id) REFERENCES frames(id) ON DELETE SET NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL,
                    event_type TEXT NOT NULL, object_id TEXT, description TEXT NOT NULL,
                    evidence TEXT NOT NULL, severity TEXT NOT NULL,
                    video_id TEXT, frame_id INTEGER, source TEXT NOT NULL DEFAULT 'legacy',
                    first_observed_at TEXT, last_observed_at TEXT,
                    first_video_offset_s REAL, last_video_offset_s REAL,
                    duration_seconds REAL, threshold_seconds REAL,
                    evidence_frame_ids TEXT NOT NULL DEFAULT '[]',
                    FOREIGN KEY(video_id) REFERENCES videos(id) ON DELETE SET NULL,
                    FOREIGN KEY(frame_id) REFERENCES frames(id) ON DELETE SET NULL
                );
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL,
                    title TEXT NOT NULL, severity TEXT NOT NULL, reason TEXT NOT NULL,
                    evidence TEXT NOT NULL, event_id INTEGER,
                    frame_id INTEGER,
                    FOREIGN KEY(event_id) REFERENCES events(id) ON DELETE SET NULL,
                    FOREIGN KEY(frame_id) REFERENCES frames(id) ON DELETE SET NULL
                );
                CREATE TABLE IF NOT EXISTS scene_analyses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, video_id TEXT NOT NULL UNIQUE,
                    model_name TEXT NOT NULL, status TEXT NOT NULL,
                    scene_description TEXT NOT NULL DEFAULT '',
                    observed_objects_json TEXT NOT NULL DEFAULT '[]',
                    activities_json TEXT NOT NULL DEFAULT '[]',
                    potential_hazards_json TEXT NOT NULL DEFAULT '[]',
                    scene_changes_json TEXT NOT NULL DEFAULT '[]',
                    evidence_frame_ids_json TEXT NOT NULL DEFAULT '[]',
                    sampled_frame_ids_json TEXT NOT NULL DEFAULT '[]',
                    uncertainties_json TEXT NOT NULL DEFAULT '[]',
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(video_id) REFERENCES videos(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_observations_object_time
                    ON observations(object_id, timestamp);
                CREATE INDEX IF NOT EXISTS idx_events_time ON events(timestamp);
                CREATE INDEX IF NOT EXISTS idx_detections_track_time ON detections(video_id,tracking_id,timestamp);
                CREATE TABLE IF NOT EXISTS app_migrations (
                    name TEXT PRIMARY KEY, applied_at TEXT NOT NULL
                );
                """
            )
            self._ensure_columns(conn, "frames", {
                "video_offset_s": "REAL NOT NULL DEFAULT 0", "width": "INTEGER", "height": "INTEGER",
            })
            self._ensure_columns(conn, "detections", {"smoothed_class_name": "TEXT"})
            self._ensure_columns(conn, "monitored_zones", {
                "loiter_threshold_s": "INTEGER NOT NULL DEFAULT 60",
            })
            self._ensure_columns(conn, "videos", {
                "analysis_status": "TEXT NOT NULL DEFAULT 'pending'",
                "analysis_mode": "TEXT NOT NULL DEFAULT 'simulated'",
                "fps": "REAL", "duration_s": "REAL", "width": "INTEGER", "height": "INTEGER",
                "capture_start_at": "TEXT",
            })
            self._ensure_columns(conn, "events", {
                "video_id": "TEXT", "frame_id": "INTEGER",
                "source": "TEXT NOT NULL DEFAULT 'legacy'",
                "first_observed_at": "TEXT", "last_observed_at": "TEXT",
                "first_video_offset_s": "REAL", "last_video_offset_s": "REAL",
                "duration_seconds": "REAL", "threshold_seconds": "REAL",
                "evidence_frame_ids": "TEXT NOT NULL DEFAULT '[]'",
            })
            self._ensure_columns(conn, "alerts", {"frame_id": "INTEGER"})
            self._ensure_columns(conn, "telemetry", {
                "video_id": "TEXT", "source": "TEXT NOT NULL DEFAULT 'simulated'",
            })
            unlinked = conn.execute(
                "SELECT id,object_id,timestamp FROM events WHERE video_id IS NULL AND object_id IS NOT NULL"
            ).fetchall()
            for event in unlinked:
                observation = conn.execute(
                    """SELECT video_id,frame_id FROM observations WHERE object_id=?
                       ORDER BY ABS(julianday(timestamp)-julianday(?)) LIMIT 1""",
                    (event["object_id"], event["timestamp"]),
                ).fetchone()
                if observation:
                    conn.execute(
                        "UPDATE events SET video_id=?,frame_id=? WHERE id=?",
                        (observation["video_id"], observation["frame_id"], event["id"]),
                    )
            conn.execute(
                """UPDATE alerts SET frame_id=(SELECT e.frame_id FROM events e WHERE e.id=alerts.event_id)
                   WHERE frame_id IS NULL AND event_id IS NOT NULL"""
            )

    @staticmethod
    def _ensure_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
        existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        for name, declaration in columns.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}")

    def add_video(
        self,
        video_id: str,
        filename: str,
        file_path: str,
        source: str = "upload",
        capture_start_at: datetime | None = None,
    ) -> None:
        created_at = datetime.now().astimezone()
        with self.connect() as conn:
            conn.execute(
                """INSERT INTO videos(id,filename,file_path,created_at,source,capture_start_at)
                   VALUES(?,?,?,?,?,?)""",
                (video_id, filename, file_path, _stamp(created_at), source,
                 _stamp(capture_start_at) if capture_start_at else None),
            )

    def update_video(self, video_id: str, **fields: Any) -> None:
        allowed = {
            "analysis_status", "analysis_mode", "fps", "duration_s", "width", "height",
            "capture_start_at",
        }
        updates = {name: value for name, value in fields.items() if name in allowed}
        if not updates:
            return
        assignments = ", ".join(f"{name}=?" for name in updates)
        with self.connect() as conn:
            conn.execute(f"UPDATE videos SET {assignments} WHERE id=?", [*updates.values(), video_id])

    def get_video(self, video_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM videos WHERE id=?", (video_id,)).fetchone()
            return dict(row) if row else None

    def add_frame(self, frame: FrameInput) -> int:
        with self.connect() as conn:
            cursor = conn.execute(
                """INSERT INTO frames(video_id,timestamp,description,image_path,simulated,video_offset_s,width,height)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (frame.video_id, _stamp(frame.timestamp), frame.description, frame.image_path,
                 int(frame.simulated), frame.video_offset_s, frame.width, frame.height),
            )
            return int(cursor.lastrowid)

    def add_detection(self, item: DetectionInput) -> int:
        with self.connect() as conn:
            cursor = conn.execute(
                """INSERT INTO detections(video_id,frame_id,timestamp,class_id,class_name,confidence,
                   x1,y1,x2,y2,frame_width,frame_height,tracking_id,smoothed_class_name)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (item.video_id, item.frame_id, _stamp(item.timestamp), item.class_id, item.class_name,
                 item.confidence, item.x1, item.y1, item.x2, item.y2, item.frame_width,
                 item.frame_height, item.tracking_id, item.smoothed_class_name or item.class_name),
            )
            return int(cursor.lastrowid)

    def smooth_track_classes(self, video_id: str) -> dict[int, str]:
        """Store a stable majority class per track without overwriting raw YOLO output."""
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT d.id,d.tracking_id,d.class_name,f.video_offset_s
                   FROM detections d JOIN frames f ON f.id=d.frame_id
                   WHERE d.video_id=? ORDER BY f.video_offset_s,d.frame_id,d.id""",
                (video_id,),
            ).fetchall()
            observations: dict[int, list[str]] = {}
            for row in rows:
                if row["tracking_id"] is not None:
                    observations.setdefault(int(row["tracking_id"]), []).append(row["class_name"])
            stable: dict[int, str] = {}
            for tracking_id, classes in observations.items():
                counts: dict[str, int] = {}
                for class_name in classes:
                    counts[class_name] = counts.get(class_name, 0) + 1
                stable[tracking_id] = max(
                    counts, key=lambda class_name: (counts[class_name], -classes.index(class_name))
                )
            conn.executemany(
                "UPDATE detections SET smoothed_class_name=? WHERE video_id=? AND tracking_id=?",
                [(class_name, video_id, track_id) for track_id, class_name in stable.items()],
            )
            conn.execute(
                "UPDATE detections SET smoothed_class_name=class_name WHERE video_id=? AND tracking_id IS NULL",
                (video_id,),
            )
            return stable

    def save_zone(self, zone: ZoneInput) -> None:
        with self.connect() as conn:
            conn.execute(
                """INSERT INTO monitored_zones(video_id,name,x1,y1,x2,y2,loiter_threshold_s) VALUES(?,?,?,?,?,?,?)
                   ON CONFLICT(video_id) DO UPDATE SET name=excluded.name,x1=excluded.x1,y1=excluded.y1,
                   x2=excluded.x2,y2=excluded.y2,loiter_threshold_s=excluded.loiter_threshold_s""",
                (zone.video_id, zone.name, zone.x1, zone.y1, zone.x2, zone.y2, zone.loiter_threshold_s),
            )

    def get_zone(self, video_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM monitored_zones WHERE video_id=?", (video_id,)).fetchone()
            return dict(row) if row else None

    def add_telemetry(self, item: TelemetryInput) -> int:
        with self.connect() as conn:
            cursor = conn.execute(
                """INSERT INTO telemetry(video_id,source,timestamp,latitude,longitude,altitude_m,speed_mps,
                   flight_mode,battery_pct) VALUES(?,?,?,?,?,?,?,?,?)""",
                (item.video_id, item.source, _stamp(item.timestamp), item.latitude, item.longitude,
                 item.altitude_m, item.speed_mps, item.flight_mode, item.battery_pct),
            )
            return int(cursor.lastrowid)

    def telemetry_exists(self, video_id: str, source: str, timestamp: datetime) -> bool:
        with self.connect() as conn:
            return conn.execute(
                "SELECT 1 FROM telemetry WHERE video_id=? AND source=? AND timestamp=? LIMIT 1",
                (video_id, source, _stamp(timestamp)),
            ).fetchone() is not None

    def search_telemetry(self, video_id: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM telemetry"
        args: list[Any] = []
        if video_id:
            sql += " WHERE video_id=?"
            args.append(video_id)
        sql += " ORDER BY timestamp DESC,id DESC"
        with self.connect() as conn:
            return [dict(row) for row in conn.execute(sql, args)]

    def clear_video_analysis(self, video_id: str) -> None:
        """Replace only this upload's YOLO-derived rows before a fresh analysis."""
        with self.connect() as conn:
            conn.execute("DELETE FROM scene_analyses WHERE video_id=?", (video_id,))
            conn.execute(
                """DELETE FROM alerts WHERE event_id IN
                   (SELECT id FROM events WHERE video_id=? AND source IN ('real_yolo','legacy'))""",
                (video_id,),
            )
            conn.execute(
                "DELETE FROM events WHERE video_id=? AND source IN ('real_yolo','legacy')",
                (video_id,),
            )
            conn.execute("DELETE FROM detections WHERE video_id=?", (video_id,))
            conn.execute("DELETE FROM frames WHERE video_id=? AND simulated=0", (video_id,))

    def repair_legacy_events(self) -> list[str]:
        """Repair legacy event provenance and return real videos needing re-derivation."""
        migration = "event_provenance_v1"
        with self.connect() as conn:
            if conn.execute(
                "SELECT 1 FROM app_migrations WHERE name=?", (migration,)
            ).fetchone():
                return []
            legacy = conn.execute(
                """SELECT e.*,v.source AS video_source,v.analysis_mode
                   FROM events e LEFT JOIN videos v ON v.id=e.video_id WHERE e.source='legacy'"""
            ).fetchall()
            real_video_ids: set[str] = set()
            for event in legacy:
                video_id = event["video_id"]
                if not video_id:
                    conn.execute("DELETE FROM alerts WHERE event_id=?", (event["id"],))
                    conn.execute("DELETE FROM events WHERE id=?", (event["id"],))
                    continue
                if video_id and event["analysis_mode"] == "real_yolo":
                    conn.execute(
                        "DELETE FROM alerts WHERE event_id=?",
                        (event["id"],),
                    )
                    conn.execute("DELETE FROM events WHERE id=?", (event["id"],))
                    real_video_ids.add(video_id)
                    continue
                source = "simulated_demo" if event["video_source"] == "demo" else "simulated_observation"
                obs = []
                if video_id and event["object_id"]:
                    obs = conn.execute(
                        """SELECT * FROM observations WHERE video_id=? AND object_id=?
                           ORDER BY timestamp""",
                        (video_id, event["object_id"]),
                    ).fetchall()
                if event["event_type"] in {"gate_loitering", "person_loitering"}:
                    person_rows = [row for row in obs if row["object_type"] == "person"]
                    if len(person_rows) < 2:
                        conn.execute("DELETE FROM alerts WHERE event_id=?", (event["id"],))
                        conn.execute("DELETE FROM events WHERE id=?", (event["id"],))
                        continue
                    first_at = _aware(datetime.fromisoformat(person_rows[0]["timestamp"]))
                    last_at = _aware(datetime.fromisoformat(person_rows[-1]["timestamp"]))
                    if (last_at - first_at).total_seconds() < 60 or not any(
                        "gate" in row["description"].casefold() for row in person_rows
                    ):
                        conn.execute("DELETE FROM alerts WHERE event_id=?", (event["id"],))
                        conn.execute("DELETE FROM events WHERE id=?", (event["id"],))
                        continue
                    frame_ids = [row["frame_id"] for row in person_rows if row["frame_id"] is not None]
                    conn.execute(
                        """UPDATE events SET source=?,first_observed_at=?,last_observed_at=?,
                           duration_seconds=?,threshold_seconds=60,evidence_frame_ids=?
                           WHERE id=?""",
                        (source, _stamp(first_at), _stamp(last_at), (last_at-first_at).total_seconds(),
                         json.dumps(frame_ids), event["id"]),
                    )
                else:
                    frame_ids = [row["frame_id"] for row in obs if row["frame_id"] is not None]
                    conn.execute(
                        "UPDATE events SET source=?,evidence_frame_ids=? WHERE id=?",
                        (source, json.dumps(frame_ids), event["id"]),
                    )

            # Old seeded telemetry has no session key. Link only samples near demo frames.
            demo_video = conn.execute(
                "SELECT 1 FROM videos WHERE id='demo-patrol' AND source='demo'"
            ).fetchone()
            if demo_video:
                conn.execute(
                    """UPDATE telemetry SET video_id='demo-patrol'
                       WHERE video_id IS NULL AND source='simulated' AND EXISTS(
                         SELECT 1 FROM frames f WHERE f.video_id='demo-patrol'
                         AND ABS((julianday(f.timestamp)-julianday(telemetry.timestamp))*86400.0)<=300
                       )"""
                )
            conn.execute(
                "INSERT OR REPLACE INTO app_migrations(name,applied_at) VALUES(?,?)",
                (migration, _stamp(datetime.now().astimezone())),
            )
            return sorted(real_video_ids)

    def prepare_real_event_rebuild(self) -> list[str]:
        """Invalidate prior real-YOLO derived events once so current rules regenerate them."""
        migration = "real_event_rebuild_v2"
        with self.connect() as conn:
            if conn.execute(
                "SELECT 1 FROM app_migrations WHERE name=?", (migration,)
            ).fetchone():
                return []
            videos = conn.execute(
                """SELECT id FROM videos WHERE analysis_mode='real_yolo'
                   AND analysis_status='complete'"""
            ).fetchall()
            video_ids = [row["id"] for row in videos]
            for video_id in video_ids:
                conn.execute(
                    """DELETE FROM alerts WHERE event_id IN
                       (SELECT id FROM events WHERE video_id=? AND source='real_yolo')""",
                    (video_id,),
                )
                conn.execute(
                    "DELETE FROM events WHERE video_id=? AND source='real_yolo'",
                    (video_id,),
                )

            for event in conn.execute(
                """SELECT id,duration_seconds,threshold_seconds FROM events
                   WHERE source='simulated_demo' AND event_type IN ('gate_loitering','person_loitering')"""
            ).fetchall():
                duration = float(event["duration_seconds"] or 0)
                threshold = float(event["threshold_seconds"] or 60)
                severity = "high" if duration >= threshold * 2 else "medium"
                conn.execute("UPDATE events SET severity=? WHERE id=?", (severity, event["id"]))
                conn.execute(
                    "UPDATE alerts SET severity=? WHERE event_id=?",
                    (severity, event["id"]),
                )

            invalid_night_events = conn.execute(
                """SELECT e.id FROM events e WHERE e.source='simulated_demo'
                   AND e.event_type IN ('night_activity','unusual_night_activity')
                   AND NOT EXISTS(SELECT 1 FROM observations o WHERE o.video_id=e.video_id
                     AND o.object_id=e.object_id AND o.object_type='person')"""
            ).fetchall()
            for event in invalid_night_events:
                conn.execute("DELETE FROM alerts WHERE event_id=?", (event["id"],))
                conn.execute("DELETE FROM events WHERE id=?", (event["id"],))

            conn.execute(
                "INSERT OR REPLACE INTO app_migrations(name,applied_at) VALUES(?,?)",
                (migration, _stamp(datetime.now().astimezone())),
            )
            return video_ids

    def prepare_smoothed_event_rebuild(self) -> list[str]:
        """Rebuild completed real-video events after class smoothing is enabled."""
        migration = "real_event_temporal_metadata_v4"
        with self.connect() as conn:
            if conn.execute(
                "SELECT 1 FROM app_migrations WHERE name=?", (migration,)
            ).fetchone():
                return []
            videos = conn.execute(
                """SELECT id FROM videos WHERE analysis_mode='real_yolo'
                   AND analysis_status='complete'"""
            ).fetchall()
            video_ids = [row["id"] for row in videos]
            for video_id in video_ids:
                conn.execute(
                    """DELETE FROM alerts WHERE event_id IN
                       (SELECT id FROM events WHERE video_id=? AND source='real_yolo')""",
                    (video_id,),
                )
                conn.execute(
                    "DELETE FROM events WHERE video_id=? AND source='real_yolo'",
                    (video_id,),
                )
            conn.execute(
                "INSERT OR REPLACE INTO app_migrations(name,applied_at) VALUES(?,?)",
                (migration, _stamp(datetime.now().astimezone())),
            )
            return video_ids

    def add_observation(self, item: ObservationInput) -> int:
        with self.connect() as conn:
            cursor = conn.execute(
                """INSERT INTO observations(video_id,frame_id,timestamp,object_id,object_type,zone,activity,description,simulated)
                   VALUES(?,?,?,?,?,?,?,?,?)""",
                (item.video_id, item.frame_id, _stamp(item.timestamp), item.object_id, item.object_type,
                 item.zone, item.activity, item.description, int(item.simulated)),
            )
            return int(cursor.lastrowid)

    def add_event(self, item: EventInput) -> int:
        with self.connect() as conn:
            cursor = conn.execute(
                """INSERT INTO events(timestamp,event_type,object_id,description,evidence,severity,video_id,frame_id,
                   source,first_observed_at,last_observed_at,first_video_offset_s,last_video_offset_s,
                   duration_seconds,threshold_seconds,evidence_frame_ids)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (_stamp(item.timestamp), item.event_type, item.object_id, item.description, item.evidence,
                 item.severity, item.video_id, item.frame_id, item.source,
                 _stamp(item.first_observed_at) if item.first_observed_at else None,
                 _stamp(item.last_observed_at) if item.last_observed_at else None,
                 item.first_video_offset_s, item.last_video_offset_s, item.duration_seconds,
                 item.threshold_seconds, json.dumps(item.evidence_frame_ids)),
            )
            return int(cursor.lastrowid)

    def add_alert(self, item: AlertInput) -> int:
        with self.connect() as conn:
            cursor = conn.execute(
                """INSERT INTO alerts(timestamp,title,severity,reason,evidence,event_id,frame_id)
                   VALUES(?,?,?,?,?,?,?)""",
                (_stamp(item.timestamp), item.title, item.severity, item.reason, item.evidence,
                 item.event_id, item.frame_id),
            )
            return int(cursor.lastrowid)

    def save_scene_analysis(self, item: SceneAnalysisInput) -> int:
        """Persist Gemini observations separately from events and alerts."""
        values = (
            item.video_id, item.model_name, item.status, item.scene_description,
            json.dumps(item.observed_objects), json.dumps(item.activities),
            json.dumps(item.potential_hazards), json.dumps(item.scene_changes),
            json.dumps(item.evidence_frame_ids), json.dumps(item.sampled_frame_ids),
            json.dumps(item.uncertainties), item.error_message,
            _stamp(datetime.now().astimezone()),
        )
        with self.connect() as conn:
            conn.execute(
                """INSERT INTO scene_analyses(
                     video_id,model_name,status,scene_description,observed_objects_json,
                     activities_json,potential_hazards_json,scene_changes_json,
                     evidence_frame_ids_json,sampled_frame_ids_json,uncertainties_json,
                     error_message,created_at
                   ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(video_id) DO UPDATE SET
                     model_name=excluded.model_name,status=excluded.status,
                     scene_description=excluded.scene_description,
                     observed_objects_json=excluded.observed_objects_json,
                     activities_json=excluded.activities_json,
                     potential_hazards_json=excluded.potential_hazards_json,
                     scene_changes_json=excluded.scene_changes_json,
                     evidence_frame_ids_json=excluded.evidence_frame_ids_json,
                     sampled_frame_ids_json=excluded.sampled_frame_ids_json,
                     uncertainties_json=excluded.uncertainties_json,
                     error_message=excluded.error_message,created_at=excluded.created_at""",
                values,
            )
            row = conn.execute(
                "SELECT id FROM scene_analyses WHERE video_id=?", (item.video_id,)
            ).fetchone()
            return int(row["id"])

    def get_scene_analysis(self, video_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM scene_analyses WHERE video_id=?", (video_id,)
            ).fetchone()
        if row is None:
            return None
        result = dict(row)
        for field in (
            "observed_objects", "activities", "potential_hazards", "scene_changes",
            "evidence_frame_ids", "sampled_frame_ids", "uncertainties",
        ):
            result[field] = json.loads(result.pop(f"{field}_json"))
        return result

    def list_rows(self, table: str, limit: int = 200) -> list[dict[str, Any]]:
        allowed = {
            "videos", "frames", "detections", "telemetry", "observations", "events",
            "alerts", "scene_analyses",
        }
        if table not in allowed:
            raise ValueError(f"Unsupported table: {table}")
        with self.connect() as conn:
            return [dict(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY id DESC LIMIT ?", (limit,))]

    def search_events(
        self, query: str = "", event_type: str | None = None,
        video_id: str | None = None, source: str | None = None,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM events WHERE (description LIKE ? OR evidence LIKE ? OR event_type LIKE ? OR COALESCE(object_id,'') LIKE ?)"
        term = f"%{query}%"
        args: list[Any] = [term, term, term, term]
        if event_type:
            sql += " AND event_type = ?"
            args.append(event_type)
        if video_id:
            sql += " AND video_id = ?"
            args.append(video_id)
        if source:
            sql += " AND source = ?"
            args.append(source)
        sql += " ORDER BY timestamp DESC"
        with self.connect() as conn:
            return [dict(row) for row in conn.execute(sql, args)]

    def get_frame_history(self, object_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        sql = """SELECT f.*, o.object_id, o.object_type, o.zone, o.activity,
                        o.description AS observation, d.class_name, d.smoothed_class_name,
                        d.confidence, d.tracking_id, d.x1, d.y1, d.x2, d.y2
                 FROM frames f LEFT JOIN observations o ON o.frame_id=f.id
                 LEFT JOIN detections d ON d.frame_id=f.id"""
        args: list[Any] = []
        if object_id:
            if ":" in object_id:
                video_id, tracking_id = object_id.rsplit(":", 1)
                sql += """ WHERE o.object_id = ? OR
                           (d.video_id = ? AND CAST(d.tracking_id AS TEXT) = ?)"""
                args.extend((object_id, video_id, tracking_id))
            else:
                sql += " WHERE o.object_id = ? OR CAST(d.tracking_id AS TEXT) = ?"
                args.extend((object_id, object_id))
        sql += " ORDER BY f.timestamp DESC LIMIT ?"
        args.append(limit)
        with self.connect() as conn:
            return [dict(row) for row in conn.execute(sql, args)]

    def get_object_timeline(self, object_id: str) -> list[dict[str, Any]]:
        video_id: str | None = None
        tracking_id = object_id
        if ":" in object_id:
            video_id, tracking_id = object_id.rsplit(":", 1)
        with self.connect() as conn:
            observations_sql = "SELECT * FROM observations WHERE object_id=? ORDER BY timestamp"
            observations_args: list[Any] = [object_id]
            detection_sql = """SELECT d.*,f.video_offset_s FROM detections d JOIN frames f ON f.id=d.frame_id
                               WHERE CAST(d.tracking_id AS TEXT)=?"""
            detection_args: list[Any] = [tracking_id]
            if video_id:
                detection_sql += " AND d.video_id=?"
                detection_args.append(video_id)
            detection_sql += " ORDER BY f.video_offset_s,d.id"
            observations = conn.execute(
                observations_sql, observations_args
            )
            detected = conn.execute(
                detection_sql, detection_args
            )
            return sorted(
                [dict(row) for row in observations] + [dict(row) for row in detected],
                key=lambda row: row["timestamp"],
            )

    def search_detections(
        self,
        class_name: str | None = None,
        video_id: str | None = None,
        limit: int = 1000,
        *,
        raw_class: bool = False,
    ) -> list[dict[str, Any]]:
        sql = """SELECT d.*, f.image_path, f.video_offset_s FROM detections d
                 JOIN frames f ON f.id=d.frame_id WHERE 1=1"""
        args: list[Any] = []
        if class_name:
            class_column = "d.class_name" if raw_class else "COALESCE(d.smoothed_class_name,d.class_name)"
            sql += f" AND lower({class_column})=lower(?)"
            args.append(class_name)
        if video_id:
            sql += " AND d.video_id=?"
            args.append(video_id)
        sql += " ORDER BY f.video_offset_s,d.id LIMIT ?"
        args.append(limit)
        with self.connect() as conn:
            return [dict(row) for row in conn.execute(sql, args)]

    def get_video_events(
        self, video_id: str, source: str | None = None, query: str = ""
    ) -> list[dict[str, Any]]:
        return self.search_events(query=query, video_id=video_id, source=source)

    def search_frames(
        self,
        video_id: str,
        *,
        start_offset_s: float | None = None,
        end_offset_s: float | None = None,
        object_class: str | None = None,
        start_time: str | None = None,
        end_time: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return every indexed sampled frame, including frames with zero detections."""
        sql = """SELECT f.*,
                   (SELECT COUNT(*) FROM detections d WHERE d.frame_id=f.id) AS detection_count,
                   (SELECT group_concat(DISTINCT COALESCE(d.smoothed_class_name,d.class_name))
                    FROM detections d WHERE d.frame_id=f.id) AS object_classes
                 FROM frames f WHERE f.video_id=?"""
        args: list[Any] = [video_id]
        if start_offset_s is not None:
            sql += " AND f.video_offset_s >= ?"
            args.append(start_offset_s)
        if end_offset_s is not None:
            sql += " AND f.video_offset_s <= ?"
            args.append(end_offset_s)
        if start_time:
            sql += " AND f.timestamp >= ?"
            args.append(start_time)
        if end_time:
            sql += " AND f.timestamp <= ?"
            args.append(end_time)
        if object_class:
            sql += """ AND EXISTS(SELECT 1 FROM detections d WHERE d.frame_id=f.id
                      AND lower(COALESCE(d.smoothed_class_name,d.class_name))=lower(?))"""
            args.append(object_class)
        sql += " ORDER BY f.video_offset_s,f.id"
        with self.connect() as conn:
            rows = [dict(row) for row in conn.execute(sql, args)]
            for row in rows:
                nearest = conn.execute(
                    """SELECT t.*,ABS((julianday(t.timestamp)-julianday(?))*86400.0) AS delta_s
                       FROM telemetry t WHERE t.video_id=?
                       ORDER BY ABS((julianday(t.timestamp)-julianday(?))*86400.0) LIMIT 1""",
                    (row["timestamp"], video_id, row["timestamp"]),
                ).fetchone()
                if nearest and nearest["delta_s"] <= 2.0:
                    row.update({
                        "telemetry_id": nearest["id"],
                        "telemetry_source": nearest["source"],
                        "telemetry_timestamp": nearest["timestamp"],
                        "telemetry_delta_s": nearest["delta_s"],
                        "telemetry_flight_mode": nearest["flight_mode"],
                        "telemetry_altitude_m": nearest["altitude_m"],
                        "telemetry_speed_mps": nearest["speed_mps"],
                        "telemetry_battery_pct": nearest["battery_pct"],
                    })
                else:
                    row.update({
                        "telemetry_id": None, "telemetry_source": None,
                        "telemetry_timestamp": None, "telemetry_delta_s": None,
                        "telemetry_flight_mode": None,
                        "telemetry_altitude_m": None, "telemetry_speed_mps": None,
                        "telemetry_battery_pct": None,
                    })
        return rows

    def migration_applied(self, name: str) -> bool:
        with self.connect() as conn:
            return conn.execute("SELECT 1 FROM app_migrations WHERE name=?", (name,)).fetchone() is not None

    def mark_migration_applied(self, name: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO app_migrations(name,applied_at) VALUES(?,?)",
                (name, _stamp(datetime.now().astimezone())),
            )

    def get_alert_evidence(self, alert_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                """SELECT a.*, f.image_path, f.timestamp AS frame_timestamp,
                          f.video_offset_s, e.event_type, e.description AS event_description,
                          e.video_id, e.source AS event_source, e.evidence_frame_ids,
                          d.class_name, d.smoothed_class_name, d.confidence, d.tracking_id,
                          d.x1, d.y1, d.x2, d.y2
                   FROM alerts a LEFT JOIN events e ON e.id=a.event_id
                   LEFT JOIN frames f ON f.id=COALESCE(a.frame_id,e.frame_id)
                   LEFT JOIN detections d ON d.frame_id=f.id AND
                     (e.object_id IS NULL OR CAST(d.tracking_id AS TEXT)=
                      CASE WHEN instr(e.object_id, ':') > 0
                           THEN substr(e.object_id, instr(e.object_id, ':') + 1)
                           ELSE e.object_id END)
                   WHERE a.id=?""", (alert_id,)
            ).fetchone()
            return dict(row) if row else None

    def event_exists(
        self, event_type: str, object_id: str | None, timestamp: datetime, video_id: str | None = None
    ) -> bool:
        with self.connect() as conn:
            row = conn.execute(
                """SELECT 1 FROM events WHERE event_type=? AND object_id IS ? AND timestamp=?
                   AND video_id IS ? LIMIT 1""",
                (event_type, object_id, _stamp(timestamp), video_id),
            ).fetchone()
            return row is not None

    def counts(self) -> dict[str, int]:
        tables = ("videos", "frames", "detections", "observations", "events", "alerts")
        with self.connect() as conn:
            return {table: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]) for table in tables}

    def seed_exists(self) -> bool:
        with self.connect() as conn:
            return conn.execute("SELECT 1 FROM videos WHERE id='demo-patrol'").fetchone() is not None


def search_events(
    query: str = "", event_type: str | None = None, video_id: str | None = None,
    source: str | None = None,
) -> list[dict[str, Any]]:
    return Database().search_events(query, event_type, video_id, source)


def get_frame_history(object_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    return Database().get_frame_history(object_id, limit)


def get_object_timeline(object_id: str) -> list[dict[str, Any]]:
    return Database().get_object_timeline(object_id)


def get_alert_evidence(alert_id: int) -> dict[str, Any] | None:
    return Database().get_alert_evidence(alert_id)
