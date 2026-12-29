"""CSV serialization for persisted analysis evidence."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

from core.database import Database, ROOT


EXPORT_DIR = ROOT / "data" / "exports"


def csv_bytes(rows: list[dict[str, Any]]) -> bytes:
    if not rows:
        return b""
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def write_video_exports(
    db: Database,
    video_id: str,
    *,
    events: list[dict[str, Any]] | None = None,
    detections: list[dict[str, Any]] | None = None,
    telemetry: list[dict[str, Any]] | None = None,
) -> dict[str, tuple[Path, bytes]]:
    """Write exports from the same canonical per-video rows used by the dashboard."""
    if events is None:
        events = db.get_video_events(video_id)
    if detections is None:
        detections = db.search_detections(video_id=video_id, limit=5000)
    if telemetry is None:
        telemetry = db.search_telemetry(video_id)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    output: dict[str, tuple[Path, bytes]] = {}
    for kind, rows in (("events", events), ("detections", detections), ("telemetry", telemetry)):
        path = EXPORT_DIR / f"{video_id}_{kind}.csv"
        content = csv_bytes(rows)
        path.write_bytes(content)
        output[kind] = (path, content)
    return output
