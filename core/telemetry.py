import csv
import io
from datetime import datetime, timedelta, timezone
from typing import IO

from core.database import Database
from core.models import TelemetryInput


def seed_telemetry(db: Database, base: datetime | None = None) -> None:
    base = base or datetime.now(timezone.utc)
    values = [
        (0, 37.42198, -122.08400, 42, 0.0, "HOVER", 91),
        (1, 37.42210, -122.08390, 45, 2.4, "PATROL", 89),
        (2, 37.42225, -122.08380, 46, 3.1, "PATROL", 87),
        (3, 37.42210, -122.08390, 44, 1.2, "RETURN", 85),
    ]
    for minute, lat, lon, alt, speed, mode, battery in values:
        db.add_telemetry(TelemetryInput(
            video_id="demo-patrol", source="simulated",
            timestamp=base + timedelta(minutes=minute), latitude=lat, longitude=lon,
            altitude_m=alt, speed_mps=speed, flight_mode=mode, battery_pct=battery,
        ))


def import_telemetry_csv(db: Database, source: IO[str] | str, video_id: str) -> tuple[int, int]:
    """Import timestamped drone telemetry for one video; malformed rows fail explicitly."""
    stream = io.StringIO(source) if isinstance(source, str) else source
    reader = csv.DictReader(stream)
    required = {
        "timestamp", "latitude", "longitude", "altitude_m", "speed_mps", "flight_mode", "battery_pct",
    }
    if not reader.fieldnames or not required.issubset(reader.fieldnames):
        raise ValueError(f"CSV must include these columns: {', '.join(sorted(required))}")

    added = skipped = 0
    for row_number, row in enumerate(reader, start=2):
        try:
            timestamp = datetime.fromisoformat(row["timestamp"].strip().replace("Z", "+00:00"))
            if timestamp.tzinfo is None:
                raise ValueError("timestamp must include a UTC offset such as Z or +00:00")
            item = TelemetryInput(
                video_id=video_id,
                source="drone_csv",
                timestamp=timestamp,
                latitude=float(row["latitude"]),
                longitude=float(row["longitude"]),
                altitude_m=float(row["altitude_m"]),
                speed_mps=float(row["speed_mps"]),
                flight_mode=row["flight_mode"],
                battery_pct=float(row["battery_pct"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid telemetry CSV row {row_number}: {exc}") from exc
        if db.telemetry_exists(video_id, "drone_csv", item.timestamp):
            skipped += 1
        else:
            db.add_telemetry(item)
            added += 1
    return added, skipped
