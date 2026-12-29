"""Temporal event rules for simulated observations and real tracked detections."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any

from core.database import Database
from core.models import AlertInput, EventInput, ZoneInput


def _aware(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.astimezone()
    return value


def _parsed(value: str | datetime) -> datetime:
    return _aware(value if isinstance(value, datetime) else datetime.fromisoformat(value))


def _offset(row: dict[str, Any]) -> float | None:
    value = row.get("video_offset_s")
    return float(value) if value is not None else None


class EventEngine:
    def __init__(self, database: Database, loiter_seconds: int = 60) -> None:
        self.db = database
        self.loiter_seconds = loiter_seconds

    def process(self, observations: list[Any]) -> list[int]:
        """Process simulated observations, strictly isolated by video and source."""
        groups: dict[tuple[str, str], list[Any]] = defaultdict(list)
        for obs in observations:
            groups[(obs.video_id or "demo-patrol", obs.object_id)].append(obs)

        created: list[int] = []
        for (video_id, object_id), incoming in groups.items():
            timeline = [
                row for row in self.db.get_object_timeline(object_id)
                if row.get("video_id") == video_id
                and row.get("simulated", 0)
            ]
            for obs in incoming:
                row = obs.model_dump()
                row["timestamp"] = _aware(row["timestamp"]).isoformat()
                row["source"] = "simulated_demo" if video_id == "demo-patrol" else "simulated_observation"
                if not any(
                    existing.get("video_id") == video_id
                    and existing.get("timestamp") == row["timestamp"]
                    and existing.get("frame_id") == row.get("frame_id")
                    for existing in timeline
                ):
                    timeline.append(row)
            timeline.sort(key=lambda row: _parsed(row["timestamp"]))

            if not timeline:
                continue
            frames = list(dict.fromkeys(
                row["frame_id"] for row in timeline if row.get("frame_id") is not None
            ))
            source = "simulated_demo" if video_id == "demo-patrol" else "simulated_observation"
            vehicle_entries = 0
            for row in timeline:
                description = f"{row.get('description', '')} {row.get('activity', '')}".lower()
                object_class = row.get("object_type") or row.get("class_name", "object")
                event_type: str | None = None
                if any(term in description for term in ("entering", "entered", "enters", "crossed into")):
                    if object_class in {"car", "truck", "bus", "motorcycle", "bicycle"}:
                        event_type = "vehicle_entry"
                        vehicle_entries += 1
                    else:
                        event_type = f"{object_class}_entered_zone"
                elif any(term in description for term in ("exiting", "exited", "left the zone")):
                    event_type = f"{object_class}_exited_zone"
                if event_type:
                    self._add_event(
                        created, row, event_type, video_id, object_id, source,
                        "A simulated observation reported a zone crossing.",
                    )
                    if event_type == "vehicle_entry" and vehicle_entries > 1:
                        self._add_event(
                            created, row, "repeated_vehicle", video_id, object_id, source,
                            f"Simulated observations report this vehicle entering {vehicle_entries} times.",
                        )

            person_rows = [
                row for row in timeline
                if (row.get("object_type") or row.get("class_name")) == "person"
            ]
            if len(person_rows) >= 2:
                duration = (_parsed(person_rows[-1]["timestamp"]) -
                            _parsed(person_rows[0]["timestamp"])).total_seconds()
                near_gate = any("gate" in r.get("description", "").lower() for r in person_rows)
                if (
                    near_gate and duration >= self.loiter_seconds
                    and not self.db.event_exists(
                        "gate_loitering", object_id, _parsed(person_rows[-1]["timestamp"]), video_id
                    )
                ):
                    last_person = person_rows[-1]
                    item = EventInput(
                        timestamp=_parsed(last_person["timestamp"]),
                        event_type="gate_loitering",
                        object_id=object_id,
                        description=f"Simulated person remained near the gate for {duration:.0f} seconds.",
                        evidence=f"Simulated frames {frames}; observed from {person_rows[0]['timestamp']} "
                                 f"to {person_rows[-1]['timestamp']}; threshold {self.loiter_seconds}s.",
                        severity="high" if duration >= 2 * self.loiter_seconds else "medium",
                        video_id=video_id,
                        frame_id=last_person.get("frame_id"),
                        source=source,
                        first_observed_at=_parsed(person_rows[0]["timestamp"]),
                        last_observed_at=_parsed(last_person["timestamp"]),
                        duration_seconds=duration,
                        threshold_seconds=float(self.loiter_seconds),
                        evidence_frame_ids=frames,
                    )
                    event_id = self.db.add_event(item)
                    if event_id:
                        created.append(event_id)
                        self.db.add_alert(AlertInput(
                            timestamp=_parsed(last_person["timestamp"]),
                            title="Simulated person loitering near gate",
                            reason=item.description,
                            evidence=item.evidence,
                            severity=item.severity,
                            event_id=event_id,
                            frame_id=item.frame_id,
                        ))

            if any(_parsed(row["timestamp"]).hour < 5 or _parsed(row["timestamp"]).hour >= 22
                   for row in timeline):
                last_night = next(
                    row for row in reversed(timeline)
                    if _parsed(row["timestamp"]).hour < 5 or _parsed(row["timestamp"]).hour >= 22
                )
                if (last_night.get("object_type") or last_night.get("class_name")) == "person":
                    self._add_event(
                        created, last_night, "unusual_night_activity", video_id, object_id,
                        source, "Simulated person observation occurred during configured night hours.",
                    )
        return created

    def _add_event(
        self, created: list[int], row: dict[str, Any], event_type: str, video_id: str,
        object_id: str, source: str, evidence: str,
    ) -> None:
        timestamp = _parsed(row["timestamp"])
        if self.db.event_exists(event_type, object_id, timestamp, video_id):
            return
        frame_id = row.get("frame_id")
        event_id = self.db.add_event(EventInput(
            timestamp=timestamp,
            event_type=event_type,
            object_id=object_id,
            description=row.get("description", event_type.replace("_", " ")),
            evidence=evidence,
            severity="medium" if "night" in event_type else "low",
            video_id=video_id,
            frame_id=frame_id,
            source=source,
            first_observed_at=timestamp,
            last_observed_at=timestamp,
            evidence_frame_ids=[frame_id] if frame_id is not None else [],
        ))
        if event_id:
            created.append(event_id)
            if "night" in event_type:
                self.db.add_alert(AlertInput(
                    timestamp=timestamp,
                    title="Simulated unusual night activity",
                    reason=row.get("description", "Simulated person observation during night hours."),
                    evidence=evidence,
                    severity="medium",
                    event_id=event_id,
                    frame_id=frame_id,
                ))


def process_detection_events(
    database: Database,
    video_id: str,
    zone: dict[str, Any] | ZoneInput | None,
    loiter_seconds: int = 60,
) -> list[int]:
    """Derive crossings and loitering from video-relative tracked detections."""
    if zone is None:
        return []
    gate_zone = zone.model_dump() if isinstance(zone, ZoneInput) else zone

    detections = database.search_detections(video_id=video_id)
    detections.sort(key=lambda row: (
        float(row.get("video_offset_s") or 0.0), int(row.get("frame_id") or 0),
        int(row.get("id") or 0),
    ))
    tracks: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in detections:
        if row.get("tracking_id") is not None:
            tracks[int(row["tracking_id"])].append(row)

    x1, y1 = float(gate_zone["x1"]), float(gate_zone["y1"])
    x2, y2 = float(gate_zone["x2"]), float(gate_zone["y2"])
    threshold = max(0.0, float(
        gate_zone.get("loiter_threshold_s", loiter_seconds)
    ))
    created: list[int] = []

    for track_id, rows in tracks.items():
        state: dict[str, Any] = {
            "inside": None,
            "last_inside": None,
            "last_outside": None,
            "inside_start": None,
            "inside_frames": [],
            "visits": 0,
            "loitered": False,
        }
        for row in rows:
            width = float(row.get("frame_width") or 0)
            height = float(row.get("frame_height") or 0)
            if width <= 0 or height <= 0:
                continue
            cx = (float(row["x1"]) + float(row["x2"])) / (2 * width)
            cy = (float(row["y1"]) + float(row["y2"])) / (2 * height)
            inside = x1 <= cx <= x2 and y1 <= cy <= y2
            offset = _offset(row)
            if offset is None:
                continue
            class_name = row.get("smoothed_class_name") or row["class_name"]
            previous_inside = state["inside"]

            if previous_inside is None:
                if inside:
                    state["visits"] = 1
                    state["inside_start"] = row
                    state["inside_frames"] = [int(row["frame_id"])]
                    state["last_inside"] = row
                else:
                    state["last_outside"] = row
                state["inside"] = inside
                continue

            if inside:
                state["inside_frames"].append(int(row["frame_id"]))
                state["last_inside"] = row
                if not previous_inside:
                    outside = state["last_outside"]
                    if outside is not None:
                        state["visits"] += 1
                        event_frames = [int(outside["frame_id"]), int(row["frame_id"])]
                        _record_detection_event(
                            database, created, video_id, track_id, class_name, row,
                            "vehicle_entered_zone" if class_name in {"car", "truck", "bus", "motorcycle", "bicycle"}
                            else "person_entered_zone",
                            "medium" if state["visits"] > 1 and class_name != "person" else "low",
                            f"{class_name.title()} crossed from outside to inside the configured zone.",
                            outside, row, event_frames, None, None,
                        )
                        if state["visits"] > 1 and class_name in {"car", "truck", "bus", "motorcycle", "bicycle"}:
                            _record_detection_event(
                                database, created, video_id, track_id, class_name, row,
                                "repeated_vehicle_appearance", "medium",
                                f"Tracked {class_name} entered the zone for visit {state['visits']}.",
                                outside, row, event_frames, None, float(state["visits"]),
                            )
                    state["inside_start"] = row
                    state["inside_frames"] = [int(row["frame_id"])]
                    state["loitered"] = False

                start = state["inside_start"]
                if class_name == "person" and start is not None and not state["loitered"]:
                    duration = offset - float(start["video_offset_s"])
                    if duration >= threshold:
                        first = start
                        frames = list(dict.fromkeys(state["inside_frames"]))
                        severity = "high" if duration >= threshold * 2 else "medium"
                        _record_detection_event(
                            database, created, video_id, track_id, class_name, row,
                            "gate_loitering", severity,
                            f"Person remained inside the configured gate zone for {duration:.1f}s "
                            f"(threshold {threshold:.1f}s).",
                            first, row, frames, duration, threshold,
                        )
                        state["loitered"] = True
            else:
                if previous_inside:
                    inside_row = state["last_inside"]
                    inside_start = state["inside_start"]
                    if inside_row is not None and inside_start is not None:
                        dwell = offset - float(state["inside_start"]["video_offset_s"])
                        _record_detection_event(
                            database, created, video_id, track_id, class_name, row,
                            "vehicle_exited_zone" if class_name in {"car", "truck", "bus", "motorcycle", "bicycle"}
                            else "person_exited_zone",
                            "low",
                            f"{class_name.title()} crossed from inside to outside the configured zone.",
                            inside_start, row,
                            list(dict.fromkeys([
                                int(inside_start["frame_id"]), int(inside_row["frame_id"]),
                                int(row["frame_id"]),
                            ])),
                            dwell, threshold if class_name == "person" else None,
                        )
                    state["inside_start"] = None
                    state["inside_frames"] = []
                    state["loitered"] = False
                state["last_outside"] = row
            state["inside"] = inside
    return created


def _record_detection_event(
    database: Database,
    created: list[int],
    video_id: str,
    track_id: int,
    class_name: str,
    last_row: dict[str, Any],
    event_type: str,
    severity: str,
    description: str,
    first_row: dict[str, Any],
    evidence_row: dict[str, Any],
    frame_ids: list[int],
    duration: float | None,
    threshold: float | None,
) -> None:
    timestamp = _parsed(last_row["timestamp"])
    object_id = f"{video_id}:{track_id}"
    if database.event_exists(event_type, object_id, timestamp, video_id):
        return
    first_offset = _offset(first_row)
    last_offset = _offset(evidence_row)
    unique_frames = list(dict.fromkeys(frame_ids))
    raw_classes = sorted({
        row["class_name"] for row in database.search_detections(video_id=video_id)
        if row.get("tracking_id") == track_id
    })
    duration_text = f"{duration:.1f}s" if duration is not None else "n/a"
    threshold_text = f"{threshold:.1f}s" if threshold is not None else "n/a"
    evidence = (
        f"Source: real_yolo; video: {video_id}; track: {track_id}; "
        f"smoothed class: {class_name}; raw YOLO classes: {', '.join(raw_classes)}; "
        f"confidence: {float(last_row['confidence']):.3f}; "
        f"first observation: {first_row['timestamp']} at {first_offset:.3f}s; "
        f"last observation: {evidence_row['timestamp']} at {last_offset:.3f}s; "
        f"duration: {duration_text}; threshold: {threshold_text}; evidence frames: {unique_frames}."
    )
    item = EventInput(
        timestamp=timestamp,
        event_type=event_type,
        object_id=object_id,
        description=description,
        evidence=evidence,
        severity=severity,
        video_id=video_id,
        frame_id=evidence_row.get("frame_id"),
        source="real_yolo",
        first_observed_at=_parsed(first_row["timestamp"]),
        last_observed_at=_parsed(evidence_row["timestamp"]),
        first_video_offset_s=first_offset,
        last_video_offset_s=last_offset,
        duration_seconds=duration,
        threshold_seconds=threshold,
        evidence_frame_ids=unique_frames,
    )
    event_id = database.add_event(item)
    if event_id:
        created.append(event_id)
        if event_type == "gate_loitering":
            database.add_alert(AlertInput(
                timestamp=timestamp,
                title="Person loitering in configured gate zone",
                reason=description,
                evidence=evidence,
                severity=severity,
                event_id=event_id,
                frame_id=evidence_row.get("frame_id"),
            ))
