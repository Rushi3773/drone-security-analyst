from datetime import datetime, timedelta, timezone
import builtins
import csv
import io
import json
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from core.agent import SurveillanceAnalyst
from core.database import Database
from core.event_engine import EventEngine, process_detection_events
from core.exports import csv_bytes
from core.models import (
    AlertInput, DetectionInput, EventInput, FrameInput, ObservationInput,
    SceneAnalysisInput, TelemetryInput, ZoneInput,
)
from core.telemetry import import_telemetry_csv
from core.video_processor import timestamp_for_offset
from core.yolo_analyzer import analyze_video, load_yolo_model
from core.vlm import GeminiSceneAnalyzer, VLMFrame, resolve_gemini_settings


def test_frame_is_stored_correctly(tmp_path):
    db = Database(tmp_path / "test.db")
    db.add_video("v1", "test.mp4", "test.mp4")
    timestamp = datetime(2026, 12, 28, 12, tzinfo=timezone.utc)
    frame_id = db.add_frame(FrameInput(video_id="v1", timestamp=timestamp, description="gate frame"))
    frame = db.get_frame_history()[0]
    assert frame["id"] == frame_id
    assert frame["description"] == "gate frame"
    assert frame["timestamp"] == timestamp.isoformat(timespec="seconds")


def test_database_connection_waits_for_concurrent_cloud_writes(tmp_path):
    db = Database(tmp_path / "test.db")
    with db.connect() as connection:
        assert connection.execute("PRAGMA busy_timeout").fetchone()[0] == 30_000


def test_video_capture_start_is_persisted_for_telemetry_alignment(tmp_path):
    db = Database(tmp_path / "test.db")
    capture_start = datetime(2026, 12, 28, 12, tzinfo=timezone.utc)
    db.add_video("v1", "test.mp4", "test.mp4", capture_start_at=capture_start)
    assert db.get_video("v1")["capture_start_at"] == capture_start.isoformat(timespec="seconds")


def test_truck_detection_and_repeated_events(tmp_path):
    db = Database(tmp_path / "test.db")
    db.add_video("v1", "test.mp4", "test.mp4")
    start = datetime(2026, 12, 28, 18, tzinfo=timezone.utc)
    observations = [
        ObservationInput(video_id="v1", timestamp=start, object_id="truck-1", object_type="truck",
                         zone="property", activity="entering", description="Blue truck enters."),
        ObservationInput(video_id="v1", timestamp=start + timedelta(minutes=2), object_id="truck-1", object_type="truck",
                         zone="property", activity="entering", description="Same blue truck enters again."),
    ]
    for observation in observations:
        db.add_observation(observation)
    EventEngine(db).process(observations)
    events = db.search_events("truck")
    assert sum(event["event_type"] == "vehicle_entry" for event in events) == 2
    assert sum(event["event_type"] == "repeated_vehicle" for event in events) == 1


def test_midnight_loitering_alert_generated(tmp_path):
    db = Database(tmp_path / "test.db")
    db.add_video("v1", "test.mp4", "test.mp4")
    start = datetime(2026, 12, 28, 23, 59, tzinfo=timezone.utc)
    observations = [
        ObservationInput(video_id="v1", timestamp=start, object_id="person-1", object_type="person",
                         zone="main gate", activity="standing", description="Person at the main gate."),
        ObservationInput(video_id="v1", timestamp=start + timedelta(seconds=75), object_id="person-1",
                         object_type="person", zone="main gate", activity="remaining",
                         description="Same person remains near the gate."),
    ]
    EventEngine(db, loiter_seconds=60).process(observations)
    assert any("loitering" in alert["title"].lower() for alert in db.list_rows("alerts"))
    assert any(event["event_type"] == "gate_loitering" for event in db.search_events("gate"))


def test_normal_activity_does_not_alert(tmp_path):
    db = Database(tmp_path / "test.db")
    db.add_video("v1", "test.mp4", "test.mp4")
    observation = ObservationInput(
        video_id="v1", timestamp=datetime(2026, 12, 28, 12, tzinfo=timezone.utc),
        object_id="person-2", object_type="person", zone="public sidewalk",
        activity="walking", description="Person walks along public sidewalk, away from gate.",
    )
    EventEngine(db).process([observation])
    assert db.list_rows("alerts") == []


def test_agent_answers_from_stored_evidence(tmp_path):
    db = Database(tmp_path / "test.db")
    db.add_video("v1", "test.mp4", "test.mp4")
    start = datetime(2026, 12, 28, 17, tzinfo=timezone.utc)
    observation = ObservationInput(
        video_id="v1", timestamp=start, object_id="truck-1", object_type="truck",
        zone="property", activity="entering", description="Blue truck enters through north drive.",
    )
    db.add_observation(observation)
    EventEngine(db).process([observation])
    answer = SurveillanceAnalyst(db).answer("How many times did the truck enter?")
    assert "1 vehicle entry" in answer
    assert "north drive" in answer


class FakeCapture:
    def __init__(self, path):
        assert path == "mock.mp4"
        self.index = 0

    def isOpened(self):
        return True

    def get(self, prop):
        return {
            cv2.CAP_PROP_FPS: 1.0,
            cv2.CAP_PROP_FRAME_COUNT: 5,
            cv2.CAP_PROP_FRAME_WIDTH: 100,
            cv2.CAP_PROP_FRAME_HEIGHT: 80,
        }.get(prop, 0)

    def set(self, _prop, value):
        assert _prop == cv2.CAP_PROP_POS_FRAMES
        self.index = int(value)
        return True

    def read(self):
        if self.index >= 5:
            return False, None
        image = np.zeros((80, 100, 3), dtype=np.uint8)
        self.index += 1
        return True, image

    def release(self):
        pass


class FakeBoxes:
    def __init__(self, detection):
        if detection is None:
            self.xyxy = np.empty((0, 4))
            self.cls = np.array([])
            self.conf = np.array([])
            self.id = None
        else:
            self.xyxy = np.array([detection["box"]], dtype=float)
            self.cls = np.array([detection["class_id"]], dtype=float)
            self.conf = np.array([detection.get("confidence", 0.9)], dtype=float)
            self.id = (
                np.array([detection["tracking_id"]], dtype=float)
                if detection.get("tracking_id") is not None else None
            )


class FakeResult:
    names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

    def __init__(self, detection):
        self.boxes = FakeBoxes(detection)


class FakeModel:
    def __init__(self, detections):
        self.detections = detections
        self.calls = []

    def track(self, frame, **kwargs):
        self.calls.append(kwargs)
        assert frame.shape[1] <= 960
        assert kwargs["device"] == "cpu"
        assert kwargs["tracker"] == "bytetrack.yaml"
        return [FakeResult(self.detections[len(self.calls) - 1])]


def run_fake_analysis(
    tmp_path, monkeypatch, detections, zone=None, loiter_seconds=60, scene_analyzer=None
):
    import core.yolo_analyzer as analyzer

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    def save_mock_frame(path, image):
        assert image.ndim == 3
        with open(path, "wb") as target:
            target.write(b"mock frame")
        return True

    monkeypatch.setattr(cv2, "imwrite", save_mock_frame)
    monkeypatch.setattr(analyzer, "FRAMES_DIR", tmp_path / "frames")
    db = Database(tmp_path / "analysis.db")
    db.add_video("video-real", "mock.mp4", "mock.mp4")
    model = FakeModel(detections)
    started_at = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
    summary = analyze_video(
        "video-real", "mock.mp4", db, model, zone=zone, loiter_seconds=loiter_seconds,
        started_at=started_at,
        scene_analyzer=scene_analyzer,
    )
    return db, model, summary, started_at


def detection(class_id, box, tracking_id=7, confidence=0.93):
    return {
        "class_id": class_id, "box": box, "tracking_id": tracking_id,
        "confidence": confidence,
    }


def test_yolo_detection_record_creation_and_cpu_tracking(tmp_path, monkeypatch):
    db, model, summary, _ = run_fake_analysis(
        tmp_path, monkeypatch,
        [detection(7, [10, 10, 40, 40], 42), None, None, None, None],
    )
    records = db.search_detections("truck", "video-real")
    assert summary.detections == 1
    assert records[0]["class_id"] == 7
    assert records[0]["class_name"] == "truck"
    assert records[0]["confidence"] == pytest.approx(0.93)
    assert records[0]["tracking_id"] == 42
    assert model.calls[0]["persist"] is True


def test_yolo_import_error_names_the_missing_dependency(monkeypatch):
    original_import = builtins.__import__

    def fail_yolo_import(name, *args, **kwargs):
        if name == "ultralytics":
            raise ImportError("No module named 'torch'", name="torch")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_yolo_import)
    with pytest.raises(RuntimeError, match="dependency 'torch'"):
        load_yolo_model()


def test_opencv_and_ultralytics_import_in_clean_process():
    script = (
        "from importlib.metadata import distributions; "
        "import cv2; import numpy; from ultralytics import YOLO; "
        "opencv = {d.metadata['Name'].lower() for d in distributions() "
        "if d.metadata.get('Name', '').lower() in "
        "{'opencv-python', 'opencv-python-headless'}}; "
        "assert opencv == {'opencv-python'}, opencv; "
        "assert int(numpy.__version__.split('.')[0]) == 2; "
        "assert callable(YOLO) and hasattr(cv2, 'VideoCapture')"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_sampled_frame_timestamp_matches_video_offset(tmp_path, monkeypatch):
    db, _, _, started_at = run_fake_analysis(
        tmp_path, monkeypatch,
        [None, None, detection(2, [10, 10, 40, 40]), None, None],
    )
    frames = sorted(db.list_rows("frames", 10), key=lambda row: row["video_offset_s"])
    assert frames[2]["video_offset_s"] == 2.0
    assert frames[2]["timestamp"] == timestamp_for_offset(started_at, 2).isoformat()
    detection_row = db.search_detections("car", "video-real")[0]
    assert detection_row["timestamp"] == frames[2]["timestamp"]


def test_tracking_id_is_kept_across_sampled_frames(tmp_path, monkeypatch):
    db, _, _, _ = run_fake_analysis(
        tmp_path, monkeypatch,
        [detection(2, [10, 10, 30, 30], 17) for _ in range(5)],
    )
    timeline = db.get_object_timeline("video-real:17")
    assert len(timeline) == 5
    assert {row["tracking_id"] for row in timeline} == {17}
    assert len(db.get_frame_history("video-real:17")) == 5


def test_person_loiter_duration_and_linked_alert(tmp_path, monkeypatch):
    # Track enters the normalized zone at t=1, remains through t=3 (two seconds), then exits.
    person = detection(0, [45, 45, 55, 55], 9)
    outside = detection(0, [0, 45, 10, 55], 9)
    zone = ZoneInput(video_id="video-real", x1=0.4, y1=0.4, x2=0.7, y2=0.8)
    db, _, _, _ = run_fake_analysis(
        tmp_path, monkeypatch, [outside, person, person, person, outside],
        zone=zone, loiter_seconds=2,
    )
    loiter = [event for event in db.list_rows("events", 20) if event["event_type"] == "gate_loitering"]
    assert len(loiter) == 1
    assert "2.0s" in loiter[0]["description"]
    assert loiter[0]["duration_seconds"] == pytest.approx(2.0)
    assert loiter[0]["first_video_offset_s"] == pytest.approx(1.0)
    assert loiter[0]["last_video_offset_s"] == pytest.approx(3.0)
    assert loiter[0]["threshold_seconds"] == pytest.approx(2.0)
    assert len(loiter[0]["evidence_frame_ids"].strip("[]").split(",")) == 3
    alert = next(item for item in db.list_rows("alerts", 20) if item["title"].startswith("Person loitering"))
    evidence = db.get_alert_evidence(alert["id"])
    assert evidence["frame_id"] == loiter[0]["frame_id"]
    assert evidence["image_path"].endswith(".jpg")


def test_vehicle_entry_and_repeated_zone_appearance(tmp_path, monkeypatch):
    truck_in = detection(7, [45, 45, 55, 55], 31)
    truck_out = detection(7, [0, 45, 10, 55], 31)
    zone = ZoneInput(video_id="video-real", x1=0.4, y1=0.4, x2=0.7, y2=0.8)
    db, _, _, _ = run_fake_analysis(
        tmp_path, monkeypatch, [truck_out, truck_in, truck_out, truck_in, truck_out], zone=zone,
    )
    events = db.list_rows("events", 20)
    entries = [item for item in events if item["event_type"] == "vehicle_entered_zone"]
    assert len(entries) == 2
    assert all(item["duration_seconds"] is None for item in entries)
    assert all("threshold: n/a" in item["evidence"] for item in entries)
    assert sum(item["event_type"] == "vehicle_exited_zone" for item in events) == 2
    assert sum(item["event_type"] == "repeated_vehicle_appearance" for item in events) == 1


def test_normal_activity_does_not_create_loiter_alert(tmp_path, monkeypatch):
    outside = detection(0, [0, 45, 10, 55], 23)
    zone = ZoneInput(video_id="video-real", x1=0.4, y1=0.4, x2=0.7, y2=0.8)
    db, _, _, _ = run_fake_analysis(
        tmp_path, monkeypatch, [outside for _ in range(5)], zone=zone, loiter_seconds=2,
    )
    assert not any(item["event_type"] == "gate_loitering" for item in db.list_rows("events"))
    assert db.list_rows("alerts") == []


def test_loiter_requires_both_zone_and_tracking_id(tmp_path, monkeypatch):
    inside_without_id = detection(0, [45, 45, 55, 55], None)
    zone = ZoneInput(video_id="video-real", x1=0.4, y1=0.4, x2=0.7, y2=0.8)
    db_without_id, _, _, _ = run_fake_analysis(
        tmp_path / "no-track-id", monkeypatch, [inside_without_id for _ in range(5)],
        zone=zone, loiter_seconds=2,
    )
    assert db_without_id.list_rows("alerts") == []

    db_without_zone, _, _, _ = run_fake_analysis(
        tmp_path / "no-zone", monkeypatch,
        [detection(0, [45, 45, 55, 55], 88) for _ in range(5)],
        zone=None, loiter_seconds=2,
    )
    assert db_without_zone.list_rows("alerts") == []
    assert not any(
        event["event_type"] == "gate_loitering"
        for event in db_without_zone.list_rows("events")
    )


def test_sqlite_persistence_and_agent_use_real_detection_evidence(tmp_path, monkeypatch):
    _, _, _, _ = run_fake_analysis(
        tmp_path, monkeypatch,
        [detection(7, [10, 10, 30, 30], 52), None, None, None, None],
    )
    reopened = Database(tmp_path / "analysis.db")
    answer = SurveillanceAnalyst(reopened).answer("Show all truck detections", "video-real")
    assert "truck (raw YOLO: truck) confidence 0.930" in answer
    assert "track 52" in answer
    assert len(reopened.search_detections("truck", "video-real")) == 1
    reopened.path.unlink()


def test_single_inside_track_observation_does_not_create_entry(tmp_path, monkeypatch):
    inside = detection(7, [45, 45, 55, 55], 78)
    zone = ZoneInput(video_id="video-real", x1=0.4, y1=0.4, x2=0.7, y2=0.8)
    db, _, _, _ = run_fake_analysis(
        tmp_path, monkeypatch, [inside, inside, inside, inside, inside], zone=zone,
    )
    assert not any("entered_zone" in row["event_type"] for row in db.list_rows("events"))


def test_class_smoothing_preserves_raw_predictions(tmp_path, monkeypatch):
    db, _, _, _ = run_fake_analysis(
        tmp_path, monkeypatch,
        [detection(2, [10, 10, 30, 30], 17), detection(7, [10, 10, 30, 30], 17),
         detection(2, [10, 10, 30, 30], 17), detection(2, [10, 10, 30, 30], 17),
         None],
    )
    rows = db.search_detections(video_id="video-real")
    assert [row["class_name"] for row in rows] == ["car", "truck", "car", "car"]
    assert {row["smoothed_class_name"] for row in rows} == {"car"}
    assert all(row["confidence"] == pytest.approx(0.93) for row in rows)
    assert len(db.search_detections("truck", "video-real", raw_class=True)) == 1


def test_all_sampled_frames_are_indexed_including_empty_frames(tmp_path, monkeypatch):
    db, _, _, _ = run_fake_analysis(
        tmp_path, monkeypatch,
        [detection(2, [10, 10, 30, 30]), None, None, None, None],
    )
    frames = db.search_frames("video-real")
    assert len(frames) == 5
    assert frames[0]["detection_count"] == 1
    assert sum(frame["detection_count"] == 0 for frame in frames) == 4
    assert len(db.search_frames(
        "video-real", start_time=frames[2]["timestamp"], end_time=frames[2]["timestamp"]
    )) == 1
    assert db.search_frames("video-real", object_class="truck") == []


def test_timestamp_matched_telemetry_is_video_scoped(tmp_path, monkeypatch):
    db, _, _, start = run_fake_analysis(tmp_path, monkeypatch, [None] * 5)
    matched_time = timestamp_for_offset(start, 2)
    db.add_telemetry(TelemetryInput(
        video_id="video-real", source="drone_csv", timestamp=matched_time,
        latitude=37.42, longitude=-122.08, altitude_m=30, speed_mps=2,
        flight_mode="PATROL", battery_pct=80,
    ))
    frames = db.search_frames("video-real")
    assert frames[2]["telemetry_source"] == "drone_csv"
    assert frames[2]["telemetry_timestamp"] == matched_time.isoformat()
    assert frames[2]["telemetry_delta_s"] == pytest.approx(0.0, abs=0.01)


def test_actual_telemetry_csv_import_is_session_scoped_and_idempotent(tmp_path):
    db = Database(tmp_path / "test.db")
    db.add_video("video-real", "clip.mp4", "clip.mp4")
    content = (
        "timestamp,latitude,longitude,altitude_m,speed_mps,flight_mode,battery_pct\n"
        "2026-12-28T12:00:00+00:00,37.42,-122.08,30,2,PATROL,80\n"
    )
    assert import_telemetry_csv(db, content, "video-real") == (1, 0)
    assert import_telemetry_csv(db, content, "video-real") == (0, 1)
    rows = db.search_telemetry("video-real")
    assert len(rows) == 1
    assert rows[0]["source"] == "drone_csv"
    assert rows[0]["video_id"] == "video-real"
    with pytest.raises(ValueError, match="UTC offset"):
        import_telemetry_csv(db, content.replace("+00:00", ""), "video-real")


def test_event_csv_matches_video_scoped_dashboard_rows(tmp_path):
    db = Database(tmp_path / "test.db")
    db.add_video("video-a", "a.mp4", "a.mp4")
    db.add_video("video-b", "b.mp4", "b.mp4")
    for video_id in ("video-a", "video-b"):
        db.add_event(EventInput(
            timestamp=datetime(2026, 12, 28, 12, tzinfo=timezone.utc),
            video_id=video_id, source="simulated_observation", event_type="vehicle_entry",
            object_id=f"{video_id}:track", description="Truck entered.",
            evidence="Stored test evidence.",
        ))
    dashboard_rows = db.get_video_events("video-a")
    exported_rows = list(csv.DictReader(io.StringIO(csv_bytes(dashboard_rows).decode("utf-8"))))
    assert len(dashboard_rows) == len(exported_rows) == 1
    assert int(exported_rows[0]["id"]) == dashboard_rows[0]["id"]
    assert exported_rows[0]["video_id"] == "video-a"
    assert exported_rows[0]["source"] == "simulated_observation"


def test_simulated_event_does_not_cross_video_sessions(tmp_path):
    db = Database(tmp_path / "test.db")
    db.add_video("video-a", "a.mp4", "a.mp4")
    db.add_video("video-b", "b.mp4", "b.mp4")
    first = datetime(2026, 12, 28, 18, tzinfo=timezone.utc)
    observations = []
    for video_id in ("video-a", "video-b"):
        for offset in (0, 75):
            observation = ObservationInput(
                video_id=video_id, timestamp=first + timedelta(seconds=offset),
                object_id="shared-person", object_type="person", zone="main gate",
                activity="remaining", description="Person remains near the main gate.",
            )
            db.add_observation(observation)
            observations.append(observation)
    EventEngine(db, loiter_seconds=60).process(observations)
    assert len(db.get_video_events("video-a")) == 1
    assert len(db.get_video_events("video-b")) == 1
    assert len(db.search_events(video_id="video-a")) == 1


def test_legacy_repair_removes_stale_loiter_and_preserves_valid_demo(tmp_path):
    db = Database(tmp_path / "test.db")
    db.add_video("demo-patrol", "demo", "simulated://demo", source="demo")
    db.add_video("uploaded-video", "clip.mp4", "clip.mp4")
    db.update_video("uploaded-video", analysis_mode="real_yolo", analysis_status="complete")
    start = datetime(2026, 12, 28, 23, 58, tzinfo=timezone.utc)
    for offset in (0, 72):
        frame_id = db.add_frame(FrameInput(
            video_id="demo-patrol", timestamp=start + timedelta(seconds=offset),
            description="Person near main gate.",
        ))
        db.add_observation(ObservationInput(
            video_id="demo-patrol", frame_id=frame_id, timestamp=start + timedelta(seconds=offset),
            object_id="demo-person", object_type="person", zone="main gate", activity="remaining",
            description="Person remains near main gate.",
        ))
    stale = db.add_event(EventInput(
        timestamp=start + timedelta(seconds=70_260), event_type="gate_loitering",
        object_id="person-new", description="Person loitering for 70,260 seconds.",
        evidence="Old cross-video duration.", severity="high", source="legacy",
        video_id="uploaded-video",
    ))
    alert_id = db.add_alert(AlertInput(
        timestamp=start + timedelta(seconds=70_260), title="Stale loiter",
        reason="Invalid duration.", evidence="Old cross-video duration.",
        severity="high", event_id=stale,
    ))
    demo_event = db.add_event(EventInput(
        timestamp=start + timedelta(seconds=72), event_type="gate_loitering",
        object_id="demo-person", description="Person remained near gate.",
        evidence="Simulated evidence.", severity="high", source="legacy", video_id="demo-patrol",
    ))
    assert db.repair_legacy_events() == ["uploaded-video"]
    assert db.prepare_real_event_rebuild() == ["uploaded-video"]
    assert db.get_video_events("uploaded-video") == []
    assert not any(row["id"] == alert_id for row in db.list_rows("alerts"))
    valid = next(row for row in db.get_video_events("demo-patrol") if row["id"] == demo_event)
    assert valid["source"] == "simulated_demo"
    assert valid["duration_seconds"] == pytest.approx(72)
    assert valid["threshold_seconds"] == pytest.approx(60)
    assert valid["severity"] == "medium"


def test_real_event_rebuild_uses_stable_track_class(tmp_path, monkeypatch):
    outside = detection(2, [0, 45, 10, 55], 7)
    inside = detection(7, [45, 45, 55, 55], 7)
    zone = ZoneInput(video_id="video-real", x1=0.4, y1=0.4, x2=0.7, y2=0.8)
    db, _, _, start = run_fake_analysis(
        tmp_path, monkeypatch, [outside, inside, outside, outside, None], zone=zone,
    )
    db.add_event(EventInput(
        timestamp=timestamp_for_offset(start, 1),
        event_type="vehicle_entered_zone", video_id="video-real",
        source="real_yolo", object_id="video-real:7",
        description="Truck entered based on the raw class prediction.",
        evidence="Legacy unstable track class.", severity="low",
    ))
    assert db.prepare_smoothed_event_rebuild() == ["video-real"]
    db.smooth_track_classes("video-real")
    process_detection_events(db, "video-real", zone=zone, loiter_seconds=60)
    events = db.get_video_events("video-real", source="real_yolo")
    entry = next(row for row in events if row["event_type"] == "vehicle_entered_zone")
    assert "Car crossed" in entry["description"]
    assert "raw YOLO classes: car, truck" in entry["evidence"]
    assert all(row["source"] == "real_yolo" and row["video_id"] == "video-real" for row in events)


def test_agent_answer_is_scoped_to_selected_video(tmp_path):
    db = Database(tmp_path / "test.db")
    db.add_video("video-a", "a.mp4", "a.mp4")
    db.add_video("video-b", "b.mp4", "b.mp4")
    for video_id, name in (("video-a", "Truck"), ("video-b", "Car")):
        db.add_event(EventInput(
            timestamp=datetime(2026, 12, 28, 12, tzinfo=timezone.utc),
            video_id=video_id, source="real_yolo", event_type="vehicle_entered_zone",
            object_id=f"{video_id}:1", description=f"{name} entered configured zone.",
            evidence=f"Video {video_id}; frame evidence.",
        ))
    answer = SurveillanceAnalyst(db).answer("Show truck events", "video-a")
    assert "Truck entered" in answer
    assert "Car entered" not in answer


class FakeGeminiModels:
    def __init__(self, response_text):
        self.response_text = response_text
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(text=self.response_text)


def test_gemini_settings_prefer_environment_and_support_streamlit_secrets(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    assert resolve_gemini_settings({
        "GEMINI_API_KEY": "secret-key", "GEMINI_MODEL": "gemini-test",
    }) == ("secret-key", "gemini-test")
    monkeypatch.setenv("GEMINI_API_KEY", "environment-key")
    monkeypatch.setenv("GEMINI_MODEL", "environment-model")
    assert resolve_gemini_settings({"GEMINI_API_KEY": "secret-key"}) == (
        "environment-key", "environment-model",
    )


def test_gemini_vlm_uses_mocked_structured_response_and_caches_success():
    response = {
        "scene_description": "A vehicle is visible near a storage building.",
        "observed_objects": ["truck"],
        "activities": ["vehicle moves past the building"],
        "potential_hazards": [],
        "scene_changes": ["00:02s, frame 11: vehicle enters view"],
        "evidence_frame_ids": [11, 999],
        "uncertainties": ["Vehicle purpose is unclear."],
    }
    client = SimpleNamespace(models=FakeGeminiModels(json.dumps(response)))
    analyzer = GeminiSceneAnalyzer("not-a-real-key", "gemini-test", client=client, max_frames=2)
    frames = [
        VLMFrame(12, "2026-12-29T12:00:02+00:00", 2, b"frame-2"),
        VLMFrame(11, "2026-12-29T12:00:01+00:00", 1, b"frame-1"),
        VLMFrame(13, "2026-12-29T12:00:03+00:00", 3, b"frame-3"),
    ]

    result = analyzer.analyze("video-a", frames)
    repeated = analyzer.analyze("video-a", frames)

    assert result.status == "complete"
    assert result.evidence_frame_ids == [11]
    assert any("not submitted" in item for item in result.uncertainties)
    assert result.sampled_frame_ids == [11, 12]
    assert repeated.model_dump() == result.model_dump()
    assert len(client.models.calls) == 1
    assert client.models.calls[0]["model"] == "gemini-test"
    assert client.models.calls[0]["config"].response_mime_type == "application/json"


def test_gemini_missing_key_disables_vlm_without_api_call():
    result = GeminiSceneAnalyzer(None, "gemini-test").analyze(
        "video-a", [VLMFrame(1, "2026-12-29T12:00:00+00:00", 0, b"frame")]
    )
    assert result.status == "disabled"
    assert "GEMINI_API_KEY" in result.error_message


def test_gemini_api_error_is_reported_without_exposing_exception_text():
    class FailedModels:
        def generate_content(self, **kwargs):
            if kwargs.get("model") != "gemini-test":
                raise AssertionError("Unexpected Gemini model.")
            raise RuntimeError("sensitive request detail")

    analyzer = GeminiSceneAnalyzer(
        "fake-key", "gemini-test", client=SimpleNamespace(models=FailedModels())
    )
    result = analyzer.analyze(
        "video-a", [VLMFrame(1, "2026-12-29T12:00:00+00:00", 0, b"frame")]
    )
    assert result.status == "error"
    assert "sensitive request detail" not in result.error_message


def test_pipeline_persists_disabled_vlm_status_without_key(tmp_path, monkeypatch):
    db, _, _, _ = run_fake_analysis(
        tmp_path, monkeypatch, [None] * 5,
        scene_analyzer=GeminiSceneAnalyzer(None, "gemini-test"),
    )
    stored = db.get_scene_analysis("video-real")
    assert stored["status"] == "disabled"
    assert len(stored["sampled_frame_ids"]) == 5


def test_yolo_pipeline_persists_bounded_gemini_frame_context(tmp_path, monkeypatch):
    class FakeSceneAnalyzer:
        max_frames = 2
        model_name = "gemini-test"

        def __init__(self):
            self.received = []

        def analyze(self, video_id, frames):
            self.received = frames
            return SceneAnalysisInput(
                video_id=video_id, model_name=self.model_name, status="complete",
                scene_description="Vehicle observed near the gate.",
                activities=["vehicle passes the gate"],
                sampled_frame_ids=[frame.frame_id for frame in frames],
                evidence_frame_ids=[frames[0].frame_id],
            )

    scene_analyzer = FakeSceneAnalyzer()
    db, _, _, _ = run_fake_analysis(
        tmp_path, monkeypatch,
        [
            detection(2, [10, 10, 30, 30], 7),
            None,
            detection(2, [10, 10, 30, 30], 7),
            None,
            detection(7, [10, 10, 30, 30], 7),
        ],
        scene_analyzer=scene_analyzer,
    )

    stored = db.get_scene_analysis("video-real")
    assert len(scene_analyzer.received) <= 2
    assert [frame.video_offset_s for frame in scene_analyzer.received] == sorted(
        frame.video_offset_s for frame in scene_analyzer.received
    )
    assert all(frame.image_bytes for frame in scene_analyzer.received)
    assert any("track 7" in detection_text for frame in scene_analyzer.received
               for detection_text in frame.detections)
    assert stored["status"] == "complete"
    assert stored["evidence_frame_ids"] == [scene_analyzer.received[0].frame_id]


def test_agent_investigation_combines_vlm_yolo_telemetry_and_events(tmp_path):
    db = Database(tmp_path / "investigation.db")
    db.add_video("video-a", "storage.mp4", "storage.mp4")
    timestamp = datetime(2026, 12, 29, 0, 0, tzinfo=timezone.utc)
    frame_id = db.add_frame(FrameInput(
        video_id="video-a", timestamp=timestamp, video_offset_s=4,
        description="Annotated storage-area frame", image_path="storage.jpg",
        simulated=False, width=100, height=80,
    ))
    db.add_detection(DetectionInput(
        video_id="video-a", frame_id=frame_id, timestamp=timestamp,
        class_id=7, class_name="truck", smoothed_class_name="truck", confidence=0.91,
        x1=10, y1=10, x2=30, y2=30, frame_width=100, frame_height=80, tracking_id=42,
    ))
    db.add_telemetry(TelemetryInput(
        video_id="video-a", source="drone_csv", timestamp=timestamp,
        latitude=37.42, longitude=-122.08, altitude_m=31, speed_mps=2.2,
        flight_mode="PATROL", battery_pct=82,
    ))
    db.save_scene_analysis(SceneAnalysisInput(
        video_id="video-a", model_name="gemini-test", status="complete",
        scene_description="A vehicle moved through the storage area.",
        observed_objects=["truck"],
        activities=["Truck drove past the storage area."],
        potential_hazards=["Possible obstruction; visibility is limited."],
        scene_changes=["00:04s, frame 1: truck enters the scene."],
        evidence_frame_ids=[frame_id], sampled_frame_ids=[frame_id],
        uncertainties=["Intent cannot be determined from the video."],
    ))
    db.add_event(EventInput(
        timestamp=timestamp, video_id="video-a", source="real_yolo",
        event_type="vehicle_entered_zone", object_id="video-a:42",
        description="Truck crossed into the configured zone.",
        evidence="Video video-a; frame evidence.", severity="low",
        evidence_frame_ids=[frame_id],
    ))

    answer = SurveillanceAnalyst(db).answer(
        "What unusual activity happened in the storage area?", "video-a"
    )

    assert "model observations" in answer.lower()
    assert "unverified" in answer.lower()
    assert "storage area" in answer.lower()
    assert "track 42" in answer.lower()
    assert "drone_csv" in answer
    assert "rule-derived sqlite events" in answer.lower()
    assert db.list_rows("alerts") == []
