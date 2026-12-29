import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from core.database import Database
from core.event_engine import process_detection_events
from core.models import DetectionInput, FrameInput, SceneAnalysisInput, ZoneInput
from core.video_processor import FRAMES_DIR, timestamp_for_offset
from core.vlm import DEFAULT_VLM_FRAMES, MAX_VLM_FRAMES, GeminiSceneAnalyzer, VLMFrame

logger = logging.getLogger(__name__)
COCO_CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
MAX_ANALYSIS_FRAMES = 60
MAX_FRAME_DIMENSION = 960
MODEL_IMAGE_SIZE = 640


@dataclass(frozen=True)
class AnalysisSummary:
    video_id: str
    sampled_frames: int
    detections: int
    tracked_objects: int
    duration_seconds: float
    fps: float


def load_yolo_model() -> Any:
    """Load one lightweight YOLO11 model for CPU inference."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        dependency = exc.name or "ultralytics or one of its dependencies"
        raise RuntimeError(
            f"Could not import YOLO dependency '{dependency}'. "
            "Install the project requirements and restart the app."
        ) from exc
    return YOLO("yolo11n.pt")


def _array(value: Any) -> list:
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "tolist"):
        value = value.tolist()
    return value


def _reset_tracker(model: Any) -> None:
    predictor = getattr(model, "predictor", None)
    for tracker in getattr(predictor, "trackers", []) or []:
        reset = getattr(tracker, "reset", None)
        if callable(reset):
            reset()


def _annotations(image: Any, result: Any) -> list[dict[str, Any]]:
    import cv2

    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    coordinates = _array(getattr(boxes, "xyxy", None))
    class_ids = _array(getattr(boxes, "cls", None))
    confidences = _array(getattr(boxes, "conf", None))
    track_ids = _array(getattr(boxes, "id", None))
    if track_ids and isinstance(track_ids[0], list):
        track_ids = track_ids[0]
    detections: list[dict[str, Any]] = []
    for index, box in enumerate(coordinates):
        class_id = int(class_ids[index])
        class_name = COCO_CLASSES.get(class_id)
        if class_name is None:
            continue
        x1, y1, x2, y2 = (float(value) for value in box[:4])
        confidence = float(confidences[index])
        tracking_id = int(track_ids[index]) if index < len(track_ids) else None
        cv2.rectangle(image, (round(x1), round(y1)), (round(x2), round(y2)), (40, 220, 130), 2)
        label = f"{class_name} {confidence:.2f}"
        if tracking_id is not None:
            label += f" | ID {tracking_id}"
        cv2.putText(image, label, (round(x1), max(18, round(y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 220, 130), 2, cv2.LINE_AA)
        detections.append({
            "class_id": class_id, "class_name": class_name, "confidence": confidence,
            "x1": x1, "y1": y1, "x2": x2, "y2": y2, "tracking_id": tracking_id,
        })
    return detections


def analyze_video(
    video_id: str,
    path: str | Path,
    db: Database,
    model: Any,
    *,
    sample_seconds: int = 1,
    max_frames: int = MAX_ANALYSIS_FRAMES,
    zone: ZoneInput | None = None,
    loiter_seconds: int = 60,
    started_at: datetime | None = None,
    scene_analyzer: GeminiSceneAnalyzer | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> AnalysisSummary:
    """Run ByteTrack on sampled frames and persist detections incrementally."""
    if sample_seconds < 1:
        raise ValueError("sample_seconds must be at least 1.")
    if max_frames < 1 or max_frames > MAX_ANALYSIS_FRAMES:
        raise ValueError(f"max_frames must be between 1 and {MAX_ANALYSIS_FRAMES}.")
    if loiter_seconds < 1:
        raise ValueError("loiter_seconds must be at least 1.")
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for MP4 analysis.") from exc

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError("OpenCV could not open this MP4 file.")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or frame_count <= 0:
        capture.release()
        raise ValueError("Video metadata is missing a valid frame rate or frame count.")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration = frame_count / fps
    if started_at is None:
        video = db.get_video(video_id)
        stored_capture_start = video.get("capture_start_at") if video else None
        started_at = (
            datetime.fromisoformat(stored_capture_start)
            if stored_capture_start else datetime.now(timezone.utc)
        )
    start = (
        started_at.replace(tzinfo=timezone.utc)
        if started_at.tzinfo is None else started_at.astimezone(timezone.utc)
    )
    interval = max(1, round(fps * sample_seconds))
    samples_total = min(max_frames, (frame_count + interval - 1) // interval)
    output = FRAMES_DIR / video_id
    output.mkdir(parents=True, exist_ok=True)
    vlm_limit = min(
        MAX_VLM_FRAMES,
        max(1, int(getattr(scene_analyzer, "max_frames", DEFAULT_VLM_FRAMES))),
    ) if scene_analyzer else 0
    bucket_count = min(vlm_limit, samples_total)
    scene_candidates: dict[int, tuple[int, VLMFrame]] = {}

    db.update_video(video_id, analysis_status="processing", analysis_mode="real_yolo",
                    fps=fps, duration_s=duration, width=width, height=height,
                    capture_start_at=start.isoformat())
    if zone:
        zone = zone.model_copy(update={"loiter_threshold_s": loiter_seconds})
        db.save_zone(zone)
    db.clear_video_analysis(video_id)
    _reset_tracker(model)
    stored_frames = 0
    detection_count = 0
    unique_tracks: set[int] = set()
    try:
        for sample_index in range(samples_total):
            source_index = sample_index * interval
            capture.set(cv2.CAP_PROP_POS_FRAMES, source_index)
            ok, frame = capture.read()
            if not ok:
                logger.warning("Stopped early while reading frame %d of %s", source_index, video_id)
                break
            original_height, original_width = frame.shape[:2]
            scale = min(1.0, MAX_FRAME_DIMENSION / max(original_width, original_height))
            if scale < 1:
                resized = cv2.resize(frame, (round(original_width * scale), round(original_height * scale)))
            else:
                resized = frame.copy()
            vlm_image = resized.copy() if scene_analyzer else None

            try:
                results = model.track(
                    resized, persist=True, tracker="bytetrack.yaml", device="cpu",
                    imgsz=MODEL_IMAGE_SIZE, classes=list(COCO_CLASSES), verbose=False,
                )
            except Exception as exc:
                raise RuntimeError(f"YOLO inference failed at video offset {source_index / fps:.3f}s: {exc}") from exc
            result = results[0] if results else None
            if result is None:
                detections: list[dict[str, Any]] = []
            else:
                detections = _annotations(resized, result)
            if scale < 1:
                for detection in detections:
                    detection["x1"] = max(0.0, min(original_width, detection["x1"] / scale))
                    detection["x2"] = max(0.0, min(original_width, detection["x2"] / scale))
                    detection["y1"] = max(0.0, min(original_height, detection["y1"] / scale))
                    detection["y2"] = max(0.0, min(original_height, detection["y2"] / scale))

            offset_seconds = source_index / fps
            timestamp = timestamp_for_offset(start, offset_seconds)
            frame_path = output / f"yolo_{sample_index:04d}.jpg"
            if not cv2.imwrite(str(frame_path), resized):
                raise OSError(f"Could not write annotated frame: {frame_path}")
            frame_id = db.add_frame(FrameInput(
                video_id=video_id, timestamp=timestamp,
                description=f"YOLO11n + ByteTrack analysis at video offset {offset_seconds:.3f}s.",
                image_path=str(frame_path), simulated=False, video_offset_s=offset_seconds,
                width=original_width, height=original_height,
            ))
            if scene_analyzer and vlm_image is not None and bucket_count:
                bucket = min(sample_index * bucket_count // samples_total, bucket_count - 1)
                previous = scene_candidates.get(bucket)
                score = len(detections)
                if previous is None or score > previous[0]:
                    encoded_ok, encoded = cv2.imencode(
                        ".jpg", vlm_image, [cv2.IMWRITE_JPEG_QUALITY, 78]
                    )
                    if encoded_ok:
                        scene_candidates[bucket] = (
                            score,
                            VLMFrame(
                                frame_id=frame_id,
                                timestamp=timestamp.isoformat(),
                                video_offset_s=offset_seconds,
                                image_bytes=encoded.tobytes(),
                            ),
                        )
                    else:
                        logger.warning("Could not encode a sampled frame for Gemini analysis.")
            for detection in detections:
                item = DetectionInput(
                    video_id=video_id, frame_id=frame_id, timestamp=timestamp,
                    class_id=detection["class_id"], class_name=detection["class_name"],
                    confidence=detection["confidence"], x1=detection["x1"], y1=detection["y1"],
                    x2=detection["x2"], y2=detection["y2"],
                    frame_width=original_width, frame_height=original_height,
                    tracking_id=detection["tracking_id"],
                )
                db.add_detection(item)
                detection_count += 1
                if item.tracking_id is not None:
                    unique_tracks.add(item.tracking_id)
            stored_frames += 1
            if progress:
                progress(stored_frames, samples_total)
        db.smooth_track_classes(video_id)
        process_detection_events(db, video_id, zone=zone, loiter_seconds=loiter_seconds)
        if scene_analyzer:
            try:
                stored_frames = {
                    row["id"]: row for row in db.search_frames(video_id)
                }
                stored_detections = db.search_detections(video_id=video_id, limit=5000)
                frames_for_vlm: list[VLMFrame] = []
                for _, candidate in sorted(
                    scene_candidates.values(),
                    key=lambda pair: pair[1].video_offset_s,
                ):
                    matched = stored_frames.get(candidate.frame_id, {})
                    frame_detections = tuple(
                        f"{row.get('smoothed_class_name') or row['class_name']}"
                        f" (raw YOLO: {row['class_name']}, confidence {row['confidence']:.2f}"
                        f"{', track ' + str(row['tracking_id']) if row['tracking_id'] is not None else ''})"
                        for row in stored_detections if row["frame_id"] == candidate.frame_id
                    )
                    telemetry_context = "no matching telemetry"
                    if matched.get("telemetry_source"):
                        telemetry_context = (
                            f"{matched['telemetry_source']} telemetry, "
                            f"altitude {matched['telemetry_altitude_m']}m, "
                            f"speed {matched['telemetry_speed_mps']}m/s, "
                            f"flight mode {matched.get('telemetry_flight_mode', 'unknown')}, "
                            f"battery {matched['telemetry_battery_pct']}%"
                        )
                    frames_for_vlm.append(VLMFrame(
                        frame_id=candidate.frame_id,
                        timestamp=candidate.timestamp,
                        video_offset_s=candidate.video_offset_s,
                        image_bytes=candidate.image_bytes,
                        detections=frame_detections,
                        telemetry_context=telemetry_context,
                    ))
                scene_result = scene_analyzer.analyze(video_id, frames_for_vlm)
                db.save_scene_analysis(scene_result)
            except Exception as exc:
                logger.warning("Gemini scene analysis failed (%s).", type(exc).__name__)
                db.save_scene_analysis(SceneAnalysisInput(
                    video_id=video_id,
                    model_name=str(getattr(scene_analyzer, "model_name", "unknown")),
                    status="error",
                    sampled_frame_ids=[
                        frame.frame_id for _, frame in sorted(
                            scene_candidates.values(), key=lambda pair: pair[1].video_offset_s
                        )
                    ],
                    error_message="Gemini analysis failed. The YOLO analysis completed independently.",
                ))
        db.update_video(video_id, analysis_status="complete", analysis_mode="real_yolo")
    except Exception:
        db.update_video(video_id, analysis_status="failed", analysis_mode="real_yolo")
        raise
    finally:
        capture.release()

    return AnalysisSummary(
        video_id=video_id, sampled_frames=stored_frames, detections=detection_count,
        tracked_objects=len(unique_tracks), duration_seconds=duration, fps=fps,
    )
