import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from core.database import Database, ROOT
from core.models import FrameInput

logger = logging.getLogger(__name__)
VIDEOS_DIR = ROOT / "data" / "videos"
FRAMES_DIR = ROOT / "data" / "frames"
MAX_UPLOAD_BYTES = 200 * 1024 * 1024


def save_video(
    upload: bytes | BinaryIO,
    filename: str,
    db: Database,
    capture_start_at: datetime | None = None,
) -> tuple[str, Path]:
    if not filename.lower().endswith(".mp4"):
        raise ValueError("Only MP4 files are supported.")
    video_id = uuid.uuid4().hex
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    path = VIDEOS_DIR / f"{video_id}.mp4"
    total = 0
    try:
        with path.open("wb") as target:
            if isinstance(upload, bytes):
                chunks = (upload[offset:offset + 1024 * 1024] for offset in range(0, len(upload), 1024 * 1024))
            else:
                chunks = iter(lambda: upload.read(1024 * 1024), b"")
            for chunk in chunks:
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise ValueError("Video exceeds the 200 MB per-upload limit.")
                target.write(chunk)
        if total == 0:
            raise ValueError("Uploaded video is empty.")
        db.add_video(
            video_id, Path(filename).name, str(path),
            capture_start_at=capture_start_at,
        )
    except Exception:
        path.unlink(missing_ok=True)
        raise
    logger.info("Saved uploaded video %s (%d bytes)", video_id, total)
    return video_id, path


def timestamp_for_offset(started_at: datetime, offset_seconds: float) -> datetime:
    """Convert video-relative seconds to the stored UTC analysis timestamp."""
    from datetime import timedelta

    start = started_at if started_at.tzinfo else started_at.replace(tzinfo=timezone.utc)
    return start.astimezone(timezone.utc) + timedelta(seconds=offset_seconds)


def extract_sample_frames(video_id: str, path: str | Path, db: Database, sample_seconds: int = 1) -> int:
    """Extract sampled frames without retaining a whole video in memory."""
    if sample_seconds < 1:
        raise ValueError("sample_seconds must be at least 1")
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required for MP4 frame extraction.") from exc

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError("OpenCV could not open this MP4 file.")
    output = FRAMES_DIR / video_id
    output.mkdir(parents=True, exist_ok=True)
    fps = capture.get(cv2.CAP_PROP_FPS) or 0
    if fps <= 0:
        capture.release()
        raise ValueError("Video reports an invalid frame rate.")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    interval = max(1, round(fps * sample_seconds))
    started_at = datetime.now(timezone.utc)
    stored = 0
    frame_index = 0
    try:
        while frame_count <= 0 or frame_index < frame_count:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, image = capture.read()
            if not ok:
                break
            height, width = image.shape[:2]
            image_path = output / f"frame_{stored:04d}.jpg"
            if not cv2.imwrite(str(image_path), image):
                raise OSError(f"Could not write extracted frame: {image_path}")
            offset = frame_index / fps
            db.add_frame(FrameInput(
                video_id=video_id, timestamp=timestamp_for_offset(started_at, offset),
                description=f"Sampled video frame at {offset:.3f}s; no object recognition performed.",
                image_path=str(image_path), simulated=False, video_offset_s=offset,
                width=width, height=height,
            ))
            stored += 1
            frame_index += interval
    finally:
        capture.release()
    logger.info("Extracted %d sample frames from %s", stored, path)
    return stored
