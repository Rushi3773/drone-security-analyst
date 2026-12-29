from datetime import datetime, timedelta, timezone

from core.database import Database
from core.event_engine import EventEngine
from core.models import FrameInput, ObservationInput
from core.telemetry import seed_telemetry


def seed_demo(db: Database) -> None:
    if db.seed_exists():
        return
    base = datetime.now(timezone.utc).replace(hour=23, minute=58, second=0, microsecond=0)
    if base > datetime.now(timezone.utc):
        base -= timedelta(days=1)
    db.add_video("demo-patrol", "Simulated night patrol", "simulated://demo-patrol", "demo")

    observations: list[ObservationInput] = []
    entries = [
        (base, "Truck 01, a blue truck enters the property driveway. [simulated description]"),
        (base + timedelta(minutes=2), "The same blue truck is seen entering again. [simulated description]"),
    ]
    for at, description in entries:
        frame_id = db.add_frame(FrameInput(
            video_id="demo-patrol", timestamp=at, description=description, simulated=True,
        ))
        observations.append(ObservationInput(
            video_id="demo-patrol", frame_id=frame_id, timestamp=at, object_id="truck-01",
            object_type="truck", zone="property", activity="entering",
            description=description, simulated=True,
        ))

    for offset, activity, description in [
        (10, "standing", "Person 02 is standing near the main gate. [simulated description]"),
        (82, "remaining", "Person 02 remains near the main gate after 72 seconds. [simulated description]"),
    ]:
        at = base + timedelta(minutes=3, seconds=offset)
        frame_id = db.add_frame(FrameInput(
            video_id="demo-patrol", timestamp=at, description=description, simulated=True,
        ))
        observations.append(ObservationInput(
            video_id="demo-patrol", frame_id=frame_id, timestamp=at, object_id="person-02",
            object_type="person", zone="main gate", activity=activity,
            description=description, simulated=True,
        ))

    normal_at = base + timedelta(minutes=5)
    normal_desc = "Person 03 walks along public sidewalk, away from the property gate. [simulated description]"
    frame_id = db.add_frame(FrameInput(
        video_id="demo-patrol", timestamp=normal_at, description=normal_desc, simulated=True,
    ))
    observations.append(ObservationInput(
        video_id="demo-patrol", frame_id=frame_id, timestamp=normal_at, object_id="person-03",
        object_type="person", zone="public sidewalk", activity="walking",
        description=normal_desc, simulated=True,
    ))

    for observation in observations:
        db.add_observation(observation)
    EventEngine(db, loiter_seconds=60).process(observations)
    seed_telemetry(db, base)
