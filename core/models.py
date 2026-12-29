from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class InputModel(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)


class FrameInput(InputModel):
    video_id: str
    timestamp: datetime
    description: str = "Extracted video frame"
    image_path: str | None = None
    simulated: bool = True
    video_offset_s: float = Field(default=0, ge=0)
    width: int | None = Field(default=None, gt=0)
    height: int | None = Field(default=None, gt=0)


class DetectionInput(InputModel):
    video_id: str
    frame_id: int
    timestamp: datetime
    class_id: int = Field(ge=0)
    class_name: str
    smoothed_class_name: str | None = None
    confidence: float = Field(ge=0, le=1)
    x1: float = Field(ge=0)
    y1: float = Field(ge=0)
    x2: float = Field(ge=0)
    y2: float = Field(ge=0)
    frame_width: int = Field(gt=0)
    frame_height: int = Field(gt=0)
    tracking_id: int | None = None

    @model_validator(mode="after")
    def validate_box(self) -> "DetectionInput":
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError("Bounding box coordinates must be ordered x1,y1,x2,y2.")
        if self.x2 > self.frame_width or self.y2 > self.frame_height:
            raise ValueError("Bounding box coordinates cannot exceed the frame dimensions.")
        return self


class ZoneInput(InputModel):
    video_id: str
    name: str = "gate/perimeter"
    x1: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)
    x2: float = Field(ge=0, le=1)
    y2: float = Field(ge=0, le=1)
    loiter_threshold_s: int = Field(default=60, ge=1)

    @model_validator(mode="after")
    def validate_bounds(self) -> "ZoneInput":
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("Zone coordinates must define a non-empty rectangle.")
        return self


class TelemetryInput(InputModel):
    video_id: str
    source: Literal["simulated", "drone_csv"] = "simulated"
    timestamp: datetime
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    altitude_m: float = Field(ge=0)
    speed_mps: float = Field(ge=0)
    flight_mode: str
    battery_pct: float = Field(ge=0, le=100)


class ObservationInput(InputModel):
    video_id: str
    frame_id: int | None = None
    timestamp: datetime
    object_id: str
    object_type: Literal["person", "car", "truck", "unknown"]
    zone: str
    activity: str
    description: str
    simulated: bool = True


class EventInput(InputModel):
    timestamp: datetime
    event_type: str
    object_id: str | None = None
    description: str
    evidence: str
    severity: Literal["low", "medium", "high"] = "low"
    source: Literal["simulated_demo", "simulated_observation", "real_yolo", "legacy"] = "simulated_demo"
    video_id: str
    frame_id: int | None = None
    first_observed_at: datetime | None = None
    last_observed_at: datetime | None = None
    first_video_offset_s: float | None = Field(default=None, ge=0)
    last_video_offset_s: float | None = Field(default=None, ge=0)
    duration_seconds: float | None = Field(default=None, ge=0)
    threshold_seconds: float | None = Field(default=None, ge=0)
    evidence_frame_ids: list[int] = Field(default_factory=list)


class AlertInput(InputModel):
    timestamp: datetime
    title: str
    severity: Literal["low", "medium", "high"]
    reason: str
    evidence: str
    event_id: int | None = None
    frame_id: int | None = None


class SceneAnalysisInput(InputModel):
    video_id: str
    model_name: str
    status: Literal["complete", "disabled", "error"]
    scene_description: str = ""
    observed_objects: list[str] = Field(default_factory=list)
    activities: list[str] = Field(default_factory=list)
    potential_hazards: list[str] = Field(default_factory=list)
    scene_changes: list[str] = Field(default_factory=list)
    evidence_frame_ids: list[int] = Field(default_factory=list)
    sampled_frame_ids: list[int] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    error_message: str | None = None
