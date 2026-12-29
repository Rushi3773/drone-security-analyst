"""Optional, bounded Gemini visual analysis for sampled video frames."""

from __future__ import annotations

import hashlib
import logging
import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Mapping

from pydantic import BaseModel, Field

from core.models import SceneAnalysisInput

logger = logging.getLogger(__name__)
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
MAX_VLM_FRAMES = 8
DEFAULT_VLM_FRAMES = 6
_CACHE_SIZE = 24


class SceneDescription(BaseModel):
    scene_description: str = ""
    observed_objects: list[str] = Field(default_factory=list)
    activities: list[str] = Field(default_factory=list)
    potential_hazards: list[str] = Field(default_factory=list)
    scene_changes: list[str] = Field(default_factory=list)
    evidence_frame_ids: list[int] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class VLMFrame:
    frame_id: int
    timestamp: str
    video_offset_s: float
    image_bytes: bytes
    detections: tuple[str, ...] = ()
    telemetry_context: str = ""


def resolve_gemini_settings(
    secrets: Mapping[str, Any] | None = None,
) -> tuple[str | None, str]:
    """Resolve environment settings first, then Streamlit secrets."""
    secrets = secrets or {}
    api_key = os.getenv("GEMINI_API_KEY") or secrets.get("GEMINI_API_KEY")
    model = (
        os.getenv("GEMINI_MODEL") or secrets.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
    )
    return (str(api_key).strip() or None if api_key else None), str(model).strip() or DEFAULT_GEMINI_MODEL


class GeminiSceneAnalyzer:
    """Run at most one multimodal request per video analysis and cache successes."""

    def __init__(
        self,
        api_key: str | None,
        model_name: str = DEFAULT_GEMINI_MODEL,
        *,
        client: Any | None = None,
        max_frames: int = DEFAULT_VLM_FRAMES,
    ) -> None:
        if not 1 <= max_frames <= MAX_VLM_FRAMES:
            raise ValueError(f"max_frames must be between 1 and {MAX_VLM_FRAMES}.")
        self.api_key = api_key.strip() if api_key else None
        self.model_name = model_name.strip() or DEFAULT_GEMINI_MODEL
        self.max_frames = max_frames
        self.client = client
        self._cache: OrderedDict[str, SceneDescription] = OrderedDict()

    def _get_client(self) -> Any:
        if self.client is None:
            if not self.api_key:
                raise RuntimeError("Gemini API key is not configured.")
            try:
                from google import genai
            except ImportError as exc:
                raise RuntimeError("google-genai is not installed.") from exc
            self.client = genai.Client(api_key=self.api_key)
        return self.client

    def analyze(self, video_id: str, frames: list[VLMFrame]) -> SceneAnalysisInput:
        selected = sorted(frames, key=lambda frame: frame.video_offset_s)[: self.max_frames]
        sampled_ids = [frame.frame_id for frame in selected]
        if not self.api_key:
            return SceneAnalysisInput(
                video_id=video_id, model_name=self.model_name, status="disabled",
                sampled_frame_ids=sampled_ids,
                error_message="Gemini is disabled because GEMINI_API_KEY is not configured.",
            )
        if not selected:
            return SceneAnalysisInput(
                video_id=video_id, model_name=self.model_name, status="disabled",
                error_message="No sampled frames were available for Gemini analysis.",
            )

        digest = hashlib.sha256()
        digest.update(self.model_name.encode("utf-8"))
        for frame in selected:
            digest.update(str(frame.frame_id).encode("ascii"))
            digest.update(frame.timestamp.encode("utf-8"))
            digest.update(frame.image_bytes)
            digest.update("\0".join(frame.detections).encode("utf-8"))
            digest.update(frame.telemetry_context.encode("utf-8"))
        cache_key = digest.hexdigest()
        cached = self._cache.get(cache_key)
        if cached is not None:
            self._cache.move_to_end(cache_key)
            return self._to_record(video_id, cached, sampled_ids)

        try:
            from google.genai import types

            contents: list[Any] = [
                "Analyze these chronologically ordered sampled frames from one surveillance video. "
                "Describe only visible evidence. Do not infer identity, intent, real-world location, "
                "or an incident that is not visually supported. Distinguish uncertainty explicitly. "
                "YOLO and telemetry notes below are supporting context, not ground truth. "
                "Return JSON with exactly these fields: scene_description (string), "
                "observed_objects (array of concise strings), activities (array of concise strings), "
                "potential_hazards (array of concise strings), scene_changes (array of concise strings), "
                "evidence_frame_ids (array of submitted integer frame IDs), uncertainties (array of strings). "
                "Put relevant video offsets/timestamps and frame IDs in each scene_changes entry. "
                "Do not classify a person as an intruder. The VLM output is an unverified model observation."
            ]
            for frame in selected:
                context = (
                    f"Frame ID {frame.frame_id}; video offset {frame.video_offset_s:.3f}s; "
                    f"timestamp {frame.timestamp}. "
                    f"YOLO detections: {', '.join(frame.detections) if frame.detections else 'none recorded'}. "
                    f"Telemetry: {frame.telemetry_context or 'no matching telemetry'}."
                )
                contents.append(context)
                contents.append(types.Part.from_bytes(data=frame.image_bytes, mime_type="image/jpeg"))
            response = self._get_client().models.generate_content(
                model=self.model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                    max_output_tokens=2048,
                ),
            )
            text = getattr(response, "text", None)
            if not text:
                raise ValueError("Gemini returned an empty response.")
            parsed = SceneDescription.model_validate_json(text)
            valid_ids = set(sampled_ids)
            invalid_ids = set(parsed.evidence_frame_ids) - valid_ids
            parsed.evidence_frame_ids = [
                frame_id for frame_id in parsed.evidence_frame_ids if frame_id in valid_ids
            ]
            if invalid_ids:
                parsed.uncertainties.append(
                    "Gemini returned evidence frame IDs that were not submitted; those IDs were omitted."
                )
            self._cache[cache_key] = parsed
            self._cache.move_to_end(cache_key)
            while len(self._cache) > _CACHE_SIZE:
                self._cache.popitem(last=False)
            return self._to_record(video_id, parsed, sampled_ids)
        except Exception as exc:
            # Do not log SDK exception text, which could contain request details.
            logger.warning("Gemini scene analysis failed (%s).", type(exc).__name__)
            return SceneAnalysisInput(
                video_id=video_id, model_name=self.model_name, status="error",
                sampled_frame_ids=sampled_ids,
                error_message="Gemini analysis failed. Check connectivity, model configuration, and API quota.",
            )

    def _to_record(
        self, video_id: str, response: SceneDescription, sampled_ids: list[int]
    ) -> SceneAnalysisInput:
        return SceneAnalysisInput(
            video_id=video_id, model_name=self.model_name, status="complete",
            **response.model_dump(), sampled_frame_ids=sampled_ids,
        )
