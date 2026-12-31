"""Pydantic request and response schemas for the API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    zones: list[str]
    visit_gap_seconds: int
    counts: dict[str, int]
    vision_enabled: bool = False
    gemini_configured: bool = False
    gemini_model_configured: bool = False


class PolicyRuleSchema(BaseModel):
    id: str
    name: str
    description: str = ""
    object_types: list[str] = Field(default_factory=list)
    zones: list[str] = Field(default_factory=list)
    time_window: dict[str, str] | None = None
    min_dwell_seconds: float = 0.0
    min_visits: int = 1
    severity: str = "medium"
    action: str


class PoliciesResponse(BaseModel):
    visit_gap_seconds: int
    zones: list[str]
    rules: list[PolicyRuleSchema]


class SampleClipResponse(BaseModel):
    id: str
    filename: str
    label: str
    zone: str
    start_time: str
    simulated_altitude_m: float | None = None
    simulated_lat: float | None = None
    simulated_lon: float | None = None
    video_available: bool
    cached: bool
    has_boxes: bool = False
    processed: bool
    frame_count: int
    summary: str


class JobCreatedResponse(BaseModel):
    job_id: str
    clip_id: str
    status: str


class JobStatusResponse(BaseModel):
    id: str
    kind: str
    clip_id: str
    status: str
    message: str
    error: str | None = None
    created_at: str
    updated_at: str
    result: dict[str, Any] | None = None


class FrameObjectSchema(BaseModel):
    entity_id: str | None = None
    type: str = Field(min_length=1)
    colour: str = "unknown"
    action: str = ""
    bbox: list[float] | None = None


class FrameResponse(BaseModel):
    id: int
    clip: str
    timestamp: str
    zone: str
    description: str
    image_path: str | None = None
    has_image: bool = False
    objects: list[FrameObjectSchema] = Field(default_factory=list)


class EventResponse(BaseModel):
    id: int
    frame_id: int
    entity_id: str
    type: str
    colour: str
    action: str
    bbox: list[float] | None = None
    clip: str
    timestamp: str
    zone: str
    description: str
    has_image: bool = False
    visits: int


class AlertResponse(BaseModel):
    id: int
    time: str
    rule: str
    severity: str
    entity_id: str
    visit: str
    frame_ids: list[int]
    action: str
    entity_type: str | None = None
    entity_colour: str | None = None
    entity_zone: str | None = None
    entity_visits: int | None = None


class TextFrameInput(BaseModel):
    timestamp: str | None = None
    description: str = Field(min_length=1)
    objects: list[FrameObjectSchema] | None = None


class TextFramesRequest(BaseModel):
    clip_id: str | None = None
    zone: str = Field(min_length=1)
    start_time: str = Field(min_length=1)
    frames: list[TextFrameInput] = Field(min_length=1)


class SummaryResponse(BaseModel):
    headline: str
    counts: dict[str, int]
    clips: list[dict[str, Any]]
    entities: list[dict[str, Any]]
    alerts: list[dict[str, Any]]


class AskRequest(BaseModel):
    question: str = Field(min_length=1)


class AskResponse(BaseModel):
    question: str
    answer: str
    frame_ids: list[int]
    grounded: bool
