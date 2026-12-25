"""Request and response shapes shown in the API documentation."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints

Email = Annotated[str, StringConstraints(strip_whitespace=True, to_lower=True, max_length=254,
                                         pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")]
Username = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=40,
                                            pattern=r"^[A-Za-z0-9_.-]+$")]
# SQLite drops the time zone, so put UTC back.
Moment = Annotated[datetime, AfterValidator(lambda v: v if v.tzinfo else v.replace(tzinfo=timezone.utc))]


class RegisterRequest(BaseModel):
    username: Username
    email: Email
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    login: str = Field(max_length=254, description="Username or email")
    password: str = Field(max_length=128)


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    user_id: str
    username: str
    email: str
    created_at: Moment


class TokenOut(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int
    user: UserOut


class PredictionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    video_prediction: str | None
    audio_prediction: str | None
    multimodal_prediction: str | None
    final_prediction: str
    video_confidence: float | None
    audio_confidence: float | None
    final_confidence: float
    pipeline_version: str


class AnalysisOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    analysis_id: str
    filename: str
    audio_filename: str | None
    media_type: Literal["video", "audio", "combined"]
    size_bytes: int
    duration_seconds: float | None
    sha256: str
    status: Literal["queued", "running", "completed", "failed"]
    stage: str
    progress: int
    error: str | None
    created_at: Moment
    finished_at: Moment | None
    prediction: PredictionOut | None


class AnalysisDetail(AnalysisOut):
    result: dict[str, Any] | None = Field(None, description="Full evidence, once the analysis is completed")


class HistoryOut(BaseModel):
    total: int
    items: list[AnalysisOut]


class StatsOut(BaseModel):
    total: int
    completed: int
    failed: int
    fake: int
    real: int


class HealthOut(BaseModel):
    status: Literal["online", "degraded"]
    version: str
    database: dict[str, Any]
    models_ready: bool
    ffmpeg: bool
