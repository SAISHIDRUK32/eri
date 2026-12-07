"""
backend/schemas/schemas.py — Pydantic v2 request/response schemas.

These schemas form the validation boundary between:
  - External input (API requests, file uploads)   → validated IN
  - Internal data (DB rows, detection results)    → serialized OUT

Design rules:
  - Never expose ORM internals or SQLAlchemy objects directly.
  - All schemas use Pydantic v2 syntax (model_config, not class Config).
  - Optional fields default to None; required fields have no default.
  - from_attributes=True on Read schemas enables .model_validate(orm_obj).
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


# ===========================================================================
# Shared helpers
# ===========================================================================

def _new_id() -> str:
    return str(uuid.uuid4())


# ===========================================================================
# LogEvent schemas
# ===========================================================================

class LogEventCreate(BaseModel):
    """
    Schema for inserting a new log event.

    Used by the log service to pass a normalized event into the CRUD layer.
    All fields match the LogEvent ORM model columns.
    """

    id: str = Field(default_factory=_new_id)
    timestamp: Optional[datetime] = None
    source_ip: Optional[str] = Field(None, max_length=45)
    destination_ip: Optional[str] = Field(None, max_length=45)
    source_port: Optional[int] = Field(None, ge=0, le=65535)
    destination_port: Optional[int] = Field(None, ge=0, le=65535)
    username: Optional[str] = Field(None, max_length=256)
    event_type: str = Field(default="UNKNOWN", max_length=64)
    protocol: Optional[str] = Field(None, max_length=32)
    severity: str = Field(default="INFO", max_length=16)
    message: Optional[str] = None
    log_source: str = Field(default="UNKNOWN", max_length=64)

    @field_validator("event_type", mode="before")
    @classmethod
    def validate_event_type(cls, v: Any) -> str:
        allowed = {
            "LOGIN_FAILED", "LOGIN_SUCCESS", "CONNECTION",
            "PORT_ACCESS", "HTTP_REQUEST", "HTTP_ERROR",
            "FILE_ACCESS", "UNKNOWN",
        }
        val = str(v).upper() if v else "UNKNOWN"
        return val if val in allowed else "UNKNOWN"

    @field_validator("severity", mode="before")
    @classmethod
    def validate_severity(cls, v: Any) -> str:
        allowed = {"INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"}
        val = str(v).upper() if v else "INFO"
        return val if val in allowed else "INFO"


class LogEventRead(BaseModel):
    """
    Schema returned when reading a log event from the database.
    Mirrors LogEvent ORM columns; Part 2 fields are included but will be None.
    """

    model_config = ConfigDict(from_attributes=True)

    id: str
    timestamp: Optional[datetime] = None
    source_ip: Optional[str] = None
    destination_ip: Optional[str] = None
    source_port: Optional[int] = None
    destination_port: Optional[int] = None
    username: Optional[str] = None
    event_type: str
    protocol: Optional[str] = None
    severity: str
    message: Optional[str] = None
    log_source: str
    ingested_at: Optional[datetime] = None

    # Part 2 fields — always None in Part 1
    relevance_score: Optional[float] = None
    mitre_technique: Optional[str] = None


class LogEventFilter(BaseModel):
    """
    Filter parameters for querying log events.
    All fields are optional — omitting a field means no filter on that column.
    """

    source_ip: Optional[str] = None
    destination_ip: Optional[str] = None
    event_type: Optional[str] = None
    severity: Optional[str] = None
    log_source: Optional[str] = None
    timestamp_from: Optional[datetime] = None
    timestamp_to: Optional[datetime] = None
    username: Optional[str] = None

    # Pagination
    skip: int = Field(default=0, ge=0)
    limit: int = Field(default=100, ge=1, le=10_000)


class LogEventPage(BaseModel):
    """Paginated list of log events with total count."""

    total: int
    skip: int
    limit: int
    items: list[LogEventRead]


# ===========================================================================
# Log statistics schema
# ===========================================================================

class EventTypeStat(BaseModel):
    event_type: str
    count: int


class SeverityStat(BaseModel):
    severity: str
    count: int


class LogSourceStat(BaseModel):
    log_source: str
    count: int


class TopIpStat(BaseModel):
    ip: str
    count: int


class LogStatsResponse(BaseModel):
    """Aggregate statistics returned by GET /logs/stats."""

    total_events: int
    by_event_type: list[EventTypeStat]
    by_severity: list[SeverityStat]
    by_log_source: list[LogSourceStat]
    top_source_ips: list[TopIpStat]
    top_destination_ips: list[TopIpStat]
    earliest_event: Optional[datetime] = None
    latest_event: Optional[datetime] = None


# ===========================================================================
# AttackIncident schemas
# ===========================================================================

class AttackIncidentCreate(BaseModel):
    """
    Schema for inserting a detected attack incident.

    Used by the detection engine to persist results through the CRUD layer.
    """

    attack_id: str = Field(default_factory=_new_id)
    attack_type: str = Field(..., max_length=64)
    source_ip: Optional[str] = Field(None, max_length=45)
    target_ip: Optional[str] = Field(None, max_length=45)
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    event_count: int = Field(default=0, ge=0)
    severity: str = Field(default="HIGH", max_length=16)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    explanation: Optional[str] = None

    @field_validator("severity", mode="before")
    @classmethod
    def validate_severity(cls, v: Any) -> str:
        allowed = {"INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"}
        val = str(v).upper() if v else "HIGH"
        return val if val in allowed else "HIGH"


class AttackIncidentRead(BaseModel):
    """Schema returned when reading an attack incident from the database."""

    model_config = ConfigDict(from_attributes=True)

    attack_id: str
    attack_type: str
    source_ip: Optional[str] = None
    target_ip: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    event_count: int
    severity: str
    confidence: float
    explanation: Optional[str] = None
    created_at: Optional[datetime] = None

    # Part 2 fields — always None in Part 1
    attack_chain_id: Optional[str] = None
    mitre_technique: Optional[str] = None
    ai_summary: Optional[str] = None


class AttackIncidentPage(BaseModel):
    """Paginated list of attack incidents."""

    total: int
    skip: int
    limit: int
    items: list[AttackIncidentRead]


# ===========================================================================
# Upload / analysis response schemas
# ===========================================================================

class UploadResponse(BaseModel):
    """Response returned after a log file upload + parse + store operation."""

    filename: str
    log_source: str
    total_lines: int
    parsed_events: int
    stored_events: int
    skipped_lines: int
    errors: list[str] = Field(default_factory=list)


class AnalysisResponse(BaseModel):
    """Response returned after running the detection engine."""

    events_analyzed: int
    attacks_detected: int
    attack_types: list[str]
    new_incidents: list[AttackIncidentRead]


# ===========================================================================
# Generic API response wrapper
# ===========================================================================

class APIResponse(BaseModel):
    """Standard envelope for API responses."""

    success: bool = True
    message: str = "OK"
    data: Optional[Any] = None
