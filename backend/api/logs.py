"""
backend/api/logs.py — FastAPI router for log-related endpoints.

Endpoints
---------
POST /logs/upload     — Upload a log file; returns parse/store summary
POST /logs/analyze    — Run detection on all stored events; returns incidents
GET  /logs            — Paginated, filtered list of stored log events
GET  /logs/stats      — Aggregate statistics over all stored events

All endpoints return clean JSON.  ORM objects are never exposed directly.
Validation errors return HTTP 422 (FastAPI default for Pydantic).
Business errors return HTTP 400.  Not-found returns HTTP 404.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy.orm import Session

from database.database import get_db
from database import crud
from backend.schemas.schemas import (
    LogEventPage,
    LogStatsResponse,
    UploadResponse,
    AnalysisResponse,
    LogEventFilter,
)
from backend.services.log_service import process_upload, LogServiceError
from backend.services.attack_service import run_analysis
from config import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/logs", tags=["Logs"])


# ===========================================================================
# POST /logs/upload
# ===========================================================================

@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a log file",
    description=(
        "Upload a security log file (SSH auth log, firewall log, or web server log). "
        "The file is parsed, normalized, and stored in the database. "
        "Specify `log_source` explicitly, or leave it blank for auto-detection."
    ),
)
async def upload_log_file(
    file: UploadFile = File(..., description="Log file (.log, .txt, or .csv)"),
    log_source: Optional[str] = Form(
        default=None,
        description="Log source type: SSH, FIREWALL, or WEBSERVER. "
                    "Omit for automatic detection.",
    ),
    db: Session = Depends(get_db),
) -> UploadResponse:
    """
    Upload and ingest a log file.

    The server:
    1. Validates file extension and size.
    2. Detects or accepts the log source type.
    3. Parses every line using the appropriate parser.
    4. Normalizes events into the common schema.
    5. Bulk-inserts them into the database.

    Returns a summary of the operation including parse and store counts.
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No filename provided.",
        )

    try:
        content = await file.read()
    except Exception as exc:
        logger.error("Failed to read uploaded file: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not read file: {exc}",
        ) from exc

    try:
        result = process_upload(
            db=db,
            file_bytes=content,
            filename=file.filename,
            log_source=log_source,
        )
    except LogServiceError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.error("Unexpected error during upload: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred during log processing.",
        ) from exc

    return result


# ===========================================================================
# POST /logs/analyze
# ===========================================================================

@router.post(
    "/analyze",
    response_model=AnalysisResponse,
    status_code=status.HTTP_200_OK,
    summary="Run attack detection on stored events",
    description=(
        "Run all registered rule-based detectors (SSH brute-force, port scan, "
        "suspicious web request) against all stored log events. "
        "Detected incidents are persisted and returned. "
        "This endpoint is idempotent in read — new incidents are added each call."
    ),
)
def analyze_logs(db: Session = Depends(get_db)) -> AnalysisResponse:
    """
    Run the detection engine on all stored log events.

    Returns the number of events analysed, attack types found,
    and the full list of newly created attack incidents.
    """
    try:
        result = run_analysis(db)
    except Exception as exc:
        logger.error("Analysis failed: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Attack analysis failed unexpectedly.",
        ) from exc
    return result


# ===========================================================================
# GET /logs
# ===========================================================================

@router.get(
    "",
    response_model=LogEventPage,
    status_code=status.HTTP_200_OK,
    summary="List stored log events",
    description=(
        "Retrieve a paginated, filtered list of stored log events. "
        "All filter parameters are optional. "
        "Results are ordered by timestamp descending (newest first)."
    ),
)
def list_log_events(
    source_ip: Optional[str]      = Query(None, description="Filter by source IP address"),
    destination_ip: Optional[str] = Query(None, description="Filter by destination IP address"),
    event_type: Optional[str]     = Query(None, description="Event type: LOGIN_FAILED, HTTP_REQUEST, etc."),
    severity: Optional[str]       = Query(None, description="Severity: INFO, LOW, MEDIUM, HIGH, CRITICAL"),
    log_source: Optional[str]     = Query(None, description="Log source: SSH, FIREWALL, WEBSERVER"),
    username: Optional[str]       = Query(None, description="Filter by username"),
    timestamp_from: Optional[datetime] = Query(None, description="Include events at or after this timestamp"),
    timestamp_to: Optional[datetime]   = Query(None, description="Include events at or before this timestamp"),
    skip: int  = Query(0,   ge=0,     description="Number of records to skip (pagination offset)"),
    limit: int = Query(100, ge=1, le=10_000, description="Maximum records to return"),
    db: Session = Depends(get_db),
) -> LogEventPage:
    """
    Retrieve log events with optional filtering and pagination.
    """
    filters = LogEventFilter(
        source_ip=source_ip,
        destination_ip=destination_ip,
        event_type=event_type,
        severity=severity,
        log_source=log_source,
        username=username,
        timestamp_from=timestamp_from,
        timestamp_to=timestamp_to,
        skip=skip,
        limit=limit,
    )
    return crud.get_log_events(db, filters)


# ===========================================================================
# GET /logs/stats
# ===========================================================================

@router.get(
    "/stats",
    response_model=LogStatsResponse,
    status_code=status.HTTP_200_OK,
    summary="Aggregate statistics over all stored log events",
    description=(
        "Returns total event count, breakdown by event type / severity / log source, "
        "top source IPs, top destination IPs, and the timestamp range of stored events."
    ),
)
def get_log_stats(db: Session = Depends(get_db)) -> LogStatsResponse:
    """Return aggregate statistics over all stored log events."""
    return crud.get_log_stats(db)
