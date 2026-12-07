"""
backend/services/attack_service.py — Orchestrates the detection + incident storage pipeline.

Responsibilities:
    run_analysis(db) → AnalysisResponse
        1. Fetch all log events from the database
        2. Run the detection engine against them
        3. Store newly detected incidents
        4. Return a structured summary

This service is intentionally separate from the log upload service so that:
    - Detection can be re-run after more logs are uploaded
    - The detection engine is decoupled from file I/O
    - Tests can call analyze independently from upload

Dependencies: database/crud.py, detection/engine.py
No dependency on: API layer, dashboard, parsers.

Part 2 extension point:
    Replace `engine.run(events)` with a pipeline that also runs ML relevance
    scoring before rule evaluation, then adds SHAP explanations afterwards.
"""

from __future__ import annotations

import logging

from sqlalchemy.orm import Session

from database import crud
from backend.schemas.schemas import (
    LogEventFilter,
    AnalysisResponse,
    AttackIncidentRead,
)
from detection.engine import DetectionEngine

logger = logging.getLogger(__name__)

# Module-level singleton engine — instantiated once, reused for all requests.
# To swap detectors at runtime, replace this via dependency injection.
_engine = DetectionEngine()


def run_analysis(db: Session) -> AnalysisResponse:
    """
    Fetch all stored log events, run every registered detector, persist new
    incidents, and return a summary.

    Parameters
    ----------
    db : Session
        Active SQLAlchemy session.

    Returns
    -------
    AnalysisResponse
        Number of events analysed, incidents detected, types found, and
        the full list of new AttackIncidentRead objects.
    """
    # ------------------------------------------------------------------ #
    # 1. Fetch all events (no pagination limit for detection)
    # ------------------------------------------------------------------ #
    page = crud.get_log_events(db, LogEventFilter(skip=0, limit=10_000))
    events = page.items

    # If there are more than 10,000 events, keep fetching
    if page.total > 10_000:
        remaining = crud.get_log_events(
            db, LogEventFilter(skip=10_000, limit=page.total)
        )
        events = events + remaining.items

    logger.info("[AttackService] Loaded %d events for analysis", len(events))

    if not events:
        return AnalysisResponse(
            events_analyzed=0,
            attacks_detected=0,
            attack_types=[],
            new_incidents=[],
        )

    # ------------------------------------------------------------------ #
    # 2. Run detection engine
    # TODO [Part 2]: Apply ML relevance pre-filter before engine.run()
    # ------------------------------------------------------------------ #
    incident_creates = _engine.run(events)

    # ------------------------------------------------------------------ #
    # 3. Store detected incidents
    # ------------------------------------------------------------------ #
    stored_reads: list[AttackIncidentRead] = []
    for inc in incident_creates:
        try:
            stored = crud.create_attack_incident(db, inc)
            stored_reads.append(stored)
        except Exception as exc:   # noqa: BLE001
            logger.error(
                "[AttackService] Failed to store incident %s: %s",
                inc.attack_id, exc,
            )

    attack_types = sorted({r.attack_type for r in stored_reads})
    logger.info(
        "[AttackService] Detected %d incident(s): %s",
        len(stored_reads), attack_types,
    )

    return AnalysisResponse(
        events_analyzed=len(events),
        attacks_detected=len(stored_reads),
        attack_types=attack_types,
        new_incidents=stored_reads,
    )
