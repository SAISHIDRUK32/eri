"""
database/crud.py — CRUD and service functions for the ERI database layer.

Architecture contract:
  - This module is the ONLY way other modules talk to the database.
  - It receives Pydantic schemas or plain dicts as input.
  - It returns Pydantic Read schemas or plain Python objects as output.
  - It NEVER imports from backend/api, dashboard, or detection modules.
  - Detection logic and the dashboard call these functions independently.

All functions accept a SQLAlchemy Session as their first argument so that
the caller controls transaction scope (important for bulk operations and tests).
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import func, select, and_, asc, desc, insert as sa_insert, update as sa_update, delete as sa_delete
from sqlalchemy.orm import Session

from database.models import (
    LogEvent,
    AttackIncident,
    RelevanceModelMetadata,
    EventRelevance,
    EventCorrelation,
    AttackTimeline,
    IncidentSummary,
)
from backend.schemas.schemas import (
    LogEventCreate,
    LogEventRead,
    LogEventFilter,
    LogEventPage,
    LogStatsResponse,
    EventTypeStat,
    SeverityStat,
    LogSourceStat,
    TopIpStat,
    AttackIncidentCreate,
    AttackIncidentRead,
    AttackIncidentPage,
)

logger = logging.getLogger(__name__)


# ===========================================================================
# LogEvent CRUD
# ===========================================================================

def create_log_event(db: Session, event: LogEventCreate) -> LogEventRead:
    """
    Insert a single log event into the database.

    Parameters
    ----------
    db : Session
        Active SQLAlchemy session (caller manages transaction).
    event : LogEventCreate
        Validated event data.

    Returns
    -------
    LogEventRead
        The persisted event, read back from the session.
    """
    db_event = LogEvent(**event.model_dump())
    db.add(db_event)
    db.commit()
    db.refresh(db_event)
    return LogEventRead.model_validate(db_event)


def create_log_events_bulk(
    db: Session,
    events: list[LogEventCreate],
    batch_size: int = 500,
) -> int:
    """
    Bulk-insert log events in batches for performance.

    Uses SQLAlchemy 2.x db.execute(insert(...), [...]) so that the session's
    own bound connection is used — this is essential for in-memory test DBs.

    Parameters
    ----------
    db : Session
        Active SQLAlchemy session.
    events : list[LogEventCreate]
        List of validated events to insert.
    batch_size : int
        Number of rows per INSERT batch.

    Returns
    -------
    int
        Total number of events successfully inserted.
    """
    if not events:
        return 0

    inserted = 0
    for i in range(0, len(events), batch_size):
        batch = events[i : i + batch_size]
        db.execute(sa_insert(LogEvent), [e.model_dump() for e in batch])
        db.commit()
        inserted += len(batch)
        logger.debug("Bulk inserted batch %d/%d (%d events)",
                     i // batch_size + 1,
                     (len(events) - 1) // batch_size + 1,
                     len(batch))

    logger.info("Bulk inserted %d log events total", inserted)
    return inserted



def get_log_event(db: Session, event_id: str) -> Optional[LogEventRead]:
    """
    Fetch a single log event by its UUID.

    Returns None if not found.
    """
    row = db.get(LogEvent, event_id)
    return LogEventRead.model_validate(row) if row else None


def get_log_events_by_ids(
    db: Session,
    event_ids: list[str] | set[str] | tuple[str, ...],
) -> dict[str, LogEventRead]:
    """Fetch multiple LogEvents by UUID and return `{event_id: LogEventRead}`."""
    ids = [eid for eid in set(event_ids) if eid]
    if not ids:
        return {}
    rows = db.scalars(select(LogEvent).where(LogEvent.id.in_(ids))).all()
    return {row.id: LogEventRead.model_validate(row) for row in rows}


def get_log_events(
    db: Session,
    filters: Optional[LogEventFilter] = None,
) -> LogEventPage:
    """
    Fetch a paginated, filtered list of log events.

    Parameters
    ----------
    db : Session
        Active SQLAlchemy session.
    filters : LogEventFilter | None
        Optional filter + pagination parameters.
        If None, returns first 100 events unfiltered.

    Returns
    -------
    LogEventPage
        Paginated result with total count.
    """
    f = filters or LogEventFilter()
    conditions = _build_log_conditions(f)

    # Count query
    count_stmt = select(func.count(LogEvent.id)).where(and_(*conditions))
    total = db.scalar(count_stmt) or 0

    # Data query
    data_stmt = (
        select(LogEvent)
        .where(and_(*conditions))
        .order_by(desc(LogEvent.timestamp))
        .offset(f.skip)
        .limit(f.limit)
    )
    rows = db.scalars(data_stmt).all()
    items = [LogEventRead.model_validate(r) for r in rows]

    return LogEventPage(total=total, skip=f.skip, limit=f.limit, items=items)


def _build_log_conditions(f: LogEventFilter) -> list:
    """Build a list of SQLAlchemy filter conditions from a LogEventFilter."""
    conds = []
    if f.source_ip:
        conds.append(LogEvent.source_ip == f.source_ip)
    if f.destination_ip:
        conds.append(LogEvent.destination_ip == f.destination_ip)
    if f.event_type:
        conds.append(LogEvent.event_type == f.event_type.upper())
    if f.severity:
        conds.append(LogEvent.severity == f.severity.upper())
    if f.log_source:
        conds.append(LogEvent.log_source == f.log_source.upper())
    if f.username:
        conds.append(LogEvent.username == f.username)
    if f.timestamp_from:
        conds.append(LogEvent.timestamp >= f.timestamp_from)
    if f.timestamp_to:
        conds.append(LogEvent.timestamp <= f.timestamp_to)
    return conds if conds else [True]  # no conditions → match all


def get_log_stats(db: Session) -> LogStatsResponse:
    """
    Compute aggregate statistics over all stored log events.

    Returns
    -------
    LogStatsResponse
        Counts by event type, severity, log source, and top IPs.
    """
    # Total count
    total = db.scalar(select(func.count(LogEvent.id))) or 0

    # By event_type
    by_event_type = [
        EventTypeStat(event_type=row[0], count=row[1])
        for row in db.execute(
            select(LogEvent.event_type, func.count(LogEvent.id))
            .group_by(LogEvent.event_type)
            .order_by(desc(func.count(LogEvent.id)))
        ).all()
    ]

    # By severity
    by_severity = [
        SeverityStat(severity=row[0], count=row[1])
        for row in db.execute(
            select(LogEvent.severity, func.count(LogEvent.id))
            .group_by(LogEvent.severity)
            .order_by(desc(func.count(LogEvent.id)))
        ).all()
    ]

    # By log_source
    by_log_source = [
        LogSourceStat(log_source=row[0], count=row[1])
        for row in db.execute(
            select(LogEvent.log_source, func.count(LogEvent.id))
            .group_by(LogEvent.log_source)
            .order_by(desc(func.count(LogEvent.id)))
        ).all()
    ]

    # Top 10 source IPs
    top_src = [
        TopIpStat(ip=row[0], count=row[1])
        for row in db.execute(
            select(LogEvent.source_ip, func.count(LogEvent.id))
            .where(LogEvent.source_ip.isnot(None))
            .group_by(LogEvent.source_ip)
            .order_by(desc(func.count(LogEvent.id)))
            .limit(10)
        ).all()
    ]

    # Top 10 destination IPs
    top_dst = [
        TopIpStat(ip=row[0], count=row[1])
        for row in db.execute(
            select(LogEvent.destination_ip, func.count(LogEvent.id))
            .where(LogEvent.destination_ip.isnot(None))
            .group_by(LogEvent.destination_ip)
            .order_by(desc(func.count(LogEvent.id)))
            .limit(10)
        ).all()
    ]

    # Time range
    time_row = db.execute(
        select(func.min(LogEvent.timestamp), func.max(LogEvent.timestamp))
    ).one()
    earliest, latest = time_row[0], time_row[1]

    return LogStatsResponse(
        total_events=total,
        by_event_type=by_event_type,
        by_severity=by_severity,
        by_log_source=by_log_source,
        top_source_ips=top_src,
        top_destination_ips=top_dst,
        earliest_event=earliest,
        latest_event=latest,
    )


def delete_all_log_events(db: Session) -> int:
    """
    Delete all log events (used for testing / reset).

    Returns
    -------
    int
        Number of rows deleted.
    """
    count = db.query(LogEvent).delete()
    db.commit()
    return count


# ===========================================================================
# AttackIncident CRUD
# ===========================================================================

def create_attack_incident(
    db: Session, incident: AttackIncidentCreate
) -> AttackIncidentRead:
    """
    Insert a single attack incident into the database.

    Parameters
    ----------
    db : Session
    incident : AttackIncidentCreate
        Validated incident data from the detection engine.

    Returns
    -------
    AttackIncidentRead
        The persisted incident.
    """
    db_incident = AttackIncident(**incident.model_dump())
    db.add(db_incident)
    db.commit()
    db.refresh(db_incident)
    return AttackIncidentRead.model_validate(db_incident)


def create_attack_incidents_bulk(
    db: Session, incidents: list[AttackIncidentCreate]
) -> int:
    """
    Bulk-insert multiple attack incidents.

    Returns
    -------
    int
        Number of incidents inserted.
    """
    if not incidents:
        return 0
    db.execute(sa_insert(AttackIncident), [i.model_dump() for i in incidents])
    db.commit()
    logger.info("Bulk inserted %d attack incidents", len(incidents))
    return len(incidents)


def get_attack_incident(
    db: Session, attack_id: str
) -> Optional[AttackIncidentRead]:
    """
    Fetch a single attack incident by its UUID.

    Returns None if not found.
    """
    row = db.get(AttackIncident, attack_id)
    return AttackIncidentRead.model_validate(row) if row else None


def get_attack_incidents(
    db: Session,
    attack_type: Optional[str] = None,
    source_ip: Optional[str] = None,
    skip: int = 0,
    limit: int = 100,
) -> AttackIncidentPage:
    """
    Fetch a paginated list of attack incidents with optional filters.

    Parameters
    ----------
    db : Session
    attack_type : str | None
        Filter by attack type (e.g. "SSH_BRUTE_FORCE").
    source_ip : str | None
        Filter by attacker source IP.
    skip : int
        Pagination offset.
    limit : int
        Maximum number of results (capped at 10,000).

    Returns
    -------
    AttackIncidentPage
    """
    limit = min(limit, 10_000)
    conds = []
    if attack_type:
        conds.append(AttackIncident.attack_type == attack_type.upper())
    if source_ip:
        conds.append(AttackIncident.source_ip == source_ip)

    where_clause = and_(*conds) if conds else True

    total = db.scalar(
        select(func.count(AttackIncident.attack_id)).where(where_clause)
    ) or 0

    rows = db.scalars(
        select(AttackIncident)
        .where(where_clause)
        .order_by(desc(AttackIncident.created_at))
        .offset(skip)
        .limit(limit)
    ).all()

    return AttackIncidentPage(
        total=total,
        skip=skip,
        limit=limit,
        items=[AttackIncidentRead.model_validate(r) for r in rows],
    )


def delete_all_attack_incidents(db: Session) -> int:
    """Delete all attack incidents (used for testing / reset)."""
    count = db.query(AttackIncident).delete()
    db.commit()
    return count


# ===========================================================================
# Helper: NormalizedEvent → LogEventCreate
# ===========================================================================

def normalized_to_create(normalized_event: Any) -> LogEventCreate:
    """
    Convert a NormalizedEvent dataclass into a LogEventCreate schema.

    This bridges the preprocessing layer (NormalizedEvent) with the
    database layer (LogEventCreate) without coupling them directly.

    Parameters
    ----------
    normalized_event : NormalizedEvent
        A normalized event from preprocessing/normalizer.py.

    Returns
    -------
    LogEventCreate
    """
    d = normalized_event.to_dict() if hasattr(normalized_event, "to_dict") else dict(normalized_event)
    # Drop keys not in LogEventCreate
    allowed = {
        "id", "timestamp", "source_ip", "destination_ip",
        "source_port", "destination_port", "username",
        "event_type", "protocol", "severity", "message", "log_source",
    }
    filtered = {k: v for k, v in d.items() if k in allowed}
    return LogEventCreate(**filtered)


# ===========================================================================
# Part 2: RelevanceModelMetadata & EventRelevance CRUD
# ===========================================================================

def save_relevance_model_metadata(
    db: Session,
    *,
    model_version: str,
    algorithm: str,
    feature_names_json: str,
    hyperparameters_json: Optional[str],
    metrics_json: Optional[str],
    train_size: int,
    val_size: int,
    test_size: int,
    high_threshold: float,
    low_threshold: float,
    model_path: str,
    is_active: bool = True,
) -> RelevanceModelMetadata:
    """Persist trained model metadata and optionally mark it as the active model."""
    if is_active:
        db.execute(sa_update(RelevanceModelMetadata).values(is_active=False))

    existing = db.scalar(
        select(RelevanceModelMetadata).where(RelevanceModelMetadata.model_version == model_version)
    )
    if existing is not None:
        existing.algorithm = algorithm
        existing.feature_names_json = feature_names_json
        existing.hyperparameters_json = hyperparameters_json
        existing.metrics_json = metrics_json
        existing.train_size = train_size
        existing.val_size = val_size
        existing.test_size = test_size
        existing.high_threshold = high_threshold
        existing.low_threshold = low_threshold
        existing.model_path = model_path
        existing.is_active = is_active
        db.commit()
        db.refresh(existing)
        return existing

    row = RelevanceModelMetadata(
        id=str(uuid.uuid4()),
        model_version=model_version,
        algorithm=algorithm,
        feature_names_json=feature_names_json,
        hyperparameters_json=hyperparameters_json,
        metrics_json=metrics_json,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        high_threshold=high_threshold,
        low_threshold=low_threshold,
        model_path=model_path,
        is_active=is_active,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def get_active_relevance_model_metadata(db: Session) -> Optional[RelevanceModelMetadata]:
    """Return the currently active RelevanceModelMetadata row, or None."""
    return db.scalar(
        select(RelevanceModelMetadata)
        .where(RelevanceModelMetadata.is_active.is_(True))
        .order_by(desc(RelevanceModelMetadata.trained_at))
        .limit(1)
    )


def upsert_event_relevance_batch(
    db: Session,
    attack_id: str,
    records: list[dict[str, Any]],
) -> int:
    """
    Store or replace EventRelevance rows for a given `attack_id`.
    Does NOT modify or delete original LogEvent rows.
    """
    if not records:
        return 0

    db.execute(sa_delete(EventRelevance).where(EventRelevance.attack_id == attack_id))
    rows = [
        {
            "id": str(uuid.uuid4()),
            "attack_id": attack_id,
            "event_id": r["event_id"],
            "relevance_score": r.get("relevance_score"),
            "predicted_label": r.get("predicted_label"),
            "relevance_tier": r.get("relevance_tier", "UNAVAILABLE"),
            "model_version": r.get("model_version"),
            "shap_explanation_json": r.get("shap_explanation_json"),
        }
        for r in records
    ]
    db.execute(sa_insert(EventRelevance), rows)
    db.commit()
    return len(rows)


def get_event_relevance_for_attack(
    db: Session,
    attack_id: str,
) -> list[EventRelevance]:
    """Retrieve stored EventRelevance rows for an attack, ordered by score descending."""
    return list(
        db.scalars(
            select(EventRelevance)
            .where(EventRelevance.attack_id == attack_id)
            .order_by(desc(EventRelevance.relevance_score))
        ).all()
    )


# ===========================================================================
# Part 2: EventCorrelation CRUD
# ===========================================================================

def upsert_event_correlations(
    db: Session,
    attack_id: str,
    correlations: list[dict[str, Any]],
) -> int:
    """
    Store correlation links for `attack_id`, deduplicating (source_event_id, target_event_id)
    pairs and replacing any previous correlations for that incident.
    """
    db.execute(sa_delete(EventCorrelation).where(EventCorrelation.attack_id == attack_id))
    if not correlations:
        db.commit()
        return 0

    seen_pairs: set[tuple[str, str]] = set()
    rows: list[dict[str, Any]] = []
    for c in correlations:
        src = c["source_event_id"]
        tgt = c["target_event_id"]
        if src == tgt or (src, tgt) in seen_pairs:
            continue
        seen_pairs.add((src, tgt))
        rows.append({
            "correlation_id": c.get("correlation_id") or str(uuid.uuid4()),
            "attack_id": attack_id,
            "source_event_id": src,
            "target_event_id": tgt,
            "correlation_score": float(c["correlation_score"]),
            "correlation_type": c["correlation_type"],
            "explanation": c.get("explanation"),
        })

    if rows:
        db.execute(sa_insert(EventCorrelation), rows)
    db.commit()
    return len(rows)


def get_event_correlations_for_attack(
    db: Session,
    attack_id: str,
) -> list[EventCorrelation]:
    """Retrieve stored EventCorrelation rows for `attack_id`, ordered by score descending."""
    return list(
        db.scalars(
            select(EventCorrelation)
            .where(EventCorrelation.attack_id == attack_id)
            .order_by(desc(EventCorrelation.correlation_score))
        ).all()
    )


# ===========================================================================
# Part 2: AttackTimeline CRUD
# ===========================================================================

def upsert_attack_timeline(
    db: Session,
    attack_id: str,
    entries: list[dict[str, Any]],
) -> int:
    """
    Replace reconstructed AttackTimeline rows for `attack_id`.
    Does NOT modify original LogEvent or AttackIncident records.
    """
    db.execute(sa_delete(AttackTimeline).where(AttackTimeline.attack_id == attack_id))
    if not entries:
        db.commit()
        return 0

    seen_events: set[str] = set()
    rows: list[dict[str, Any]] = []
    for entry in entries:
        ev_id = entry["event_id"]
        if ev_id in seen_events:
            continue
        seen_events.add(ev_id)
        seq = entry.get("sequence_number", entry.get("sequence_order", 1))
        rows.append({
            "id": entry.get("timeline_id") or entry.get("id") or str(uuid.uuid4()),
            "attack_id": attack_id,
            "event_id": ev_id,
            "sequence_order": int(seq),
            "timestamp": entry.get("timestamp"),
            "stage": entry.get("attack_stage") or entry["stage"],
            "mitre_tactic": entry.get("mitre_tactic"),
            "stage_confidence": entry.get("stage_confidence"),
            "relevance_score": entry.get("relevance_score"),
            "description": entry.get("event_description") or entry["description"],
            "evidence_explanation": entry.get("evidence_explanation"),
            "timing_status": entry.get("timing_status"),
            "ordering_uncertain": bool(entry.get("ordering_uncertain", False)),
            "branch_id": entry.get("branch_id"),
        })

    if rows:
        db.execute(sa_insert(AttackTimeline), rows)
    db.commit()
    return len(rows)


def get_attack_timeline(
    db: Session,
    attack_id: str,
) -> list[AttackTimeline]:
    """Retrieve reconstructed AttackTimeline rows ordered chronologically by `sequence_order`."""
    return list(
        db.scalars(
            select(AttackTimeline)
            .where(AttackTimeline.attack_id == attack_id)
            .order_by(asc(AttackTimeline.sequence_order))
        ).all()
    )


# ===========================================================================
# Part 2: IncidentSummary CRUD
# ===========================================================================

def upsert_incident_summary(
    db: Session,
    attack_id: str,
    *,
    summary_text: str,
    key_indicators_json: str,
    affected_assets_json: str,
    recommended_actions_json: str,
    attack_type: Optional[str] = None,
    source_ip: Optional[str] = None,
    target_ip: Optional[str] = None,
    affected_user: Optional[str] = None,
    observed_impact: Optional[str] = None,
    evidence_references_json: Optional[str] = None,
    uncertainties_json: Optional[str] = None,
    generation_method: str = "DETERMINISTIC_TEMPLATE",
) -> IncidentSummary:
    """Insert or update the IncidentSummary row for `attack_id`."""
    existing = db.scalar(
        select(IncidentSummary).where(IncidentSummary.attack_id == attack_id)
    )
    if existing is not None:
        existing.summary_text = summary_text
        existing.attack_type = attack_type
        existing.source_ip = source_ip
        existing.target_ip = target_ip
        existing.affected_user = affected_user
        existing.observed_impact = observed_impact
        existing.evidence_references_json = evidence_references_json
        existing.uncertainties_json = uncertainties_json
        existing.generation_method = generation_method
        existing.key_indicators_json = key_indicators_json
        existing.affected_assets_json = affected_assets_json
        existing.recommended_actions_json = recommended_actions_json
        db.commit()
        db.refresh(existing)
        return existing

    row = IncidentSummary(
        id=str(uuid.uuid4()),
        attack_id=attack_id,
        summary_text=summary_text,
        attack_type=attack_type,
        source_ip=source_ip,
        target_ip=target_ip,
        affected_user=affected_user,
        observed_impact=observed_impact,
        evidence_references_json=evidence_references_json,
        uncertainties_json=uncertainties_json,
        generation_method=generation_method,
        key_indicators_json=key_indicators_json,
        affected_assets_json=affected_assets_json,
        recommended_actions_json=recommended_actions_json,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def get_incident_summary(
    db: Session,
    attack_id: str,
) -> Optional[IncidentSummary]:
    """Retrieve stored IncidentSummary row for `attack_id`, or None."""
    return db.scalar(
        select(IncidentSummary).where(IncidentSummary.attack_id == attack_id)
    )
