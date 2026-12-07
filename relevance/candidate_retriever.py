"""
relevance/candidate_retriever.py — Candidate event retrieval for detected attacks.

Given an AttackIncident, retrieves potentially related LogEvent records using
configurable temporal windows and entity/attribute matching conditions.
Designed to cast a broad net so related pre-attack, in-attack, and post-attack
events are not prematurely filtered out before ML relevance scoring.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

from sqlalchemy import or_, and_, select
from sqlalchemy.orm import Session

from backend.schemas.schemas import AttackIncidentRead, LogEventRead
from config import settings
from database.models import LogEvent

logger = logging.getLogger(__name__)


def _to_naive(dt: Optional[datetime]) -> Optional[datetime]:
    """Normalize a datetime to timezone-naive for safe comparisons."""
    if dt is None:
        return None
    return dt.replace(tzinfo=None) if dt.tzinfo is not None else dt


@dataclass
class CandidateRetrievalConfig:
    """
    Configurable parameters controlling candidate event retrieval.

    Defaults are loaded from `config.settings` so no thresholds are hardcoded
    in business logic.
    """

    lookback_seconds: int = settings.candidate_lookback_seconds
    lookahead_seconds: int = settings.candidate_lookahead_seconds
    max_results: int = settings.candidate_max_results

    # Condition toggles
    use_time_window: bool = True
    use_source_ip: bool = True
    use_destination_ip: bool = True
    use_cross_ip: bool = True
    use_username: bool = True
    use_event_type: bool = False
    use_protocol: bool = False
    use_port: bool = False

    # Optional explicit filters for event-level hints
    target_usernames: Optional[tuple[str, ...]] = None
    target_event_types: Optional[tuple[str, ...]] = None
    target_protocols: Optional[tuple[str, ...]] = None
    target_ports: Optional[tuple[int, ...]] = None

    # Include events with missing timestamp if they match an entity identifier
    include_missing_timestamp_entity_matches: bool = True


def _incident_window(
    incident: AttackIncidentRead,
    cfg: CandidateRetrievalConfig,
) -> tuple[Optional[datetime], Optional[datetime]]:
    """Compute [window_start, window_end] from incident bounds and config."""
    start = _to_naive(incident.start_time)
    end = _to_naive(incident.end_time)

    if start is None and end is None:
        return None, None
    if start is None:
        start = end
    if end is None:
        end = start

    window_start = start - timedelta(seconds=max(0, cfg.lookback_seconds))
    window_end = end + timedelta(seconds=max(0, cfg.lookahead_seconds))
    return window_start, window_end


def _matches_entity_conditions(
    event: LogEventRead,
    incident: AttackIncidentRead,
    cfg: CandidateRetrievalConfig,
) -> bool:
    """Return True if the event matches any configured entity/attribute condition."""
    inc_src = incident.source_ip
    inc_dst = incident.target_ip

    if cfg.use_source_ip and inc_src and event.source_ip == inc_src:
        return True
    if cfg.use_destination_ip and inc_dst and event.destination_ip == inc_dst:
        return True
    if cfg.use_cross_ip:
        if inc_dst and event.source_ip == inc_dst:
            return True
        if inc_src and event.destination_ip == inc_src:
            return True

    if cfg.use_username and cfg.target_usernames and event.username:
        if event.username in cfg.target_usernames:
            return True

    if cfg.use_event_type and cfg.target_event_types:
        if event.event_type in cfg.target_event_types:
            return True

    if cfg.use_protocol and cfg.target_protocols and event.protocol:
        if event.protocol.upper() in {p.upper() for p in cfg.target_protocols}:
            return True

    if cfg.use_port and cfg.target_ports:
        if event.source_port in cfg.target_ports or event.destination_port in cfg.target_ports:
            return True

    return False


def retrieve_candidates_from_events(
    incident: AttackIncidentRead,
    events: list[LogEventRead],
    config: Optional[CandidateRetrievalConfig] = None,
) -> list[LogEventRead]:
    """
    Filter an in-memory list of LogEventRead objects down to candidates
    potentially related to `incident`.

    Retrieval logic:
    - An event is included if it falls inside [start_time - lookback, end_time + lookahead]
      (when time window is enabled and incident has timestamps).
    - An event is ALSO included if it matches any configured entity condition
      (source IP, target IP, cross-IP, username, port, protocol, event_type),
      even if its timestamp is missing or outside the window (broad recall).
    - Results are ordered deterministically by timestamp (missing timestamps last)
      and capped at `config.max_results`.
    """
    cfg = config or CandidateRetrievalConfig()
    if not events:
        return []

    win_start, win_end = _incident_window(incident, cfg)
    has_window = cfg.use_time_window and win_start is not None and win_end is not None

    candidates: list[LogEventRead] = []
    seen_ids: set[str] = set()

    for event in events:
        if event.id in seen_ids:
            continue

        ev_ts = _to_naive(event.timestamp)
        in_window = False
        if has_window and ev_ts is not None:
            in_window = win_start <= ev_ts <= win_end

        entity_match = _matches_entity_conditions(event, incident, cfg)

        if ev_ts is None:
            include = entity_match and cfg.include_missing_timestamp_entity_matches
            if not has_window and not entity_match:
                include = False
        else:
            include = in_window or entity_match

        if include:
            seen_ids.add(event.id)
            candidates.append(event)

    # Sort deterministically: timestamped events chronologically, None timestamps last
    candidates.sort(
        key=lambda e: (
            e.timestamp is None,
            _to_naive(e.timestamp) or datetime.max,
            e.id,
        )
    )

    if len(candidates) > cfg.max_results:
        logger.debug(
            "[CandidateRetriever] Capping %d candidates to max_results=%d for attack %s",
            len(candidates),
            cfg.max_results,
            incident.attack_id,
        )
        candidates = candidates[: cfg.max_results]

    return candidates


def retrieve_candidates(
    db: Session,
    incident: AttackIncidentRead,
    config: Optional[CandidateRetrievalConfig] = None,
) -> list[LogEventRead]:
    """
    Query the database for candidate LogEvent records potentially related to
    `incident`, using SQLAlchemy filters for efficiency and `retrieve_candidates_from_events`
    for consistent ordering and capping.
    """
    cfg = config or CandidateRetrievalConfig()
    win_start, win_end = _incident_window(incident, cfg)

    or_clauses = []

    if cfg.use_time_window and win_start is not None and win_end is not None:
        or_clauses.append(
            and_(
                LogEvent.timestamp.is_not(None),
                LogEvent.timestamp >= win_start,
                LogEvent.timestamp <= win_end,
            )
        )

    if cfg.use_source_ip and incident.source_ip:
        or_clauses.append(LogEvent.source_ip == incident.source_ip)

    if cfg.use_destination_ip and incident.target_ip:
        or_clauses.append(LogEvent.destination_ip == incident.target_ip)

    if cfg.use_cross_ip:
        if incident.target_ip:
            or_clauses.append(LogEvent.source_ip == incident.target_ip)
        if incident.source_ip:
            or_clauses.append(LogEvent.destination_ip == incident.source_ip)

    if cfg.use_username and cfg.target_usernames:
        or_clauses.append(LogEvent.username.in_(list(cfg.target_usernames)))

    if cfg.use_event_type and cfg.target_event_types:
        or_clauses.append(LogEvent.event_type.in_(list(cfg.target_event_types)))

    if cfg.use_protocol and cfg.target_protocols:
        or_clauses.append(LogEvent.protocol.in_(list(cfg.target_protocols)))

    if cfg.use_port and cfg.target_ports:
        ports = list(cfg.target_ports)
        or_clauses.append(
            or_(LogEvent.source_port.in_(ports), LogEvent.destination_port.in_(ports))
        )

    if not or_clauses:
        return []

    stmt = (
        select(LogEvent)
        .where(or_(*or_clauses))
        .order_by(LogEvent.timestamp.asc())
        .limit(cfg.max_results)
    )
    rows = db.execute(stmt).scalars().all()
    events = [LogEventRead.model_validate(row) for row in rows]
    return retrieve_candidates_from_events(incident, events, cfg)
