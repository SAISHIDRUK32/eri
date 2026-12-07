"""
relevance/feature_engineering.py — Pairwise (AttackIncident, LogEvent) feature extractor.

Every feature vector represents one (AttackIncident, LogEvent) pair and answers:
"What observable temporal, network, identity, event, and message signals connect
this LogEvent to this AttackIncident?"

Design rules:
  - Never execute, eval, or shell-out on log message content.
  - Never use raw IP addresses or usernames as unrestricted numeric inputs.
  - Handle missing timestamps, IPs, ports, protocols, and usernames safely.
  - Categorical features use deterministic fixed-vocabulary one-hot encoding.
  - Never use target labels or post-hoc explanations as features (no leakage).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional, Sequence

import pandas as pd

from backend.schemas.schemas import AttackIncidentRead, LogEventRead
from config import EventType, LogSource, Severity, settings

# ---------------------------------------------------------------------------
# Fixed vocabularies for deterministic categorical encoding
# ---------------------------------------------------------------------------

EVENT_TYPE_VOCAB: tuple[str, ...] = (
    EventType.LOGIN_FAILED,
    EventType.LOGIN_SUCCESS,
    EventType.CONNECTION,
    EventType.PORT_ACCESS,
    EventType.HTTP_REQUEST,
    EventType.HTTP_ERROR,
    EventType.FILE_ACCESS,
    EventType.UNKNOWN,
)

SEVERITY_VOCAB: tuple[str, ...] = (
    Severity.INFO,
    Severity.LOW,
    Severity.MEDIUM,
    Severity.HIGH,
    Severity.CRITICAL,
)

SEVERITY_ORDINAL_MAP: dict[str, int] = {
    Severity.INFO: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}

LOG_SOURCE_VOCAB: tuple[str, ...] = (
    LogSource.SSH,
    LogSource.FIREWALL,
    LogSource.WEBSERVER,
    LogSource.UNKNOWN,
)

# Default expected ports / protocols per Part 1 attack type (observable domain priors)
_ATTACK_DEFAULT_PORTS: dict[str, frozenset[int]] = {
    "SSH_BRUTE_FORCE": frozenset({22, 2222}),
    "PORT_SCAN": frozenset(),
    "SUSPICIOUS_WEB_REQUEST": frozenset({80, 443, 8080, 8443}),
}

_ATTACK_DEFAULT_PROTOCOLS: dict[str, frozenset[str]] = {
    "SSH_BRUTE_FORCE": frozenset({"SSH", "TCP"}),
    "PORT_SCAN": frozenset({"TCP", "UDP", "ICMP"}),
    "SUSPICIOUS_WEB_REQUEST": frozenset({"HTTP", "HTTPS", "TCP"}),
}

# ---------------------------------------------------------------------------
# Safe compiled regexes for message & identifier extraction
# ---------------------------------------------------------------------------

_RE_SESSION_ID = re.compile(r"(?:session[=:\s]+|sid[=:\s]+)([A-Za-z0-9_-]{2,32})", re.IGNORECASE)
_RE_PROCESS_ID = re.compile(r"\[(?:pid\s+)?(\d{1,7})\]", re.IGNORECASE)

_RE_FAILED_LOGIN = re.compile(
    r"\b(?:failed password|failed publickey|authentication failure|invalid user|login failed|unauthorized)\b",
    re.IGNORECASE,
)
_RE_SUCCESS_LOGIN = re.compile(
    r"\b(?:accepted password|accepted publickey|session opened|login succeeded|authenticated)\b",
    re.IGNORECASE,
)
_RE_PRIVILEGE_CMD = re.compile(
    r"\b(?:sudo|su\s+|root|chmod|chown|useradd|usermod|visudo|passwd|pkexec)\b",
    re.IGNORECASE,
)
_RE_FILE_ACCESS = re.compile(
    r"(?:/etc/passwd|/etc/shadow|/var/log|\.conf\b|\.log\b|\b(?:cat|less|head|tail|scp|sftp)\b)",
    re.IGNORECASE,
)
_RE_CONNECTION = re.compile(
    r"\b(?:connection closed|disconnected|connect(?:ed)?|drop|accept|reject|allow|block|syn|ack)\b",
    re.IGNORECASE,
)

# Pre-compile web suspicious indicators from settings (safe literal matching)
_SUSPICIOUS_WEB_PATTERNS: tuple[str, ...] = tuple(
    p.lower() for p in settings.web_attack_signatures
)


def _to_naive(dt: Optional[datetime]) -> Optional[datetime]:
    """Normalize a datetime to timezone-naive for safe subtraction."""
    if dt is None:
        return None
    return dt.replace(tzinfo=None) if dt.tzinfo is not None else dt


def extract_session_id(message: Optional[str]) -> Optional[str]:
    """Safely extract a session identifier from a log message if present."""
    if not message:
        return None
    m = _RE_SESSION_ID.search(message)
    return m.group(1) if m else None


def extract_process_id(message: Optional[str]) -> Optional[str]:
    """Safely extract a numeric process ID from a log message if present."""
    if not message:
        return None
    m = _RE_PROCESS_ID.search(message)
    return m.group(1) if m else None


@dataclass
class IncidentContext:
    """
    Observable non-leaky context associated with an AttackIncident.

    Used to check port, protocol, username, session_id, and process_id
    matches when `AttackIncidentRead` alone does not store those fields.
    """

    usernames: frozenset[str] = field(default_factory=frozenset)
    source_ports: frozenset[int] = field(default_factory=frozenset)
    destination_ports: frozenset[int] = field(default_factory=frozenset)
    protocols: frozenset[str] = field(default_factory=frozenset)
    session_ids: frozenset[str] = field(default_factory=frozenset)
    process_ids: frozenset[str] = field(default_factory=frozenset)


def build_incident_context(
    incident: AttackIncidentRead,
    observable_events: Optional[Sequence[LogEventRead]] = None,
) -> IncidentContext:
    """
    Build an IncidentContext from observable events inside the incident's
    triggering window (matching source_ip / target_ip within [start_time, end_time]).
    Does NOT read any ground-truth labels.
    """
    usernames: set[str] = set()
    src_ports: set[int] = set()
    dst_ports: set[int] = set(_ATTACK_DEFAULT_PORTS.get(incident.attack_type, frozenset()))
    protocols: set[str] = set(_ATTACK_DEFAULT_PROTOCOLS.get(incident.attack_type, frozenset()))
    session_ids: set[str] = set()
    process_ids: set[str] = set()

    if observable_events:
        inc_start = _to_naive(incident.start_time)
        inc_end = _to_naive(incident.end_time)

        for ev in observable_events:
            ev_ts = _to_naive(ev.timestamp)
            if inc_start is not None and inc_end is not None and ev_ts is not None:
                if not (inc_start <= ev_ts <= inc_end):
                    continue
            # Only collect observable attributes from events matching incident IPs
            ip_related = (
                (incident.source_ip and ev.source_ip == incident.source_ip)
                or (incident.target_ip and ev.destination_ip == incident.target_ip)
            )
            if not ip_related:
                continue

            if ev.username:
                usernames.add(ev.username)
            if ev.source_port is not None:
                src_ports.add(ev.source_port)
            if ev.destination_port is not None:
                dst_ports.add(ev.destination_port)
            if ev.protocol:
                protocols.add(ev.protocol.upper())
            sid = extract_session_id(ev.message)
            if sid:
                session_ids.add(sid)
            pid = extract_process_id(ev.message)
            if pid:
                process_ids.add(pid)

    return IncidentContext(
        usernames=frozenset(usernames),
        source_ports=frozenset(src_ports),
        destination_ports=frozenset(dst_ports),
        protocols=frozenset(protocols),
        session_ids=frozenset(session_ids),
        process_ids=frozenset(process_ids),
    )


# ---------------------------------------------------------------------------
# Ordered feature list (canonical schema for ML training & inference)
# ---------------------------------------------------------------------------

def get_feature_names() -> list[str]:
    """Return the deterministic ordered list of all extracted ML feature names."""
    names: list[str] = [
        # Temporal features
        "time_difference_seconds",
        "absolute_time_difference",
        "within_attack_window",
        "temporal_proximity_score",
        "event_before_incident",
        "event_after_incident",
        "has_valid_timestamps",
        # Network features
        "source_ip_match",
        "destination_ip_match",
        "source_to_target_match",
        "destination_to_target_match",
        "source_port_match",
        "destination_port_match",
        "protocol_match",
        # Identity features
        "username_match",
        "session_id_match",
        "process_id_match",
        # Event features (numeric + frequency)
        "event_severity_numeric",
        "event_frequency",
        "repeated_event_indicator",
    ]
    names.extend(f"event_type_{et}" for et in EVENT_TYPE_VOCAB)
    names.extend(f"severity_{sev}" for sev in SEVERITY_VOCAB)
    names.extend(f"log_source_{ls}" for ls in LOG_SOURCE_VOCAB)
    names.extend([
        # Message features
        "failed_login_indicator",
        "successful_login_indicator",
        "suspicious_request_indicator",
        "privilege_command_indicator",
        "file_access_indicator",
        "connection_indicator",
    ])
    return names


FEATURE_NAMES: tuple[str, ...] = tuple(get_feature_names())


def extract_pair_features(
    incident: AttackIncidentRead,
    event: LogEventRead,
    *,
    incident_context: Optional[IncidentContext] = None,
    event_frequency: int = 1,
    half_life_seconds: Optional[float] = None,
) -> dict[str, float | int]:
    """
    Extract a fixed-schema numeric feature dictionary for one
    (AttackIncident, LogEvent) pair.

    Missing timestamps, IPs, ports, protocols, or usernames are handled
    gracefully without raising exceptions.
    """
    ctx = incident_context or build_incident_context(incident)
    half_life = (
        half_life_seconds
        if half_life_seconds is not None and half_life_seconds > 0
        else settings.temporal_decay_half_life_seconds
    )

    # ------------------------------------------------------------------ #
    # 1. Temporal features                                                #
    # ------------------------------------------------------------------ #
    ev_ts = _to_naive(event.timestamp)
    inc_start = _to_naive(incident.start_time)
    inc_end = _to_naive(incident.end_time)

    if inc_start is None and inc_end is not None:
        inc_start = inc_end
    if inc_end is None and inc_start is not None:
        inc_end = inc_start

    if ev_ts is not None and inc_start is not None and inc_end is not None:
        has_valid_ts = 1
        time_diff = (ev_ts - inc_start).total_seconds()
        abs_time_diff = abs(time_diff)
        within_window = 1 if (inc_start <= ev_ts <= inc_end) else 0
        before_inc = 1 if ev_ts < inc_start else 0
        after_inc = 1 if ev_ts > inc_end else 0

        if within_window:
            proximity = 1.0
        else:
            dist = (inc_start - ev_ts).total_seconds() if before_inc else (ev_ts - inc_end).total_seconds()
            proximity = math.exp(-max(0.0, dist) / max(1.0, half_life))
    else:
        has_valid_ts = 0
        time_diff = 0.0
        abs_time_diff = 0.0
        within_window = 0
        before_inc = 0
        after_inc = 0
        proximity = 0.0

    # ------------------------------------------------------------------ #
    # 2. Network features                                                 #
    # ------------------------------------------------------------------ #
    src_ip_match = 1 if (incident.source_ip and event.source_ip == incident.source_ip) else 0
    dst_ip_match = 1 if (incident.target_ip and event.destination_ip == incident.target_ip) else 0
    src_to_tgt_match = 1 if (incident.target_ip and event.source_ip == incident.target_ip) else 0
    dst_to_tgt_match = 1 if (incident.source_ip and event.destination_ip == incident.source_ip) else 0

    src_port_match = 1 if (event.source_port is not None and event.source_port in ctx.source_ports) else 0
    dst_port_match = 1 if (event.destination_port is not None and event.destination_port in ctx.destination_ports) else 0

    proto_upper = event.protocol.upper() if event.protocol else None
    proto_match = 1 if (proto_upper and proto_upper in ctx.protocols) else 0

    # ------------------------------------------------------------------ #
    # 3. Identity features                                                #
    # ------------------------------------------------------------------ #
    username_match = 1 if (event.username and event.username in ctx.usernames) else 0

    ev_sid = extract_session_id(event.message)
    session_id_match = 1 if (ev_sid and ev_sid in ctx.session_ids) else 0

    ev_pid = extract_process_id(event.message)
    process_id_match = 1 if (ev_pid and ev_pid in ctx.process_ids) else 0

    # ------------------------------------------------------------------ #
    # 4. Event features                                                   #
    # ------------------------------------------------------------------ #
    ev_type = event.event_type if event.event_type in EVENT_TYPE_VOCAB else EventType.UNKNOWN
    ev_sev = event.severity if event.severity in SEVERITY_VOCAB else Severity.INFO
    ev_src = event.log_source if event.log_source in LOG_SOURCE_VOCAB else LogSource.UNKNOWN

    freq = max(1, int(event_frequency))
    repeated_ind = 1 if freq > 1 else 0

    # ------------------------------------------------------------------ #
    # 5. Message features (safe, non-executing)                           #
    # ------------------------------------------------------------------ #
    msg = event.message or ""
    msg_lower = msg.lower()

    failed_login_ind = 1 if (ev_type == EventType.LOGIN_FAILED or _RE_FAILED_LOGIN.search(msg)) else 0
    success_login_ind = 1 if (ev_type == EventType.LOGIN_SUCCESS or _RE_SUCCESS_LOGIN.search(msg)) else 0
    suspicious_req_ind = 1 if any(pat in msg_lower for pat in _SUSPICIOUS_WEB_PATTERNS) else 0
    priv_cmd_ind = 1 if _RE_PRIVILEGE_CMD.search(msg) else 0
    file_access_ind = 1 if (ev_type == EventType.FILE_ACCESS or _RE_FILE_ACCESS.search(msg)) else 0
    conn_ind = 1 if (ev_type in (EventType.CONNECTION, EventType.PORT_ACCESS) or _RE_CONNECTION.search(msg)) else 0

    features: dict[str, float | int] = {
        "time_difference_seconds": round(float(time_diff), 3),
        "absolute_time_difference": round(float(abs_time_diff), 3),
        "within_attack_window": within_window,
        "temporal_proximity_score": round(float(proximity), 6),
        "event_before_incident": before_inc,
        "event_after_incident": after_inc,
        "has_valid_timestamps": has_valid_ts,
        "source_ip_match": src_ip_match,
        "destination_ip_match": dst_ip_match,
        "source_to_target_match": src_to_tgt_match,
        "destination_to_target_match": dst_to_tgt_match,
        "source_port_match": src_port_match,
        "destination_port_match": dst_port_match,
        "protocol_match": proto_match,
        "username_match": username_match,
        "session_id_match": session_id_match,
        "process_id_match": process_id_match,
        "event_severity_numeric": SEVERITY_ORDINAL_MAP.get(ev_sev, 0),
        "event_frequency": freq,
        "repeated_event_indicator": repeated_ind,
    }

    for et in EVENT_TYPE_VOCAB:
        features[f"event_type_{et}"] = 1 if ev_type == et else 0
    for sev in SEVERITY_VOCAB:
        features[f"severity_{sev}"] = 1 if ev_sev == sev else 0
    for ls in LOG_SOURCE_VOCAB:
        features[f"log_source_{ls}"] = 1 if ev_src == ls else 0

    features.update({
        "failed_login_indicator": failed_login_ind,
        "successful_login_indicator": success_login_ind,
        "suspicious_request_indicator": suspicious_req_ind,
        "privilege_command_indicator": priv_cmd_ind,
        "file_access_indicator": file_access_ind,
        "connection_indicator": conn_ind,
    })

    return features


def extract_pair_features_batch(
    incident: AttackIncidentRead,
    events: Sequence[LogEventRead],
    *,
    incident_context: Optional[IncidentContext] = None,
    half_life_seconds: Optional[float] = None,
) -> pd.DataFrame:
    """
    Extract pairwise features for all candidate events against `incident`
    and return a DataFrame with columns ordered by `FEATURE_NAMES`.

    Computes observable `event_frequency` by `(source_ip, event_type)` within
    the provided candidate batch.
    """
    if not events:
        return pd.DataFrame(columns=list(FEATURE_NAMES))

    ctx = incident_context or build_incident_context(incident, events)
    freq_counter = Counter((ev.source_ip, ev.event_type) for ev in events)

    rows = [
        extract_pair_features(
            incident,
            ev,
            incident_context=ctx,
            event_frequency=freq_counter[(ev.source_ip, ev.event_type)],
            half_life_seconds=half_life_seconds,
        )
        for ev in events
    ]
    return pd.DataFrame(rows, columns=list(FEATURE_NAMES))
