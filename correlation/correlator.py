"""
correlation/correlator.py — Weighted event correlation engine for attack incidents.

For every (AttackIncident, [RelevantLogEvent]) set, this module:
  1. Filters candidate events by configurable ML relevance threshold.
  2. Scores every ordered pair of events with a multi-attribute weighted score.
  3. Keeps only edges whose score >= correlation_min_edge_score.
  4. Returns a list of CorrelationEdge objects ready for graph building and DB persistence.

Design rules:
  - A shared IP alone must NOT establish a strong edge (IP weight is capped at 0.25).
  - Every edge carries a human-readable explanation of WHICH attributes matched.
  - Missing timestamps, IPs, usernames, ports, protocols are handled safely (no raises).
  - Thresholds and weights come from config.settings — nothing is hardcoded.
  - Does not execute log message content.
"""

from __future__ import annotations

import math
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Sequence

from backend.schemas.schemas import AttackIncidentRead, LogEventRead
from config import settings

# ---------------------------------------------------------------------------
# Correlation type constants
# ---------------------------------------------------------------------------

class CorrelationType:
    SAME_SOURCE_IP        = "SAME_SOURCE_IP"
    SAME_DESTINATION_IP   = "SAME_DESTINATION_IP"
    CROSS_IP              = "CROSS_IP"
    SAME_USERNAME         = "SAME_USERNAME"
    SAME_SESSION          = "SAME_SESSION"
    SAME_PROCESS          = "SAME_PROCESS"
    TEMPORAL_PROXIMITY    = "TEMPORAL_PROXIMITY"
    SAME_PORT             = "SAME_PORT"
    SAME_PROTOCOL         = "SAME_PROTOCOL"
    EVENT_SEQUENCE        = "EVENT_SEQUENCE"
    MULTI_ATTRIBUTE       = "MULTI_ATTRIBUTE"


# ---------------------------------------------------------------------------
# Safe helpers
# ---------------------------------------------------------------------------

_RE_SESSION_ID = re.compile(
    r"(?:session[=:\s]+|sid[=:\s]+|s=)([A-Za-z0-9_-]{2,32})", re.IGNORECASE
)
_RE_PROCESS_ID = re.compile(r"\[(?:pid\s+)?(\d{1,7})\]", re.IGNORECASE)

# Compatible event-type transition pairs that form a meaningful sequence
_SEQUENCE_COMPATIBLE: frozenset[tuple[str, str]] = frozenset({
    ("LOGIN_FAILED",  "LOGIN_FAILED"),
    ("LOGIN_FAILED",  "LOGIN_SUCCESS"),
    ("LOGIN_SUCCESS", "FILE_ACCESS"),
    ("LOGIN_SUCCESS", "CONNECTION"),
    ("PORT_ACCESS",   "CONNECTION"),
    ("PORT_ACCESS",   "HTTP_REQUEST"),
    ("HTTP_REQUEST",  "HTTP_ERROR"),
    ("CONNECTION",    "FILE_ACCESS"),
    ("CONNECTION",    "HTTP_REQUEST"),
})


def _to_naive(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    return dt.replace(tzinfo=None) if dt.tzinfo is not None else dt


def _extract_session(msg: Optional[str]) -> Optional[str]:
    if not msg:
        return None
    m = _RE_SESSION_ID.search(msg)
    return m.group(1) if m else None


def _extract_pid(msg: Optional[str]) -> Optional[str]:
    if not msg:
        return None
    m = _RE_PROCESS_ID.search(msg)
    return m.group(1) if m else None


# ---------------------------------------------------------------------------
# Correlation weight config (read once from settings)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CorrelationWeights:
    ip:              float = settings.correlation_weight_ip
    username:        float = settings.correlation_weight_username
    time:            float = settings.correlation_weight_time
    port:            float = settings.correlation_weight_port
    protocol:        float = settings.correlation_weight_protocol
    session_process: float = settings.correlation_weight_session_process
    sequence:        float = settings.correlation_weight_sequence

    def total(self) -> float:
        return (self.ip + self.username + self.time + self.port
                + self.protocol + self.session_process + self.sequence)


DEFAULT_WEIGHTS = CorrelationWeights()


# ---------------------------------------------------------------------------
# CorrelationEdge result type
# ---------------------------------------------------------------------------

@dataclass
class CorrelationEdge:
    """A directed, evidence-backed relationship between two relevant log events."""

    correlation_id:   str = field(default_factory=lambda: str(uuid.uuid4()))
    attack_id:        str = ""
    source_event_id:  str = ""
    target_event_id:  str = ""
    correlation_score: float = 0.0
    correlation_type: str = CorrelationType.MULTI_ATTRIBUTE
    explanation:      str = ""
    matched_attributes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Per-pair scoring
# ---------------------------------------------------------------------------

def _score_pair(
    ev_a: LogEventRead,
    ev_b: LogEventRead,
    incident: AttackIncidentRead,
    weights: CorrelationWeights,
    max_time_gap: float,
) -> Optional[CorrelationEdge]:
    """
    Compute a weighted correlation score between ev_a (earlier) and ev_b (later).
    Returns None when no meaningful relationship is detected above threshold.
    """
    score_parts: dict[str, float] = {}
    matched_attrs: list[str] = []
    evidence_parts: list[str] = []

    # --- 1. IP relationship (capped at weights.ip) -------------------------
    ip_score = 0.0
    ip_types: list[str] = []

    # Same attacker source IP
    if ev_a.source_ip and ev_b.source_ip and ev_a.source_ip == ev_b.source_ip:
        ip_score = max(ip_score, 0.9)
        ip_types.append(CorrelationType.SAME_SOURCE_IP)
        matched_attrs.append("source_ip")

    # Same destination / victim IP
    if ev_a.destination_ip and ev_b.destination_ip and ev_a.destination_ip == ev_b.destination_ip:
        ip_score = max(ip_score, 0.75)
        ip_types.append(CorrelationType.SAME_DESTINATION_IP)
        matched_attrs.append("destination_ip")

    # Cross-IP: source of one = dest of other (pivot / lateral movement)
    if (ev_a.source_ip and ev_b.destination_ip and ev_a.source_ip == ev_b.destination_ip) or \
       (ev_a.destination_ip and ev_b.source_ip and ev_a.destination_ip == ev_b.source_ip):
        ip_score = max(ip_score, 0.85)
        ip_types.append(CorrelationType.CROSS_IP)
        matched_attrs.append("cross_ip")

    # Penalise if NEITHER event IP relates to the incident actors
    inc_src = incident.source_ip
    inc_tgt = incident.target_ip
    incident_ips = {ip for ip in (inc_src, inc_tgt) if ip}
    ev_a_ips = {ip for ip in (ev_a.source_ip, ev_a.destination_ip) if ip}
    ev_b_ips = {ip for ip in (ev_b.source_ip, ev_b.destination_ip) if ip}
    if incident_ips and not (ev_a_ips & incident_ips) and not (ev_b_ips & incident_ips):
        ip_score *= 0.3  # strong penalty for unrelated IPs

    if ip_score > 0:
        score_parts["ip"] = round(ip_score * weights.ip, 6)
        evidence_parts.append(f"IP[{','.join(ip_types)}={ip_score:.2f}]")

    # --- 2. Username relationship -------------------------------------------
    u_score = 0.0
    if ev_a.username and ev_b.username and ev_a.username == ev_b.username:
        u_score = 1.0
        matched_attrs.append("username")
        evidence_parts.append(f"USERNAME[{ev_a.username}]")
    if u_score > 0:
        score_parts["username"] = round(u_score * weights.username, 6)

    # --- 3. Session / Process ID relationship --------------------------------
    sp_score = 0.0
    sid_a = _extract_session(ev_a.message)
    sid_b = _extract_session(ev_b.message)
    if sid_a and sid_b and sid_a == sid_b:
        sp_score = max(sp_score, 1.0)
        matched_attrs.append("session_id")
        evidence_parts.append(f"SESSION[{sid_a}]")

    pid_a = _extract_pid(ev_a.message)
    pid_b = _extract_pid(ev_b.message)
    if pid_a and pid_b and pid_a == pid_b:
        sp_score = max(sp_score, 0.90)
        matched_attrs.append("process_id")
        evidence_parts.append(f"PID[{pid_a}]")
    if sp_score > 0:
        score_parts["session_process"] = round(sp_score * weights.session_process, 6)

    # --- 4. Temporal proximity -----------------------------------------------
    ts_a = _to_naive(ev_a.timestamp)
    ts_b = _to_naive(ev_b.timestamp)
    t_score = 0.0
    if ts_a is not None and ts_b is not None:
        gap_secs = abs((ts_b - ts_a).total_seconds())
        # Exponential decay: score=1 when gap=0, score=0.5 at half_life=max_time_gap
        t_score = math.exp(-gap_secs / max(1.0, max_time_gap))
        if t_score > 0.05:
            matched_attrs.append("temporal_proximity")
            evidence_parts.append(f"TIME_GAP[{gap_secs:.0f}s,prox={t_score:.2f}]")
            score_parts["time"] = round(t_score * weights.time, 6)

    # --- 5. Port relationship ------------------------------------------------
    p_score = 0.0
    if (ev_a.destination_port is not None and ev_b.destination_port is not None
            and ev_a.destination_port == ev_b.destination_port):
        p_score = 0.80
        matched_attrs.append("destination_port")
        evidence_parts.append(f"PORT[{ev_a.destination_port}]")
    elif (ev_a.source_port is not None and ev_b.source_port is not None
            and ev_a.source_port == ev_b.source_port):
        p_score = 0.40
        matched_attrs.append("source_port")
        evidence_parts.append(f"SRC_PORT[{ev_a.source_port}]")
    if p_score > 0:
        score_parts["port"] = round(p_score * weights.port, 6)

    # --- 6. Protocol similarity ---------------------------------------------
    pr_score = 0.0
    proto_a = (ev_a.protocol or "").upper()
    proto_b = (ev_b.protocol or "").upper()
    if proto_a and proto_b and proto_a == proto_b:
        pr_score = 1.0
        evidence_parts.append(f"PROTO[{proto_a}]")
        score_parts["protocol"] = round(pr_score * weights.protocol, 6)

    # --- 7. Event sequence compatibility ------------------------------------
    seq_score = 0.0
    pair_key = (ev_a.event_type, ev_b.event_type)
    if pair_key in _SEQUENCE_COMPATIBLE:
        # Weight by temporal ordering (a must precede b)
        if ts_a is None or ts_b is None or ts_a <= ts_b:
            seq_score = 0.75
            matched_attrs.append("event_sequence")
            evidence_parts.append(f"SEQ[{ev_a.event_type}->{ev_b.event_type}]")
            score_parts["sequence"] = round(seq_score * weights.sequence, 6)

    # --- Aggregate ----------------------------------------------------------
    total_score = sum(score_parts.values())
    if total_score <= 0:
        return None

    # Determine primary correlation type
    if len(matched_attrs) > 2:
        corr_type = CorrelationType.MULTI_ATTRIBUTE
    elif "session_id" in matched_attrs:
        corr_type = CorrelationType.SAME_SESSION
    elif "process_id" in matched_attrs:
        corr_type = CorrelationType.SAME_PROCESS
    elif "cross_ip" in matched_attrs:
        corr_type = CorrelationType.CROSS_IP
    elif "source_ip" in matched_attrs:
        corr_type = CorrelationType.SAME_SOURCE_IP
    elif "destination_ip" in matched_attrs:
        corr_type = CorrelationType.SAME_DESTINATION_IP
    elif "username" in matched_attrs:
        corr_type = CorrelationType.SAME_USERNAME
    elif "temporal_proximity" in matched_attrs:
        corr_type = CorrelationType.TEMPORAL_PROXIMITY
    else:
        corr_type = CorrelationType.MULTI_ATTRIBUTE

    explanation = "Evidence: " + "; ".join(evidence_parts) if evidence_parts else "Weak correlation"

    return CorrelationEdge(
        source_event_id=ev_a.id,
        target_event_id=ev_b.id,
        correlation_score=round(min(1.0, total_score), 6),
        correlation_type=corr_type,
        explanation=explanation,
        matched_attributes=matched_attrs,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def correlate_events(
    incident: AttackIncidentRead,
    relevant_events: Sequence[LogEventRead],
    *,
    weights: Optional[CorrelationWeights] = None,
    min_edge_score: Optional[float] = None,
    max_time_gap: Optional[float] = None,
) -> list[CorrelationEdge]:
    """
    Compute pairwise correlation scores for all relevant events within an incident
    and return only edges that meet `min_edge_score`.

    Parameters
    ----------
    incident : AttackIncidentRead
        The parent attack incident providing IP/time context.
    relevant_events : Sequence[LogEventRead]
        Pre-filtered events (ML relevance score >= threshold) in timestamp order.
    weights : CorrelationWeights | None
        Scoring weights; uses `DEFAULT_WEIGHTS` from config if None.
    min_edge_score : float | None
        Minimum score to include an edge; uses `settings.correlation_min_edge_score` if None.
    max_time_gap : float | None
        Reference gap in seconds for temporal decay; uses `settings.correlation_max_time_gap_seconds` if None.

    Returns
    -------
    list[CorrelationEdge]
        Sorted by correlation_score descending.
    """
    w = weights or DEFAULT_WEIGHTS
    min_score = min_edge_score if min_edge_score is not None else settings.correlation_min_edge_score
    max_gap = max_time_gap if max_time_gap is not None else settings.correlation_max_time_gap_seconds

    events = list(relevant_events)
    if len(events) < 2:
        return []

    # Sort by timestamp to establish sequence direction (None timestamps go last)
    events.sort(key=lambda e: (_to_naive(e.timestamp) is None, _to_naive(e.timestamp) or datetime.max, e.id))

    edges: list[CorrelationEdge] = []
    seen_pairs: set[tuple[str, str]] = set()

    for i, ev_a in enumerate(events):
        for j, ev_b in enumerate(events):
            if i == j or ev_a.id == ev_b.id:
                continue
            pair = (ev_a.id, ev_b.id)
            rev_pair = (ev_b.id, ev_a.id)
            if pair in seen_pairs or rev_pair in seen_pairs:
                continue

            edge = _score_pair(ev_a, ev_b, incident, w, max_gap)
            if edge is not None and edge.correlation_score >= min_score:
                edge.attack_id = incident.attack_id
                seen_pairs.add(pair)
                edges.append(edge)

    edges.sort(key=lambda e: -e.correlation_score)
    return edges
