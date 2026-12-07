"""
timeline/reconstructor.py — Chronological attack timeline reconstruction & chain analysis.

Orders relevant events chronologically for a specific AttackIncident, normalizes
timezones without fabricating missing timestamps, preserves concurrent correlation
branches, identifies evidence-supported attack stages with confidence and
rationales, and emits structured timeline JSON ready for DB persistence and UI display.
"""

from __future__ import annotations

import re
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

import networkx as nx
from sqlalchemy.orm import Session

from backend.schemas.schemas import AttackIncidentRead, LogEventRead
from config import EventType, settings
from correlation.correlator import CorrelationEdge
from database import crud


class AttackStage:
    RECONNAISSANCE = "RECONNAISSANCE"
    CREDENTIAL_ACCESS = "CREDENTIAL_ACCESS"
    INITIAL_ACCESS = "INITIAL_ACCESS"
    EXECUTION = "EXECUTION"
    PRIVILEGE_ESCALATION = "PRIVILEGE_ESCALATION"
    PERSISTENCE = "PERSISTENCE"
    LATERAL_MOVEMENT = "LATERAL_MOVEMENT"
    COLLECTION = "COLLECTION"
    DISCOVERY = COLLECTION  # backward-compatible alias
    EXFILTRATION = "EXFILTRATION"
    IMPACT = "IMPACT"
    UNCLASSIFIED = "UNCLASSIFIED"
    OTHER = UNCLASSIFIED  # backward-compatible alias


_STAGE_ORDER: dict[str, int] = {
    AttackStage.RECONNAISSANCE: 1,
    AttackStage.CREDENTIAL_ACCESS: 2,
    AttackStage.INITIAL_ACCESS: 3,
    AttackStage.EXECUTION: 4,
    AttackStage.PRIVILEGE_ESCALATION: 5,
    AttackStage.PERSISTENCE: 6,
    AttackStage.LATERAL_MOVEMENT: 7,
    AttackStage.COLLECTION: 8,
    AttackStage.EXFILTRATION: 9,
    AttackStage.IMPACT: 10,
    AttackStage.UNCLASSIFIED: 11,
}

_STAGE_TO_MITRE_TACTIC: dict[str, str] = {
    AttackStage.RECONNAISSANCE: "TA0043 Reconnaissance",
    AttackStage.CREDENTIAL_ACCESS: "TA0006 Credential Access",
    AttackStage.INITIAL_ACCESS: "TA0001 Initial Access",
    AttackStage.EXECUTION: "TA0002 Execution",
    AttackStage.PRIVILEGE_ESCALATION: "TA0004 Privilege Escalation",
    AttackStage.PERSISTENCE: "TA0003 Persistence",
    AttackStage.LATERAL_MOVEMENT: "TA0008 Lateral Movement",
    AttackStage.COLLECTION: "TA0009 Collection",
    AttackStage.EXFILTRATION: "TA0010 Exfiltration",
    AttackStage.IMPACT: "TA0040 Impact",
    AttackStage.UNCLASSIFIED: "TA0000 Unclassified",
}

_RE_IMPACT = re.compile(
    r"(?:\brm\s+-rf\b|\bdrop\s+table\b|\btruncate\s+table\b|\bshutdown\b|\breboot\b|\bkill\s+-9\b|\bdd\s+if=|\bsystemctl\s+stop\b)",
    re.IGNORECASE,
)
_RE_PERSISTENCE = re.compile(
    r"(?:\bcrontab\b|/etc/cron|authorized_keys|\bsystemctl\s+enable\b|\buseradd\b|\badduser\b|\.bashrc|\.profile|\bssh-keygen\b)",
    re.IGNORECASE,
)
_RE_PRIV_ESC = re.compile(
    r"(?:\bsudo\b|\bsu\s+|\bvisudo\b|\bpkexec\b|\bchmod\s+[+0-7]*s|\busermod\b|(?<!/)\bpasswd\b)",
    re.IGNORECASE,
)
_RE_EXEC = re.compile(
    r"(?:cmd\.exe|/bin/sh|/bin/bash|eval\(|exec\(|powershell|wget\s+http|curl\s+http|base64_decode)",
    re.IGNORECASE,
)
_RE_EXFIL = re.compile(
    r"\b(?:scp|sftp|rsync|ftp|exfil|curl\s+-F|curl\s+--upload-file)\b",
    re.IGNORECASE,
)
_RE_COLLECTION = re.compile(
    r"(?:/etc/passwd|/etc/shadow|\.sql\b|\.tar\.gz\b|\btar\s+-c|\bzip\s+-|\bmysqldump\b|\bpg_dump\b)",
    re.IGNORECASE,
)
_RE_RECON_MSG = re.compile(
    r"\b(?:nmap|masscan|nikto|sqlmap|gobuster|dirb|whoami|uname\s+-a|netstat)\b",
    re.IGNORECASE,
)
_SUSPICIOUS_WEB_PATTERNS: tuple[str, ...] = tuple(
    p.lower() for p in settings.web_attack_signatures
)

_STRING_TIMESTAMP_FORMATS: tuple[str, ...] = (
    "%Y-%m-%dT%H:%M:%S.%f%z",
    "%Y-%m-%dT%H:%M:%S%z",
    "%Y-%m-%dT%H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f%z",
    "%Y-%m-%d %H:%M:%S%z",
    "%Y-%m-%d %H:%M:%S",
    "%d/%b/%Y:%H:%M:%S %z",
    "%d/%b/%Y:%H:%M:%S",
    "%Y/%m/%d %H:%M:%S",
)


@dataclass
class TimelineEntry:
    """Single chronological step in a reconstructed attack timeline."""

    attack_id: str
    event_id: str
    sequence_order: int
    timestamp: Optional[datetime]
    stage: str
    mitre_tactic: str
    relevance_score: Optional[float]
    description: str
    event_type: str
    timeline_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    stage_confidence: float = 0.5
    evidence_explanation: str = ""
    timing_status: str = "RELIABLE"  # RELIABLE | TIMEZONE_NORMALIZED | DUPLICATE_TIMESTAMP | MISSING_TIMESTAMP
    ordering_uncertain: bool = False
    branch_id: str = "isolated"
    source_ip: Optional[str] = None
    destination_ip: Optional[str] = None
    username: Optional[str] = None
    severity: str = "INFO"
    log_source: str = "UNKNOWN"
    connected_to: list[str] = field(default_factory=list)
    parent_event_ids: list[str] = field(default_factory=list)

    @property
    def sequence_number(self) -> int:
        return self.sequence_order

    @property
    def attack_stage(self) -> str:
        return self.stage

    @property
    def event_description(self) -> str:
        return self.description

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        ts_iso = self.timestamp.isoformat() if self.timestamp else None
        d["timestamp"] = ts_iso
        # Expose both Prompt 5 canonical keys and backward-compatible keys
        d["timeline_id"] = self.timeline_id
        d["sequence_number"] = self.sequence_order
        d["attack_stage"] = self.stage
        d["event_description"] = self.description
        return d


def normalize_timestamp(ts: Any) -> tuple[Optional[datetime], bool]:
    """
    Normalize a datetime or string timestamp to UTC-naive `datetime`.

    Returns `(normalized_datetime, was_timezone_converted)`.
    Never fabricates a timestamp when input is None or unparseable.
    """
    if ts is None:
        return None, False

    if isinstance(ts, datetime):
        if ts.tzinfo is not None:
            utc_dt = ts.astimezone(timezone.utc).replace(tzinfo=None)
            return utc_dt, ts.utcoffset().total_seconds() != 0 if ts.utcoffset() else False
        return ts, False

    if isinstance(ts, str):
        raw = ts.strip()
        if not raw:
            return None, False
        # Handle trailing 'Z'
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(raw)
            if parsed.tzinfo is not None:
                utc_dt = parsed.astimezone(timezone.utc).replace(tzinfo=None)
                return utc_dt, parsed.utcoffset().total_seconds() != 0 if parsed.utcoffset() else False
            return parsed, False
        except ValueError:
            pass
        for fmt in _STRING_TIMESTAMP_FORMATS:
            try:
                parsed = datetime.strptime(raw, fmt)
                if parsed.tzinfo is not None:
                    utc_dt = parsed.astimezone(timezone.utc).replace(tzinfo=None)
                    return utc_dt, parsed.utcoffset().total_seconds() != 0 if parsed.utcoffset() else False
                return parsed, False
            except ValueError:
                continue
    return None, False


def classify_attack_stage_detailed(
    incident: AttackIncidentRead,
    event: LogEventRead,
) -> tuple[str, str, float, str]:
    """
    Map an observable LogEvent within `incident` context to:
      `(stage, mitre_tactic, stage_confidence, evidence_explanation)`.

    Only assigns stages explicitly supported by observable fields/indicators.
    """
    msg = event.message or ""
    msg_lower = msg.lower()
    ev_type = event.event_type or EventType.UNKNOWN

    if _RE_IMPACT.search(msg):
        stage = AttackStage.IMPACT
        conf = 0.85
        rationale = f"Destructive or service-disrupting command/action observed in {event.log_source} log message."
    elif _RE_EXFIL.search(msg):
        stage = AttackStage.EXFILTRATION
        conf = 0.82
        rationale = "Data transfer utility or outbound file transfer indicator observed in log message."
    elif _RE_PERSISTENCE.search(msg):
        stage = AttackStage.PERSISTENCE
        conf = 0.84
        rationale = "Account creation, cron scheduling, SSH key, or startup persistence indicator observed."
    elif _RE_PRIV_ESC.search(msg):
        stage = AttackStage.PRIVILEGE_ESCALATION
        conf = 0.86
        rationale = "Privileged command execution indicator (sudo/su/usermod/visudo) observed."
    elif _RE_EXEC.search(msg):
        stage = AttackStage.EXECUTION
        conf = 0.83
        rationale = "Shell or script execution payload indicator observed in log message."
    elif _RE_COLLECTION.search(msg) or ev_type == EventType.FILE_ACCESS:
        stage = AttackStage.COLLECTION
        conf = 0.80
        rationale = "Sensitive file access or data archiving indicator observed."
    elif (
        incident.target_ip
        and event.source_ip == incident.target_ip
        and event.destination_ip not in (None, incident.source_ip, incident.target_ip)
        and ev_type in (EventType.CONNECTION, EventType.LOGIN_SUCCESS, EventType.LOGIN_FAILED)
    ):
        stage = AttackStage.LATERAL_MOVEMENT
        conf = 0.78
        rationale = (
            f"Compromised/target host {event.source_ip} initiated {ev_type} toward internal peer {event.destination_ip}."
        )
    elif ev_type == EventType.PORT_ACCESS or _RE_RECON_MSG.search(msg):
        stage = AttackStage.RECONNAISSANCE
        conf = 0.85
        rationale = f"Port probing or scanning activity observed ({ev_type} from {event.source_ip or 'unknown source'})."
    elif ev_type == EventType.CONNECTION:
        inc_start, _ = normalize_timestamp(incident.start_time)
        ev_ts, _ = normalize_timestamp(event.timestamp)
        if incident.attack_type == "PORT_SCAN":
            stage = AttackStage.RECONNAISSANCE
            conf = 0.80
            rationale = "Firewall connection observed during port scan activity."
        elif inc_start is not None and ev_ts is not None and ev_ts < inc_start:
            stage = AttackStage.RECONNAISSANCE
            conf = 0.70
            rationale = "Network connection preceded detected attack window."
        else:
            stage = AttackStage.INITIAL_ACCESS
            conf = 0.60
            rationale = "Network connection aligned with incident window; treated as potential access traffic."
    elif ev_type == EventType.LOGIN_FAILED:
        stage = AttackStage.CREDENTIAL_ACCESS
        conf = 0.90
        rationale = (
            f"Failed authentication attempt for user '{event.username or 'unknown'}' "
            "from source IP; no successful compromise established by this event alone."
        )
    elif ev_type == EventType.LOGIN_SUCCESS:
        stage = AttackStage.INITIAL_ACCESS
        conf = 0.92
        rationale = (
            f"Confirmed successful login for user '{event.username or 'unknown'}' "
            f"from {event.source_ip or 'unknown source'}."
        )
    elif ev_type in (EventType.HTTP_REQUEST, EventType.HTTP_ERROR):
        if any(pat in msg_lower for pat in _SUSPICIOUS_WEB_PATTERNS):
            stage = AttackStage.INITIAL_ACCESS
            conf = 0.82
            rationale = "Suspicious web exploit/payload signature detected in HTTP request."
        elif ev_type == EventType.HTTP_ERROR:
            stage = AttackStage.RECONNAISSANCE
            conf = 0.65
            rationale = "HTTP error response (probing/4xx-5xx scanning behavior)."
        else:
            stage = AttackStage.UNCLASSIFIED
            conf = 0.35
            rationale = "Standard HTTP request without explicit attack stage indicator."
    else:
        stage = AttackStage.UNCLASSIFIED
        conf = 0.25
        rationale = "Insufficient structured indicators to assign a specific attack stage."

    return stage, _STAGE_TO_MITRE_TACTIC[stage], conf, rationale


def classify_attack_stage(
    incident: AttackIncidentRead,
    event: LogEventRead,
) -> tuple[str, str]:
    """Backward-compatible wrapper returning `(stage, mitre_tactic)`."""
    stage, tactic, _, _ = classify_attack_stage_detailed(incident, event)
    return stage, tactic


def _build_factual_description(
    event: LogEventRead,
    stage: str,
    outgoing_links: Sequence[CorrelationEdge],
) -> str:
    """Construct a factual step description using only observed event and edge fields."""
    src = event.source_ip or "unknown source"
    dst = (
        f"{event.destination_ip}:{event.destination_port}"
        if event.destination_ip and event.destination_port
        else (
            event.destination_ip
            or (f"port {event.destination_port}" if event.destination_port else "unspecified target")
        )
    )
    user_part = f" (user '{event.username}')" if event.username else ""
    proto_part = f" via {event.protocol}" if event.protocol else ""
    base = f"[{stage}] {event.event_type}{user_part}: {src} -> {dst}{proto_part} [{event.log_source}/{event.severity}]"

    if outgoing_links:
        link_types = sorted({e.correlation_type for e in outgoing_links})
        base += f" | Correlated to {len(outgoing_links)} follow-up event(s) ({', '.join(link_types)})"
    return base


def _compute_branch_assignments(
    unique_events: dict[str, LogEventRead],
    edges: Sequence[CorrelationEdge],
    norm_ts_map: dict[str, Optional[datetime]],
) -> tuple[dict[str, str], dict[str, int]]:
    """
    Identify connected correlation chains without forcing unrelated events together.

    Returns:
      - `branch_by_event`: `{event_id -> "chain-1" | ... | "isolated"}`
      - `topo_rank`: topological precedence index inside directed correlation chains
    """
    G = nx.DiGraph()
    for eid in unique_events:
        G.add_node(eid)
    for edge in edges:
        if edge.source_event_id in unique_events and edge.target_event_id in unique_events:
            if edge.source_event_id != edge.target_event_id:
                G.add_edge(edge.source_event_id, edge.target_event_id)

    components = list(nx.weakly_connected_components(G))
    multi_components = [comp for comp in components if len(comp) > 1]

    def _comp_sort_key(comp: set[str]) -> tuple[int, datetime, str]:
        valid_times = [norm_ts_map[eid] for eid in comp if norm_ts_map.get(eid) is not None]
        return (
            0 if valid_times else 1,
            min(valid_times) if valid_times else datetime.max,
            min(comp),
        )

    multi_components.sort(key=_comp_sort_key)

    branch_by_event: dict[str, str] = {eid: "isolated" for eid in unique_events}
    for idx, comp in enumerate(multi_components, start=1):
        label = f"chain-{idx}"
        for eid in comp:
            branch_by_event[eid] = label

    # Compute deterministic topological rank on the correlation DAG (break cycles cleanly)
    topo_rank: dict[str, int] = {}
    if G.number_of_edges() > 0:
        dag = G.copy()
        while not nx.is_directed_acyclic_graph(dag):
            try:
                cycle = nx.find_cycle(dag)
                dag.remove_edge(*cycle[-1])
            except nx.NetworkXNoCycle:
                break
        for rank, eid in enumerate(nx.lexicographical_topological_sort(dag)):
            topo_rank[eid] = rank
    else:
        for rank, eid in enumerate(sorted(unique_events)):
            topo_rank[eid] = rank

    return branch_by_event, topo_rank


def reconstruct_timeline(
    incident: AttackIncidentRead,
    relevant_events: Sequence[LogEventRead],
    correlation_edges: Optional[Sequence[CorrelationEdge]] = None,
    relevance_scores: Optional[dict[str, float]] = None,
) -> list[TimelineEntry]:
    """
    Reconstruct an ordered chronological attack timeline for `incident` from
    relevant LogEvents and optional correlation edges.

    - Deduplicates repeated `event.id` entries.
    - Normalizes timezone-aware timestamps to UTC-naive without fabricating missing ones.
    - Flags duplicate and missing timestamps (`timing_status`, `ordering_uncertain`).
    - Preserves concurrent branches via `branch_id` while breaking same-timestamp ties
      using directed correlation precedence, stage order, and `event_id`.
    """
    if not relevant_events:
        return []

    scores = relevance_scores or {}
    edges = list(correlation_edges or [])

    unique_events: dict[str, LogEventRead] = {}
    for ev in relevant_events:
        if ev.id not in unique_events:
            unique_events[ev.id] = ev

    outgoing_by_src: dict[str, list[CorrelationEdge]] = defaultdict(list)
    incoming_by_tgt: dict[str, list[str]] = defaultdict(list)
    for edge in edges:
        if edge.source_event_id in unique_events and edge.target_event_id in unique_events:
            outgoing_by_src[edge.source_event_id].append(edge)
            incoming_by_tgt[edge.target_event_id].append(edge.source_event_id)

    norm_ts_map: dict[str, Optional[datetime]] = {}
    tz_converted_map: dict[str, bool] = {}
    stage_info: dict[str, tuple[str, str, float, str]] = {}

    for eid, ev in unique_events.items():
        norm_dt, was_tz = normalize_timestamp(ev.timestamp)
        norm_ts_map[eid] = norm_dt
        tz_converted_map[eid] = was_tz
        stage_info[eid] = classify_attack_stage_detailed(incident, ev)

    ts_counts = Counter(dt for dt in norm_ts_map.values() if dt is not None)
    branch_by_event, topo_rank = _compute_branch_assignments(unique_events, edges, norm_ts_map)

    ordered_ids = sorted(
        unique_events.keys(),
        key=lambda eid: (
            1 if norm_ts_map[eid] is None else 0,
            norm_ts_map[eid] if norm_ts_map[eid] is not None else datetime.max,
            topo_rank.get(eid, 0),
            _STAGE_ORDER.get(stage_info[eid][0], 99),
            eid,
        ),
    )

    entries: list[TimelineEntry] = []
    for seq_idx, eid in enumerate(ordered_ids, start=1):
        ev = unique_events[eid]
        stage, tactic, stage_conf, rationale = stage_info[eid]
        norm_dt = norm_ts_map[eid]
        was_tz = tz_converted_map[eid]
        out_edges = outgoing_by_src.get(eid, [])
        parent_ids = incoming_by_tgt.get(eid, [])
        branch_id = branch_by_event.get(eid, "isolated")

        if norm_dt is None:
            timing_status = "MISSING_TIMESTAMP"
            uncertain = True
        elif ts_counts[norm_dt] > 1:
            timing_status = "DUPLICATE_TIMESTAMP"
            # Uncertain unless direct correlation edges disambiguate inside same chain
            uncertain = not (out_edges or parent_ids)
        elif was_tz:
            timing_status = "TIMEZONE_NORMALIZED"
            uncertain = False
        else:
            timing_status = "RELIABLE"
            uncertain = False

        desc = _build_factual_description(ev, stage, out_edges)
        full_rationale = rationale
        if parent_ids or out_edges:
            edge_exps = sorted({e.explanation for e in out_edges if e.explanation})
            if edge_exps:
                full_rationale += f" Correlation evidence: {'; '.join(edge_exps[:2])}."
        if timing_status == "MISSING_TIMESTAMP":
            full_rationale += " Warning: timestamp missing in source log; chronological position is approximate."
        elif timing_status == "DUPLICATE_TIMESTAMP":
            full_rationale += " Note: shares identical timestamp with another event."

        entries.append(
            TimelineEntry(
                timeline_id=str(uuid.uuid4()),
                attack_id=incident.attack_id,
                event_id=eid,
                sequence_order=seq_idx,
                timestamp=norm_dt,
                stage=stage,
                mitre_tactic=tactic,
                stage_confidence=round(float(stage_conf), 4),
                relevance_score=scores.get(eid),
                description=desc,
                evidence_explanation=full_rationale,
                timing_status=timing_status,
                ordering_uncertain=uncertain,
                branch_id=branch_id,
                event_type=ev.event_type,
                source_ip=ev.source_ip,
                destination_ip=ev.destination_ip,
                username=ev.username,
                severity=ev.severity,
                log_source=ev.log_source,
                connected_to=[e.target_event_id for e in out_edges],
                parent_event_ids=parent_ids,
            )
        )

    return entries


def timeline_to_summary_stats(entries: Sequence[TimelineEntry]) -> dict[str, Any]:
    """Compute factual summary metrics over reconstructed TimelineEntry objects."""
    if not entries:
        return {
            "total_events": 0,
            "stage_counts": {},
            "stage_sequence": [],
            "start_time": None,
            "end_time": None,
            "duration_seconds": 0.0,
            "missing_timestamp_count": 0,
            "uncertain_ordering_count": 0,
            "branch_count": 0,
        }

    stage_counts = dict(Counter(e.stage for e in entries))
    stage_sequence: list[str] = []
    for e in entries:
        if not stage_sequence or stage_sequence[-1] != e.stage:
            stage_sequence.append(e.stage)

    valid_ts = [e.timestamp for e in entries if e.timestamp is not None]
    start_ts = min(valid_ts) if valid_ts else None
    end_ts = max(valid_ts) if valid_ts else None
    duration = (end_ts - start_ts).total_seconds() if (start_ts and end_ts) else 0.0
    chains = {e.branch_id for e in entries if e.branch_id and e.branch_id != "isolated"}

    return {
        "total_events": len(entries),
        "stage_counts": stage_counts,
        "stage_sequence": stage_sequence,
        "start_time": start_ts.isoformat() if start_ts else None,
        "end_time": end_ts.isoformat() if end_ts else None,
        "duration_seconds": round(float(duration), 3),
        "missing_timestamp_count": sum(1 for e in entries if e.timestamp is None),
        "uncertain_ordering_count": sum(1 for e in entries if e.ordering_uncertain),
        "branch_count": len(chains),
    }


def build_timeline_output(
    incident: AttackIncidentRead,
    relevant_events: Sequence[LogEventRead],
    correlation_edges: Optional[Sequence[CorrelationEdge]] = None,
    relevance_scores: Optional[dict[str, float]] = None,
) -> dict[str, Any]:
    """
    Reconstruct timeline and return Prompt 5 structured timeline JSON payload:
      - incident_id / attack_id
      - timeline
      - total_relevant_events
      - detected_stages
      - timeline_confidence
      - unresolved_events
      - attack_chains
      - timeline_stats
    """
    entries = reconstruct_timeline(
        incident,
        relevant_events,
        correlation_edges=correlation_edges,
        relevance_scores=relevance_scores,
    )
    stats = timeline_to_summary_stats(entries)

    if not entries:
        return {
            "incident_id": incident.attack_id,
            "attack_id": incident.attack_id,
            "timeline": [],
            "total_relevant_events": 0,
            "detected_stages": [],
            "timeline_confidence": 0.0,
            "unresolved_events": [],
            "attack_chains": [],
            "timeline_stats": stats,
        }

    detected_stages = stats["stage_sequence"]
    avg_stage_conf = sum(e.stage_confidence for e in entries) / len(entries)
    reliable_ratio = sum(1 for e in entries if e.timestamp is not None) / len(entries)
    certain_ratio = sum(1 for e in entries if not e.ordering_uncertain) / len(entries)
    timeline_confidence = round(
        0.45 * avg_stage_conf + 0.35 * reliable_ratio + 0.20 * certain_ratio,
        4,
    )

    unresolved_events: list[dict[str, Any]] = []
    for e in entries:
        if e.timestamp is None or e.ordering_uncertain or e.stage == AttackStage.UNCLASSIFIED:
            reasons: list[str] = []
            if e.timestamp is None:
                reasons.append("missing_timestamp")
            if e.ordering_uncertain:
                reasons.append("uncertain_ordering")
            if e.stage == AttackStage.UNCLASSIFIED:
                reasons.append("unclassified_stage")
            unresolved_events.append({
                "event_id": e.event_id,
                "timeline_id": e.timeline_id,
                "timing_status": e.timing_status,
                "attack_stage": e.stage,
                "reasons": reasons,
            })

    # Group non-isolated chains into explicit branch summaries
    chains_map: dict[str, list[TimelineEntry]] = defaultdict(list)
    for e in entries:
        if e.branch_id != "isolated":
            chains_map[e.branch_id].append(e)

    attack_chains: list[dict[str, Any]] = []
    for branch_id in sorted(chains_map.keys()):
        b_entries = chains_map[branch_id]
        b_times = [e.timestamp for e in b_entries if e.timestamp is not None]
        b_stages: list[str] = []
        for e in b_entries:
            if not b_stages or b_stages[-1] != e.stage:
                b_stages.append(e.stage)
        attack_chains.append({
            "branch_id": branch_id,
            "event_ids": [e.event_id for e in b_entries],
            "sequence_numbers": [e.sequence_order for e in b_entries],
            "stage_sequence": b_stages,
            "start_time": min(b_times).isoformat() if b_times else None,
            "end_time": max(b_times).isoformat() if b_times else None,
        })

    return {
        "incident_id": incident.attack_id,
        "attack_id": incident.attack_id,
        "timeline": [e.to_dict() for e in entries],
        "total_relevant_events": len(entries),
        "detected_stages": detected_stages,
        "timeline_confidence": timeline_confidence,
        "unresolved_events": unresolved_events,
        "attack_chains": attack_chains,
        "timeline_stats": stats,
    }


def reconstruct_and_store_timeline(
    db: Session,
    attack_id: str,
    *,
    relevance_threshold: Optional[float] = None,
) -> dict[str, Any]:
    """
    Standalone DB-backed timeline reconstruction entry point for an AttackIncident:
      1. Reads persisted EventRelevance and EventCorrelation rows for `attack_id`.
      2. Resolves original LogEvent records.
      3. Reconstructs chronological timeline + concurrent chains.
      4. Replaces persisted AttackTimeline rows cleanly (idempotent regeneration).
    """
    incident = crud.get_attack_incident(db, attack_id)
    if incident is None:
        raise ValueError(f"AttackIncident '{attack_id}' not found.")

    rel_rows = crud.get_event_relevance_for_attack(db, attack_id)
    corr_rows = crud.get_event_correlations_for_attack(db, attack_id)

    threshold = (
        relevance_threshold
        if relevance_threshold is not None
        else settings.correlation_relevance_threshold
    )

    scores_by_id: dict[str, float] = {}
    relevant_ids: set[str] = set()
    for r in rel_rows:
        if r.relevance_score is not None:
            scores_by_id[r.event_id] = float(r.relevance_score)
            if r.relevance_score >= threshold:
                relevant_ids.add(r.event_id)
        elif r.relevance_tier == "UNAVAILABLE":
            relevant_ids.add(r.event_id)

    for c in corr_rows:
        relevant_ids.add(c.source_event_id)
        relevant_ids.add(c.target_event_id)

    event_map = crud.get_log_events_by_ids(db, relevant_ids)
    relevant_events = [event_map[eid] for eid in sorted(relevant_ids) if eid in event_map]
    edges = [
        CorrelationEdge(
            correlation_id=c.correlation_id,
            source_event_id=c.source_event_id,
            target_event_id=c.target_event_id,
            correlation_score=float(c.correlation_score),
            correlation_type=c.correlation_type,
            explanation=c.explanation or "",
        )
        for c in corr_rows
    ]

    output = build_timeline_output(
        incident,
        relevant_events,
        correlation_edges=edges,
        relevance_scores=scores_by_id,
    )

    crud.upsert_attack_timeline(
        db,
        attack_id,
        [
            {
                "timeline_id": item["timeline_id"],
                "event_id": item["event_id"],
                "sequence_order": item["sequence_number"],
                "timestamp": datetime.fromisoformat(item["timestamp"]) if item["timestamp"] else None,
                "stage": item["attack_stage"],
                "mitre_tactic": item["mitre_tactic"],
                "stage_confidence": item["stage_confidence"],
                "relevance_score": item["relevance_score"],
                "description": item["event_description"],
                "evidence_explanation": item["evidence_explanation"],
                "timing_status": item["timing_status"],
                "ordering_uncertain": item["ordering_uncertain"],
                "branch_id": item["branch_id"],
            }
            for item in output["timeline"]
        ],
    )
    return output
