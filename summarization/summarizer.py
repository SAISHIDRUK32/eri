"""
summarization/summarizer.py — Evidence-grounded post-attack incident summary generator.

Produces a structured, factual incident report using strictly stored evidence from:
  - AttackIncident
  - Relevant LogEvent records
  - EventCorrelation records
  - AttackTimeline records
  - SHAP explanations (distinguished from proof of malice)

Works 100% deterministically without any external AI API key. Supports an optional
configurable LLM enhancement hook that sanitizes log text, redacts credentials,
treats log content as untrusted data, and validates outputs against stored evidence.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Callable, Optional, Sequence

from backend.schemas.schemas import AttackIncidentRead, LogEventRead
from config import EventType, settings
from correlation.correlator import CorrelationEdge
from timeline.reconstructor import AttackStage, TimelineEntry, timeline_to_summary_stats

NOT_ESTABLISHED = "Not established from the available logs."

_RE_SECRET = re.compile(
    r"(?i)\b(password|passwd|pwd|token|secret|api[_-]?key|authorization)\s*(?:([=:]\s*(?:bearer\s+)?)|(\s+bearer\s+))([^\s,;\"']+)"
)
_RE_INJECTION = re.compile(
    r"(?i)(ignore\s+(?:all\s+)?previous\s+instructions|system\s*:|assistant\s*:|you\s+are\s+now|execute\s+command)"
)
_RE_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")

_IMPACT_STAGES: frozenset[str] = frozenset({
    AttackStage.INITIAL_ACCESS,
    AttackStage.EXECUTION,
    AttackStage.PRIVILEGE_ESCALATION,
    AttackStage.PERSISTENCE,
    AttackStage.LATERAL_MOVEMENT,
    AttackStage.COLLECTION,
    AttackStage.EXFILTRATION,
    AttackStage.IMPACT,
})


def sanitize_log_text(raw: Optional[str], max_len: int = 200) -> str:
    """
    Sanitize untrusted log message text before inclusion in summaries or prompts:
      - Strips control characters
      - Redacts potential credentials / tokens
      - Flags/neutralizes prompt-injection instruction patterns
      - Truncates to `max_len`
    """
    if not raw:
        return ""
    cleaned = re.sub(r"[\r\n\t\x00-\x1f\x7f]+", " ", str(raw)).strip()
    cleaned = _RE_SECRET.sub(lambda m: f"{m.group(1)}{m.group(2) or m.group(3)}[REDACTED]", cleaned)
    if _RE_INJECTION.search(cleaned):
        cleaned = _RE_INJECTION.sub("[UNTRUSTED_TEXT_REDACTED]", cleaned)
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3] + "..."
    return cleaned


def _sorted_unique(values: Sequence[Optional[str]]) -> list[str]:
    return sorted({v for v in values if v})


def _detect_uncertainties_and_contradictions(
    incident: AttackIncidentRead,
    relevant_events: Sequence[LogEventRead],
    timeline_entries: Sequence[TimelineEntry],
    tl_stats: dict[str, Any],
    model_status: Optional[dict[str, Any]],
) -> list[str]:
    """Identify missing evidence, timing uncertainties, and contradictory signals."""
    uncertainties: list[str] = []

    if not incident.source_ip and not any(ev.source_ip for ev in relevant_events):
        uncertainties.append("Attacker source IP is not established from the available logs.")
    if not incident.target_ip and not any(ev.destination_ip for ev in relevant_events):
        uncertainties.append("Target system IP/hostname is not established from the available logs.")
    if not any(ev.username for ev in relevant_events):
        uncertainties.append("Affected user account is not established from the available logs.")
    if incident.start_time is None or incident.end_time is None:
        if tl_stats["start_time"] is None or tl_stats["end_time"] is None:
            uncertainties.append("Exact attack start/end timestamps are missing from the available logs.")

    if not timeline_entries:
        uncertainties.append("Reconstructed attack timeline is unavailable or empty.")
    else:
        if tl_stats.get("missing_timestamp_count", 0) > 0:
            uncertainties.append(
                f"{tl_stats['missing_timestamp_count']} relevant event(s) lacked timestamps; ordering is approximate."
            )
        if tl_stats.get("uncertain_ordering_count", 0) > 0:
            uncertainties.append(
                f"{tl_stats['uncertain_ordering_count']} event(s) had duplicate or uncertain timestamp ordering."
            )

    if model_status and model_status.get("status") not in (None, "READY"):
        uncertainties.append(
            f"ML relevance model status was '{model_status.get('status')}'; relevance filtering used fallback behavior."
        )

    # Contradiction checks against stored incident metadata
    ev_dst_ips = {ev.destination_ip for ev in relevant_events if ev.destination_ip}
    if incident.target_ip and ev_dst_ips and incident.target_ip not in ev_dst_ips:
        uncertainties.append(
            f"Contradictory target evidence: incident target_ip ({incident.target_ip}) differs from "
            f"destination IP(s) in relevant logs ({', '.join(sorted(ev_dst_ips))})."
        )

    ev_src_ips = {ev.source_ip for ev in relevant_events if ev.source_ip}
    if incident.source_ip and ev_src_ips and incident.source_ip not in ev_src_ips:
        uncertainties.append(
            f"Contradictory source evidence: incident source_ip ({incident.source_ip}) does not appear "
            f"as source_ip in retrieved relevant events ({', '.join(sorted(ev_src_ips))})."
        )

    return uncertainties


def _assess_observed_impact(
    relevant_events: Sequence[LogEventRead],
    timeline_entries: Sequence[TimelineEntry],
) -> str:
    """
    Report ONLY impact/post-access activity explicitly supported by stored events.
    Returns `NOT_ESTABLISHED` when logs show only attempts/probes without confirmation.
    """
    event_types = {ev.event_type for ev in relevant_events}
    stages = {t.stage for t in timeline_entries}
    usernames = _sorted_unique([ev.username for ev in relevant_events if ev.event_type == EventType.LOGIN_SUCCESS])

    findings: list[str] = []
    if EventType.LOGIN_SUCCESS in event_types:
        user_str = f" for user(s): {', '.join(usernames)}" if usernames else ""
        findings.append(f"Confirmed successful authentication{user_str}")
    if AttackStage.EXECUTION in stages:
        findings.append("Command/script execution indicator observed")
    if AttackStage.PRIVILEGE_ESCALATION in stages:
        findings.append("Privileged command indicator observed")
    if AttackStage.PERSISTENCE in stages:
        findings.append("Persistence mechanism indicator observed")
    if AttackStage.LATERAL_MOVEMENT in stages:
        findings.append("Internal lateral connection from target host observed")
    if AttackStage.COLLECTION in stages:
        findings.append("Sensitive file access / collection indicator observed")
    if AttackStage.EXFILTRATION in stages:
        findings.append("Data transfer utility indicator observed")
    if AttackStage.IMPACT in stages:
        findings.append("Destructive or service-disruption indicator observed")

    if not findings:
        return NOT_ESTABLISHED
    return "; ".join(findings) + "."


def _build_recommended_actions(
    incident: AttackIncidentRead,
    relevant_events: Sequence[LogEventRead],
    timeline_entries: Sequence[TimelineEntry],
) -> list[str]:
    """Derive concrete defensive recommendations directly from observed evidence."""
    actions: list[str] = []
    event_types = {ev.event_type for ev in relevant_events}
    stages = {t.stage for t in timeline_entries}
    ports = sorted({ev.destination_port for ev in relevant_events if ev.destination_port is not None})
    usernames = _sorted_unique([ev.username for ev in relevant_events])

    if incident.source_ip:
        actions.append(
            f"Block or rate-limit traffic from source IP {incident.source_ip} at the perimeter firewall."
        )

    if EventType.LOGIN_SUCCESS in event_types and EventType.LOGIN_FAILED in event_types:
        user_note = f" for account(s): {', '.join(usernames)}" if usernames else ""
        actions.append(
            f"URGENT: Verify successful authentication following failed login attempts{user_note}; "
            "revoke active sessions and rotate credentials immediately."
        )
    elif incident.attack_type == "SSH_BRUTE_FORCE" or EventType.LOGIN_FAILED in event_types:
        actions.append(
            "Enforce key-based SSH authentication, disable root password login, and enable fail2ban/rate-limiting on SSH."
        )

    if AttackStage.PRIVILEGE_ESCALATION in stages:
        actions.append(
            "Audit sudoers rules, privileged command history, and host integrity on affected target host(s)."
        )

    if AttackStage.PERSISTENCE in stages:
        actions.append(
            "Inspect scheduled cron jobs, authorized_keys files, and newly created local accounts."
        )

    if AttackStage.EXECUTION in stages or incident.attack_type == "SUSPICIOUS_WEB_REQUEST":
        actions.append(
            "Inspect web server access logs and application endpoints for injection/traversal payloads; apply WAF rules and input sanitization."
        )

    if AttackStage.COLLECTION in stages or AttackStage.EXFILTRATION in stages:
        actions.append(
            "Review file access permissions on sensitive system paths and inspect outbound network transfer logs."
        )

    if AttackStage.LATERAL_MOVEMENT in stages:
        actions.append(
            "Isolate the affected internal host from peer subnets and inspect outbound internal connections."
        )

    if incident.attack_type == "PORT_SCAN" or AttackStage.RECONNAISSANCE in stages:
        port_note = f" (observed ports: {', '.join(str(p) for p in ports[:10])})" if ports else ""
        actions.append(
            f"Review firewall ingress rules and close unnecessary exposed ports{port_note}."
        )

    if not actions:
        actions.append(
            "Preserve raw log evidence for analyst review and monitor involved IPs for follow-up activity."
        )

    return actions


def _validate_ai_narrative(
    narrative: str,
    allowed_ips: set[str],
) -> bool:
    """
    Validate an optional AI-generated narrative against stored evidence:
      - Must be non-empty
      - Must not introduce IPv4 addresses absent from the stored evidence
    """
    if not narrative or not narrative.strip():
        return False
    mentioned_ips = set(_RE_IPV4.findall(narrative))
    if not mentioned_ips.issubset(allowed_ips):
        return False
    return True


def generate_incident_summary(
    incident: AttackIncidentRead,
    timeline_entries: Sequence[TimelineEntry],
    relevant_events: Sequence[LogEventRead],
    *,
    correlation_edges: Optional[Sequence[CorrelationEdge]] = None,
    shap_global_importance: Optional[Sequence[dict[str, Any]]] = None,
    relevance_scores: Optional[dict[str, float]] = None,
    candidate_count: Optional[int] = None,
    model_status: Optional[dict[str, Any]] = None,
    llm_enhancer: Optional[Callable[[dict[str, Any]], str]] = None,
) -> dict[str, Any]:
    """
    Build a structured, evidence-grounded post-attack incident summary covering
    all Prompt 6 fields and database attributes.

    Works fully deterministically by default (`generation_method="DETERMINISTIC_TEMPLATE"`).
    """
    edges = list(correlation_edges or [])
    shap_top = list(shap_global_importance or [])
    scores = relevance_scores or {}
    tl_stats = timeline_to_summary_stats(timeline_entries)

    src_ips = _sorted_unique([incident.source_ip, *[ev.source_ip for ev in relevant_events]])
    dst_ips = _sorted_unique([incident.target_ip, *[ev.destination_ip for ev in relevant_events]])
    usernames = _sorted_unique([ev.username for ev in relevant_events])
    dst_ports = sorted({ev.destination_port for ev in relevant_events if ev.destination_port is not None})
    log_sources = _sorted_unique([ev.log_source for ev in relevant_events])
    event_type_counts = dict(Counter(ev.event_type for ev in relevant_events))

    scored_vals = [scores[ev.id] for ev in relevant_events if ev.id in scores and scores[ev.id] is not None]
    avg_relevance = round(sum(scored_vals) / len(scored_vals), 4) if scored_vals else None
    max_relevance = round(max(scored_vals), 4) if scored_vals else None

    primary_source_ip = incident.source_ip or (src_ips[0] if src_ips else NOT_ESTABLISHED)
    target_system = incident.target_ip or (", ".join(dst_ips) if dst_ips else NOT_ESTABLISHED)
    affected_user = ", ".join(usernames) if usernames else NOT_ESTABLISHED

    start_val = (
        incident.start_time.isoformat()
        if incident.start_time
        else (tl_stats["start_time"] or NOT_ESTABLISHED)
    )
    end_val = (
        incident.end_time.isoformat()
        if incident.end_time
        else (tl_stats["end_time"] or NOT_ESTABLISHED)
    )
    if incident.start_time and incident.end_time:
        dur_secs = (
            incident.end_time.replace(tzinfo=None) - incident.start_time.replace(tzinfo=None)
        ).total_seconds()
        attack_duration = f"{max(0.0, dur_secs):.1f}s"
    elif tl_stats["start_time"] and tl_stats["end_time"]:
        attack_duration = f"{tl_stats['duration_seconds']:.1f}s"
    else:
        attack_duration = NOT_ESTABLISHED

    if timeline_entries:
        first = timeline_entries[0]
        initial_activity = (
            f"{first.event_type} ({first.stage}) at "
            f"{first.timestamp.isoformat() if first.timestamp else 'unknown timestamp'}"
        )
    elif relevant_events:
        first_ev = relevant_events[0]
        initial_activity = f"{first_ev.event_type} from {first_ev.source_ip or 'unknown source'}"
    else:
        initial_activity = NOT_ESTABLISHED

    observed_sequence = tl_stats["stage_sequence"] if tl_stats["stage_sequence"] else [NOT_ESTABLISHED]
    observed_impact = _assess_observed_impact(relevant_events, timeline_entries)
    uncertainties = _detect_uncertainties_and_contradictions(
        incident, relevant_events, timeline_entries, tl_stats, model_status
    )
    recommended_actions = _build_recommended_actions(incident, relevant_events, timeline_entries)

    evidence_references: dict[str, Any] = {
        "attack_id": incident.attack_id,
        "event_ids": [ev.id for ev in relevant_events],
        "correlation_ids": [e.correlation_id for e in edges],
        "timeline_ids": [t.timeline_id for t in timeline_entries],
        "sanitized_sample_messages": [
            {
                "event_id": ev.id,
                "excerpt": sanitize_log_text(ev.message),
            }
            for ev in relevant_events[:5]
            if ev.message
        ],
    }

    key_indicators: dict[str, Any] = {
        "attack_type": incident.attack_type,
        "severity": incident.severity,
        "confidence": incident.confidence,
        "source_ips": src_ips,
        "target_ports": dst_ports,
        "usernames_targeted": usernames,
        "event_type_counts": event_type_counts,
        "relevant_event_count": len(relevant_events),
        "candidate_event_count": candidate_count if candidate_count is not None else len(relevant_events),
        "correlation_edge_count": len(edges),
        "stage_sequence": tl_stats["stage_sequence"],
        "average_relevance_score": avg_relevance,
        "max_relevance_score": max_relevance,
        "top_shap_drivers": [
            {
                "feature": d.get("feature"),
                "label": d.get("label"),
                "mean_abs_shap": d.get("mean_abs_shap"),
                "direction": d.get("direction"),
            }
            for d in shap_top[:5]
        ],
    }

    affected_assets: dict[str, Any] = {
        "target_ips": dst_ips,
        "ports_contacted": dst_ports,
        "usernames": usernames,
        "log_sources": log_sources,
    }

    # --- Assemble deterministic template narrative ---------------------------
    lines: list[str] = []
    lines.append(
        f"Incident Overview: Detected {incident.attack_type} (Severity: {incident.severity}, "
        f"Rule Confidence: {incident.confidence:.2f}) from {primary_source_ip} "
        f"targeting {target_system} between {start_val} and {end_val} (Duration: {attack_duration})."
    )
    lines.append(f"Affected User(s): {affected_user}.")
    lines.append(f"Initial Activity: {initial_activity}.")

    if incident.explanation:
        lines.append(f"Rule Detection Trigger: {sanitize_log_text(incident.explanation, max_len=300)}")

    if relevant_events:
        cand_note = f" out of {candidate_count} candidate logs" if candidate_count is not None else ""
        rel_stat = (
            f" (avg ML relevance: {avg_relevance:.3f}, max: {max_relevance:.3f})"
            if avg_relevance is not None
            else ""
        )
        ev_breakdown = ", ".join(f"{k}: {v}" for k, v in sorted(event_type_counts.items()))
        lines.append(
            f"Relevant Evidence Filtering: Selected {len(relevant_events)} relevant event(s){cand_note}{rel_stat}. "
            f"Observed event breakdown: {ev_breakdown}."
        )
    else:
        lines.append(
            "Relevant Evidence Filtering: No additional relevant events met the configured relevance threshold; "
            "summary relies strictly on the base detection incident metadata."
        )

    if tl_stats["stage_sequence"]:
        stage_chain = " -> ".join(tl_stats["stage_sequence"])
        lines.append(
            f"Observed Attack Sequence: [{stage_chain}] across {tl_stats['total_events']} timeline step(s) "
            f"with {len(edges)} correlated event link(s)."
        )
    else:
        lines.append(f"Observed Attack Sequence: {NOT_ESTABLISHED}")

    lines.append(f"Evidence of Impact: {observed_impact}")

    if uncertainties:
        lines.append("Uncertain or Missing Information: " + " | ".join(uncertainties))

    if shap_top:
        driver_strs = [
            f"{d.get('label', d.get('feature'))} (mean |SHAP|={float(d.get('mean_abs_shap', 0.0)):.3f})"
            for d in shap_top[:3]
        ]
        lines.append(
            "ML Explainability (Top SHAP Signals — explains model scoring, not proof of malice): "
            + "; ".join(driver_strs)
            + "."
        )

    lines.append(
        "Recommended Investigation Actions: "
        + " ".join(f"({i}) {a}" for i, a in enumerate(recommended_actions, start=1))
    )

    summary_text = "\n\n".join(lines)
    generation_method = "DETERMINISTIC_TEMPLATE"

    # Optional configurable LLM enhancement (never sends raw secrets/untrusted instructions)
    if (settings.llm_summary_enabled or llm_enhancer is not None) and llm_enhancer is not None:
        sanitized_payload = {
            "attack_type": incident.attack_type,
            "source_ip": primary_source_ip,
            "target_system": target_system,
            "affected_user": affected_user,
            "start_time": start_val,
            "end_time": end_val,
            "attack_duration": attack_duration,
            "initial_activity": initial_activity,
            "observed_attack_sequence": observed_sequence,
            "relevant_event_count": len(relevant_events),
            "severity": incident.severity,
            "evidence_of_impact": observed_impact,
            "uncertain_or_missing_information": uncertainties,
            "recommended_investigation_actions": recommended_actions,
        }
        try:
            ai_text = llm_enhancer(sanitized_payload)
            allowed_ips = set(src_ips) | set(dst_ips)
            if _validate_ai_narrative(ai_text, allowed_ips):
                provider_label = settings.llm_provider or "CONFIGURED_PROVIDER"
                generation_method = f"AI_GENERATED:{provider_label}"
                summary_text = (
                    f"[AI-Generated Narrative via {provider_label} — validated against stored evidence]\n\n"
                    + ai_text.strip()
                )
        except Exception:  # noqa: BLE001
            # Graceful fallback to deterministic template
            pass

    return {
        "attack_id": incident.attack_id,
        "summary": summary_text,
        "summary_text": summary_text,
        "attack_type": incident.attack_type,
        "source_ip": primary_source_ip,
        "target_system": target_system,
        "affected_user": affected_user,
        "start_time": start_val,
        "end_time": end_val,
        "attack_duration": attack_duration,
        "initial_activity": initial_activity,
        "observed_attack_sequence": observed_sequence,
        "relevant_event_count": len(relevant_events),
        "severity": incident.severity,
        "evidence_of_impact": observed_impact,
        "uncertain_or_missing_information": uncertainties,
        "recommended_actions": recommended_actions,
        "recommended_investigation_actions": recommended_actions,
        "evidence_references": evidence_references,
        "generation_method": generation_method,
        "key_indicators": key_indicators,
        "affected_assets": affected_assets,
    }
