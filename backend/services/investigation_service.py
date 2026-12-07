"""
backend/services/investigation_service.py — End-to-end Part 2 post-attack investigation service.

Coordinates:
  1. Candidate retrieval + ML relevance scoring + SHAP attribution
  2. Pairwise event correlation + NetworkX attack graph construction
  3. Chronological attack timeline reconstruction
  4. Deterministic, evidence-grounded incident summary generation
  5. Persistence and retrieval across EventRelevance, EventCorrelation,
     AttackTimeline, and IncidentSummary tables
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from sqlalchemy.orm import Session

from config import settings
from correlation.attack_graph import build_attack_graph, graph_to_dict
from correlation.correlator import CorrelationEdge
from database import crud
from explainability.shap_explainer import (
    SHAP_EXPLANATION_DISCLAIMER,
    aggregate_shap_importance,
)
from relevance.candidate_retriever import CandidateRetrievalConfig
from relevance.feature_engineering import FEATURE_NAMES
from relevance.predictor import RelevancePredictor
from backend.services.correlation_service import run_correlation_pipeline
from summarization.summarizer import generate_incident_summary
from timeline.reconstructor import (
    AttackStage,
    build_timeline_output,
    reconstruct_timeline,
    timeline_to_summary_stats,
)

logger = logging.getLogger(__name__)


class InvestigationStageError(RuntimeError):
    """Raised when a specific stage of the Part 2 investigation pipeline fails."""

    def __init__(self, stage: str, message: str) -> None:
        self.stage = stage
        super().__init__(f"[{stage}] {message}")


def _safe_json_loads(raw: Optional[str], default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:  # noqa: BLE001
        return default


def run_full_investigation(
    db: Session,
    attack_id: str,
    *,
    predictor: Optional[RelevancePredictor] = None,
    lookback_seconds: Optional[int] = None,
    lookahead_seconds: Optional[int] = None,
    relevance_threshold: Optional[float] = None,
    min_edge_score: Optional[float] = None,
    include_shap: bool = True,
) -> dict[str, Any]:
    """
    Execute the complete Part 2 investigation workflow for `attack_id` and
    persist EventRelevance, EventCorrelation, AttackTimeline, and IncidentSummary rows.
    """
    incident = crud.get_attack_incident(db, attack_id)
    if incident is None:
        raise ValueError(f"AttackIncident '{attack_id}' not found.")

    retrieval_cfg = CandidateRetrievalConfig(
        lookback_seconds=lookback_seconds if lookback_seconds is not None else settings.candidate_lookback_seconds,
        lookahead_seconds=lookahead_seconds if lookahead_seconds is not None else settings.candidate_lookahead_seconds,
        max_results=settings.candidate_max_results,
    )

    try:
        corr_result = run_correlation_pipeline(
            db,
            attack_id,
            predictor=predictor,
            retrieval_config=retrieval_cfg,
            relevance_threshold=relevance_threshold,
            min_edge_score=min_edge_score,
            persist=True,
            include_shap=include_shap,
        )
    except Exception as exc:  # noqa: BLE001
        raise InvestigationStageError("relevance_and_correlation", str(exc)) from exc

    # Identify relevant event IDs from the graph nodes (which already reflect threshold / fallback)
    graph_dict = corr_result["graph"]
    relevant_ids = [n["id"] for n in graph_dict.get("nodes", [])]
    event_map = crud.get_log_events_by_ids(db, relevant_ids)
    relevant_events = [event_map[eid] for eid in relevant_ids if eid in event_map]

    scores_by_id: dict[str, float] = {}
    for pred in corr_result.get("predictions", []):
        if pred.get("relevance_score") is not None:
            scores_by_id[pred["event_id"]] = float(pred["relevance_score"])

    # Reconstruct CorrelationEdge dataclasses from returned correlation_edges
    edges = [
        CorrelationEdge(
            correlation_id=edge.get("correlation_id", f"{edge['source_event_id']}->{edge['target_event_id']}"),
            source_event_id=edge["source_event_id"],
            target_event_id=edge["target_event_id"],
            correlation_score=float(edge["correlation_score"]),
            correlation_type=edge["correlation_type"],
            explanation=edge.get("explanation") or "",
        )
        for edge in corr_result.get("correlation_edges", [])
    ]

    # Step 3: Reconstruct and persist AttackTimeline
    try:
        timeline_entries = reconstruct_timeline(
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
                    "timeline_id": entry.timeline_id,
                    "event_id": entry.event_id,
                    "sequence_order": entry.sequence_order,
                    "timestamp": entry.timestamp,
                    "stage": entry.stage,
                    "mitre_tactic": entry.mitre_tactic,
                    "stage_confidence": entry.stage_confidence,
                    "relevance_score": entry.relevance_score,
                    "description": entry.description,
                    "evidence_explanation": entry.evidence_explanation,
                    "timing_status": entry.timing_status,
                    "ordering_uncertain": entry.ordering_uncertain,
                    "branch_id": entry.branch_id,
                }
                for entry in timeline_entries
            ],
        )
        timeline_bundle = build_timeline_output(
            incident,
            relevant_events,
            correlation_edges=edges,
            relevance_scores=scores_by_id,
        )
        timeline_stats = timeline_to_summary_stats(timeline_entries)
    except Exception as exc:  # noqa: BLE001
        raise InvestigationStageError("timeline_reconstruction", str(exc)) from exc

    # Step 4: Generate and persist IncidentSummary
    try:
        shap_global = corr_result.get("shap_global_importance", [])
        summary = generate_incident_summary(
            incident,
            timeline_entries,
            relevant_events,
            correlation_edges=edges,
            shap_global_importance=shap_global,
            relevance_scores=scores_by_id,
            candidate_count=corr_result.get("candidate_count", 0),
            model_status=corr_result.get("model_status"),
        )
        saved_summary = crud.upsert_incident_summary(
            db,
            attack_id,
            summary_text=summary["summary_text"],
            attack_type=summary["attack_type"],
            source_ip=summary["source_ip"],
            target_ip=summary["target_system"],
            affected_user=summary["affected_user"],
            observed_impact=summary["evidence_of_impact"],
            evidence_references_json=json.dumps(summary["evidence_references"]),
            uncertainties_json=json.dumps(summary["uncertain_or_missing_information"]),
            generation_method=summary["generation_method"],
            key_indicators_json=json.dumps(summary["key_indicators"]),
            affected_assets_json=json.dumps(summary["affected_assets"]),
            recommended_actions_json=json.dumps(summary["recommended_actions"]),
        )
    except Exception as exc:  # noqa: BLE001
        raise InvestigationStageError("incident_summarization", str(exc)) from exc

    logger.info(
        "[InvestigationService] Completed investigation for attack=%s (candidates=%d relevant=%d edges=%d timeline=%d)",
        attack_id,
        corr_result["candidate_count"],
        corr_result["relevant_count"],
        corr_result["edge_count"],
        len(timeline_entries),
    )

    return {
        "attack_id": attack_id,
        "incident": incident.model_dump(mode="json"),
        "model_status": corr_result["model_status"],
        "candidate_count": corr_result["candidate_count"],
        "relevant_count": corr_result["relevant_count"],
        "edge_count": corr_result["edge_count"],
        "graph": graph_dict,
        "timeline": [t.to_dict() for t in timeline_entries],
        "timeline_stats": timeline_stats,
        "detected_stages": timeline_bundle["detected_stages"],
        "timeline_confidence": timeline_bundle["timeline_confidence"],
        "unresolved_events": timeline_bundle["unresolved_events"],
        "attack_chains": timeline_bundle["attack_chains"],
        "shap_global_importance": shap_global,
        "summary": {
            "attack_id": attack_id,
            "summary": saved_summary.summary_text,
            "summary_text": saved_summary.summary_text,
            "attack_type": saved_summary.attack_type,
            "source_ip": saved_summary.source_ip,
            "target_ip": saved_summary.target_ip,
            "affected_user": saved_summary.affected_user,
            "observed_impact": saved_summary.observed_impact,
            "evidence_references": summary["evidence_references"],
            "uncertain_or_missing_information": summary["uncertain_or_missing_information"],
            "generation_method": saved_summary.generation_method,
            "key_indicators": summary["key_indicators"],
            "affected_assets": summary["affected_assets"],
            "recommended_actions": summary["recommended_actions"],
            "generated_at": saved_summary.generated_at.isoformat() if saved_summary.generated_at else None,
        },
        "relevant_events": get_investigation_relevant_events(db, attack_id)["events"],
    }


def get_investigation_graph(db: Session, attack_id: str) -> dict[str, Any]:
    """Rebuild and return the persisted attack relationship graph for `attack_id`."""
    incident = crud.get_attack_incident(db, attack_id)
    if incident is None:
        raise ValueError(f"AttackIncident '{attack_id}' not found.")

    rel_rows = crud.get_event_relevance_for_attack(db, attack_id)
    corr_rows = crud.get_event_correlations_for_attack(db, attack_id)

    threshold = settings.correlation_relevance_threshold
    scores_by_id: dict[str, float] = {}
    tiers_by_id: dict[str, str] = {}
    relevant_ids: set[str] = set()

    for r in rel_rows:
        tiers_by_id[r.event_id] = r.relevance_tier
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

    graph_res = build_attack_graph(
        incident,
        relevant_events,
        edges,
        relevance_scores=scores_by_id,
        relevance_tiers=tiers_by_id,
    )
    return {
        "attack_id": attack_id,
        "investigated": bool(rel_rows or corr_rows),
        "graph": graph_to_dict(graph_res),
    }


def get_investigation_timeline(db: Session, attack_id: str) -> dict[str, Any]:
    """Return persisted chronological AttackTimeline entries for `attack_id`."""
    incident = crud.get_attack_incident(db, attack_id)
    if incident is None:
        raise ValueError(f"AttackIncident '{attack_id}' not found.")

    rows = crud.get_attack_timeline(db, attack_id)
    corr_rows = crud.get_event_correlations_for_attack(db, attack_id)
    event_map = crud.get_log_events_by_ids(db, [r.event_id for r in rows])

    outgoing_map: dict[str, list[str]] = {}
    for c in corr_rows:
        outgoing_map.setdefault(c.source_event_id, []).append(c.target_event_id)

    items: list[dict[str, Any]] = []
    unresolved_events: list[dict[str, Any]] = []
    chains_map: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        ev = event_map.get(r.event_id)
        ts_iso = r.timestamp.isoformat() if r.timestamp else None
        branch_id = r.branch_id or "isolated"
        item = {
            "id": r.id,
            "timeline_id": r.id,
            "attack_id": r.attack_id,
            "event_id": r.event_id,
            "sequence_order": r.sequence_order,
            "sequence_number": r.sequence_order,
            "timestamp": ts_iso,
            "stage": r.stage,
            "attack_stage": r.stage,
            "mitre_tactic": r.mitre_tactic,
            "stage_confidence": r.stage_confidence,
            "relevance_score": r.relevance_score,
            "description": r.description,
            "event_description": r.description,
            "evidence_explanation": r.evidence_explanation,
            "timing_status": r.timing_status or ("MISSING_TIMESTAMP" if r.timestamp is None else "RELIABLE"),
            "ordering_uncertain": bool(r.ordering_uncertain),
            "branch_id": branch_id,
            "event_type": ev.event_type if ev else None,
            "source_ip": ev.source_ip if ev else None,
            "destination_ip": ev.destination_ip if ev else None,
            "destination_port": ev.destination_port if ev else None,
            "username": ev.username if ev else None,
            "severity": ev.severity if ev else None,
            "log_source": ev.log_source if ev else None,
            "message": ev.message if ev else None,
            "connected_to": outgoing_map.get(r.event_id, []),
        }
        items.append(item)
        if branch_id != "isolated":
            chains_map.setdefault(branch_id, []).append(item)
        if r.timestamp is None or r.ordering_uncertain or r.stage == AttackStage.UNCLASSIFIED:
            reasons: list[str] = []
            if r.timestamp is None:
                reasons.append("missing_timestamp")
            if r.ordering_uncertain:
                reasons.append("uncertain_ordering")
            if r.stage == AttackStage.UNCLASSIFIED:
                reasons.append("unclassified_stage")
            unresolved_events.append({
                "event_id": r.event_id,
                "timeline_id": r.id,
                "timing_status": item["timing_status"],
                "attack_stage": r.stage,
                "reasons": reasons,
            })

    # Compute summary stats from persisted rows
    stage_sequence: list[str] = []
    stage_counts: dict[str, int] = {}
    valid_ts = [r.timestamp for r in rows if r.timestamp is not None]
    for r in rows:
        stage_counts[r.stage] = stage_counts.get(r.stage, 0) + 1
        if not stage_sequence or stage_sequence[-1] != r.stage:
            stage_sequence.append(r.stage)

    start_ts = min(valid_ts) if valid_ts else None
    end_ts = max(valid_ts) if valid_ts else None
    duration = (end_ts - start_ts).total_seconds() if (start_ts and end_ts) else 0.0

    if rows:
        avg_stage_conf = sum(
            (r.stage_confidence if r.stage_confidence is not None else 0.5) for r in rows
        ) / len(rows)
        reliable_ratio = len(valid_ts) / len(rows)
        certain_ratio = sum(1 for r in rows if not r.ordering_uncertain) / len(rows)
        timeline_confidence = round(0.45 * avg_stage_conf + 0.35 * reliable_ratio + 0.20 * certain_ratio, 4)
    else:
        timeline_confidence = 0.0

    attack_chains = [
        {
            "branch_id": bid,
            "event_ids": [x["event_id"] for x in b_items],
            "sequence_numbers": [x["sequence_number"] for x in b_items],
            "stage_sequence": list(dict.fromkeys(x["attack_stage"] for x in b_items)),
        }
        for bid, b_items in sorted(chains_map.items())
    ]

    return {
        "incident_id": attack_id,
        "attack_id": attack_id,
        "investigated": len(rows) > 0,
        "total_events": len(items),
        "total_relevant_events": len(items),
        "timeline": items,
        "detected_stages": stage_sequence,
        "timeline_confidence": timeline_confidence,
        "unresolved_events": unresolved_events,
        "attack_chains": attack_chains,
        "timeline_stats": {
            "total_events": len(items),
            "stage_counts": stage_counts,
            "stage_sequence": stage_sequence,
            "start_time": start_ts.isoformat() if start_ts else None,
            "end_time": end_ts.isoformat() if end_ts else None,
            "duration_seconds": round(float(duration), 3),
            "missing_timestamp_count": sum(1 for r in rows if r.timestamp is None),
            "uncertain_ordering_count": sum(1 for r in rows if r.ordering_uncertain),
            "branch_count": len(attack_chains),
        },
    }


def get_investigation_summary(db: Session, attack_id: str) -> dict[str, Any]:
    """Return persisted IncidentSummary for `attack_id`."""
    incident = crud.get_attack_incident(db, attack_id)
    if incident is None:
        raise ValueError(f"AttackIncident '{attack_id}' not found.")

    row = crud.get_incident_summary(db, attack_id)
    if row is None:
        return {
            "attack_id": attack_id,
            "investigated": False,
            "summary_text": None,
            "key_indicators": {},
            "affected_assets": {},
            "recommended_actions": [],
            "generated_at": None,
        }

    return {
        "attack_id": attack_id,
        "investigated": True,
        "summary": row.summary_text,
        "summary_text": row.summary_text,
        "attack_type": row.attack_type,
        "source_ip": row.source_ip,
        "target_ip": row.target_ip,
        "affected_user": row.affected_user,
        "observed_impact": row.observed_impact,
        "evidence_references": _safe_json_loads(row.evidence_references_json, {}),
        "uncertain_or_missing_information": _safe_json_loads(row.uncertainties_json, []),
        "generation_method": row.generation_method,
        "key_indicators": _safe_json_loads(row.key_indicators_json, {}),
        "affected_assets": _safe_json_loads(row.affected_assets_json, {}),
        "recommended_actions": _safe_json_loads(row.recommended_actions_json, []),
        "generated_at": row.generated_at.isoformat() if row.generated_at else None,
    }


def get_investigation_relevant_events(
    db: Session,
    attack_id: str,
    *,
    tier: Optional[str] = None,
    event_type: Optional[str] = None,
    source_ip: Optional[str] = None,
    min_score: Optional[float] = None,
    search: Optional[str] = None,
    skip: int = 0,
    limit: int = 500,
) -> dict[str, Any]:
    """Return scored EventRelevance rows enriched with LogEvent details, filtering, pagination, and SHAP explanations."""
    incident = crud.get_attack_incident(db, attack_id)
    if incident is None:
        raise ValueError(f"AttackIncident '{attack_id}' not found.")

    rows = crud.get_event_relevance_for_attack(db, attack_id)
    event_map = crud.get_log_events_by_ids(db, [r.event_id for r in rows])

    tier_counts = {"HIGH_RELEVANCE": 0, "REVIEW": 0, "LOW_RELEVANCE": 0, "UNAVAILABLE": 0}
    shap_payloads: list[dict[str, Any]] = []
    all_items: list[dict[str, Any]] = []

    for r in rows:
        t_key = (r.relevance_tier or "UNAVAILABLE").upper()
        tier_counts[t_key] = tier_counts.get(t_key, 0) + 1

        ev = event_map.get(r.event_id)
        shap_data = _safe_json_loads(r.shap_explanation_json, None)
        if shap_data and shap_data.get("status") == "OK":
            shap_payloads.append(shap_data)

        explanation_text = (
            shap_data.get("summary_text")
            if isinstance(shap_data, dict)
            else None
        ) or f"Scored {r.relevance_tier}"

        all_items.append({
            "event_id": r.event_id,
            "relevance_score": r.relevance_score,
            "predicted_label": r.predicted_label,
            "relevance_tier": r.relevance_tier,
            "classification": r.relevance_tier,
            "explanation": explanation_text,
            "model_version": r.model_version,
            "scored_at": r.scored_at.isoformat() if r.scored_at else None,
            "timestamp": ev.timestamp.isoformat() if (ev and ev.timestamp) else None,
            "source_ip": ev.source_ip if ev else None,
            "destination_ip": ev.destination_ip if ev else None,
            "source_port": ev.source_port if ev else None,
            "destination_port": ev.destination_port if ev else None,
            "username": ev.username if ev else None,
            "event_type": ev.event_type if ev else None,
            "protocol": ev.protocol if ev else None,
            "severity": ev.severity if ev else None,
            "log_source": ev.log_source if ev else None,
            "message": ev.message if ev else None,
            "shap_explanation": shap_data,
        })

    # Apply filters
    filtered = all_items
    if tier:
        target_tier = tier.upper()
        filtered = [x for x in filtered if (x["relevance_tier"] or "").upper() == target_tier]
    if event_type:
        target_et = event_type.upper()
        filtered = [x for x in filtered if (x["event_type"] or "").upper() == target_et]
    if source_ip:
        filtered = [x for x in filtered if x["source_ip"] == source_ip]
    if min_score is not None:
        filtered = [
            x for x in filtered
            if x["relevance_score"] is not None and x["relevance_score"] >= min_score
        ]
    if search:
        q = search.lower()
        filtered = [
            x for x in filtered
            if q in (x["message"] or "").lower()
            or q in (x["source_ip"] or "").lower()
            or q in (x["destination_ip"] or "").lower()
            or q in (x["username"] or "").lower()
            or q in (x["event_type"] or "").lower()
            or q in (x["explanation"] or "").lower()
        ]

    total_filtered = len(filtered)
    paginated = filtered[skip : skip + limit]

    return {
        "attack_id": attack_id,
        "total": total_filtered,
        "total_candidates": len(all_items),
        "tier_counts": tier_counts,
        "skip": skip,
        "limit": limit,
        "items": paginated,
        "events": paginated,  # backward-compatible alias
        "shap_global_importance": aggregate_shap_importance(shap_payloads),
    }


def get_event_shap_explanation(
    db: Session,
    attack_id: str,
    event_id: str,
) -> dict[str, Any]:
    """
    Return the SHAP explanation for `(attack_id, event_id)`.
    Verifies that the incident exists and the event belongs to that incident's investigation.
    """
    incident = crud.get_attack_incident(db, attack_id)
    if incident is None:
        raise ValueError(f"AttackIncident '{attack_id}' not found.")

    rows = crud.get_event_relevance_for_attack(db, attack_id)
    match = next((r for r in rows if r.event_id == event_id), None)
    if match is None:
        raise ValueError(
            f"Event '{event_id}' does not belong to the investigation for attack '{attack_id}'."
        )

    ev = crud.get_log_event(db, event_id)
    shap_data = _safe_json_loads(match.shap_explanation_json, None)
    if shap_data is None:
        shap_data = {
            "status": "UNAVAILABLE",
            "incident_id": attack_id,
            "event_id": event_id,
            "model_version": match.model_version,
            "base_value": None,
            "explanations": [],
            "summary_text": "SHAP explanation was not persisted for this event.",
            "disclaimer": SHAP_EXPLANATION_DISCLAIMER,
        }
    elif "disclaimer" not in shap_data:
        shap_data["disclaimer"] = SHAP_EXPLANATION_DISCLAIMER

    return {
        "attack_id": attack_id,
        "event_id": event_id,
        "relevance_score": match.relevance_score,
        "predicted_label": match.predicted_label,
        "classification": match.relevance_tier,
        "model_version": match.model_version,
        "event": ev.model_dump(mode="json") if ev else None,
        "explanation": shap_data,
    }


def get_relevance_model_status(db: Session) -> dict[str, Any]:
    """Return ML relevance model availability, version, training info, metrics, and schema version."""
    predictor = RelevancePredictor()
    disk_status = predictor.get_model_status()
    meta = crud.get_active_relevance_model_metadata(db)

    active_metadata: Optional[dict[str, Any]] = None
    last_metrics: Optional[dict[str, Any]] = None
    training_info: Optional[dict[str, Any]] = None

    if meta is not None:
        last_metrics = _safe_json_loads(meta.metrics_json, None)
        hyperparams = _safe_json_loads(meta.hyperparameters_json, None)
        training_info = {
            "algorithm": meta.algorithm,
            "train_size": meta.train_size,
            "val_size": meta.val_size,
            "test_size": meta.test_size,
            "high_threshold": meta.high_threshold,
            "low_threshold": meta.low_threshold,
            "trained_at": meta.trained_at.isoformat() if meta.trained_at else None,
            "hyperparameters": hyperparams,
        }
        active_metadata = {
            "model_version": meta.model_version,
            "algorithm": meta.algorithm,
            "train_size": meta.train_size,
            "val_size": meta.val_size,
            "test_size": meta.test_size,
            "high_threshold": meta.high_threshold,
            "low_threshold": meta.low_threshold,
            "trained_at": meta.trained_at.isoformat() if meta.trained_at else None,
            "metrics": last_metrics,
        }

    return {
        **disk_status,
        "available": disk_status["status"] == "READY",
        "feature_schema_version": f"v1-{len(FEATURE_NAMES)}features",
        "feature_names": list(FEATURE_NAMES),
        "training_info": training_info,
        "last_evaluation_metrics": last_metrics,
        "active_metadata": active_metadata,
    }
