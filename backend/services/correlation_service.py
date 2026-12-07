"""
backend/services/correlation_service.py — Orchestration layer for event correlation.

Ties together:
  1. ML relevance scoring (relevance_service)
  2. Pairwise event correlation (correlation.correlator)
  3. NetworkX graph construction (correlation.attack_graph)
  4. Database persistence (database.crud)

Does NOT modify original LogEvent or AttackIncident rows.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from sqlalchemy.orm import Session

from backend.schemas.schemas import LogEventRead
from backend.services.relevance_service import score_incident_relevance
from config import settings
from correlation.attack_graph import AttackGraphResult, build_attack_graph, graph_to_dict
from correlation.correlator import CorrelationEdge, CorrelationWeights, correlate_events
from database import crud
from relevance.candidate_retriever import CandidateRetrievalConfig, retrieve_candidates
from relevance.feature_engineering import build_incident_context, extract_pair_features_batch
from relevance.predictor import RelevancePredictor

logger = logging.getLogger(__name__)


def run_correlation_pipeline(
    db: Session,
    attack_id: str,
    *,
    predictor: Optional[RelevancePredictor] = None,
    retrieval_config: Optional[CandidateRetrievalConfig] = None,
    correlation_weights: Optional[CorrelationWeights] = None,
    relevance_threshold: Optional[float] = None,
    min_edge_score: Optional[float] = None,
    persist: bool = True,
    include_shap: bool = True,
) -> dict[str, Any]:
    """
    Full correlation pipeline for a single AttackIncident:

    1. Retrieve candidate events.
    2. Score ML relevance (and optionally compute SHAP explanations).
    3. Filter to events above relevance_threshold.
    4. Correlate filtered events pairwise.
    5. Build NetworkX attack graph.
    6. Persist EventCorrelation rows (if persist=True).
    7. Return graph dict + summary.
    """
    # --- Step 1 & 2: Retrieve candidates and score relevance -----------------
    relevance_result = score_incident_relevance(
        db,
        attack_id,
        retrieval_config=retrieval_config,
        predictor=predictor,
        persist=persist,
        include_shap=include_shap,
    )

    incident = crud.get_attack_incident(db, attack_id)
    if incident is None:
        raise ValueError(f"AttackIncident '{attack_id}' not found.")

    all_candidates = retrieve_candidates(db, incident, retrieval_config)

    if not relevance_result["predictions"]:
        return {
            "attack_id": attack_id,
            "model_status": relevance_result["model_status"],
            "candidate_count": 0,
            "relevant_count": 0,
            "edge_count": 0,
            "graph": graph_to_dict(build_attack_graph(incident, [], [])),
            "correlation_edges": [],
            "shap_global_importance": [],
            "predictions": [],
        }

    # --- Step 3: Filter by relevance threshold --------------------------------
    threshold = (
        relevance_threshold
        if relevance_threshold is not None
        else settings.correlation_relevance_threshold
    )

    # Build lookups for fast access
    score_by_id: dict[str, float] = {}
    tier_by_id: dict[str, str] = {}
    for pred in relevance_result["predictions"]:
        event_id = pred["event_id"]
        score = pred.get("relevance_score")
        tier = pred.get("relevance_tier", "UNAVAILABLE")
        score_by_id[event_id] = score if score is not None else 0.0
        tier_by_id[event_id] = tier

    candidate_map: dict[str, LogEventRead] = {ev.id: ev for ev in all_candidates}

    # Keep events that scored above threshold (or whose tier is HIGH/REVIEW even without score)
    relevant_events: list[LogEventRead] = []
    for pred in relevance_result["predictions"]:
        score = pred.get("relevance_score")
        status = pred.get("status", "")
        # If model unavailable, include all candidates (don't silently drop)
        if score is None:
            if status not in ("OK",):
                ev = candidate_map.get(pred["event_id"])
                if ev:
                    relevant_events.append(ev)
        elif score >= threshold:
            ev = candidate_map.get(pred["event_id"])
            if ev:
                relevant_events.append(ev)

    logger.info(
        "[CorrelationService] attack=%s candidates=%d relevant=%d (threshold=%.2f)",
        attack_id, len(all_candidates), len(relevant_events), threshold,
    )

    # --- Step 4: Correlate relevant events ------------------------------------
    edges: list[CorrelationEdge] = correlate_events(
        incident,
        relevant_events,
        weights=correlation_weights,
        min_edge_score=min_edge_score,
    )

    # --- Step 5: Build NetworkX graph ----------------------------------------
    graph_result: AttackGraphResult = build_attack_graph(
        incident,
        relevant_events,
        edges,
        relevance_scores=score_by_id,
        relevance_tiers=tier_by_id,
    )

    # --- Step 6: Persist correlation edges ------------------------------------
    if persist and edges:
        crud.upsert_event_correlations(
            db,
            attack_id,
            [
                {
                    "correlation_id": e.correlation_id,
                    "source_event_id": e.source_event_id,
                    "target_event_id": e.target_event_id,
                    "correlation_score": e.correlation_score,
                    "correlation_type": e.correlation_type,
                    "explanation": e.explanation,
                }
                for e in edges
            ],
        )

    return {
        "attack_id": attack_id,
        "model_status": relevance_result["model_status"],
        "candidate_count": len(all_candidates),
        "relevant_count": len(relevant_events),
        "edge_count": len(edges),
        "graph": graph_to_dict(graph_result),
        "correlation_edges": [
            {
                "source_event_id": e.source_event_id,
                "target_event_id": e.target_event_id,
                "correlation_score": e.correlation_score,
                "correlation_type": e.correlation_type,
                "explanation": e.explanation,
            }
            for e in edges
        ],
        "shap_global_importance": relevance_result.get("shap_global_importance", []),
        "predictions": relevance_result.get("predictions", []),
    }
