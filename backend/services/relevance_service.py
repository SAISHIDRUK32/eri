"""
backend/services/relevance_service.py — Service layer for ML relevance scoring.

Coordinates candidate retrieval, feature extraction, and ML relevance prediction
for a detected AttackIncident, persisting results to `event_relevance` without
modifying or deleting original `log_events` records.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from sqlalchemy.orm import Session

from database import crud
from explainability.shap_explainer import aggregate_shap_importance, explain_events_batch
from relevance.candidate_retriever import CandidateRetrievalConfig, retrieve_candidates
from relevance.feature_engineering import build_incident_context, extract_pair_features_batch
from relevance.predictor import RelevancePrediction, RelevancePredictor

logger = logging.getLogger(__name__)


def score_incident_relevance(
    db: Session,
    attack_id: str,
    *,
    retrieval_config: Optional[CandidateRetrievalConfig] = None,
    predictor: Optional[RelevancePredictor] = None,
    persist: bool = True,
    include_shap: bool = False,
    shap_top_n: Optional[int] = None,
) -> dict[str, Any]:
    """
    Retrieve candidate events for `attack_id`, compute pairwise features,
    score relevance using the trained ML model, optionally compute SHAP
    feature attributions, and optionally store results in `event_relevance`.
    """
    incident = crud.get_attack_incident(db, attack_id)
    if incident is None:
        raise ValueError(f"AttackIncident '{attack_id}' not found.")

    active_predictor = predictor or RelevancePredictor()
    model_status = active_predictor.get_model_status()

    candidates = retrieve_candidates(db, incident, retrieval_config)
    if not candidates:
        return {
            "attack_id": attack_id,
            "candidate_count": 0,
            "model_status": model_status,
            "predictions": [],
            "shap_global_importance": [],
        }

    ctx = build_incident_context(incident, candidates)
    features_df = extract_pair_features_batch(incident, candidates, incident_context=ctx)
    predictions: list[RelevancePrediction] = active_predictor.predict_batch(
        incident,
        candidates,
        features_df=features_df,
        incident_context=ctx,
    )

    shap_by_event_id: dict[str, dict[str, Any]] = {}
    shap_global: list[dict[str, Any]] = []
    if include_shap:
        shap_results = explain_events_batch(
            active_predictor,
            incident,
            candidates,
            features_df=features_df,
            incident_context=ctx,
            top_n=shap_top_n,
        )
        shap_by_event_id = {item["event_id"]: item for item in shap_results}
        shap_global = aggregate_shap_importance(shap_results, top_n=shap_top_n)

    if persist and predictions:
        crud.upsert_event_relevance_batch(
            db,
            attack_id,
            [
                {
                    "event_id": p.event_id,
                    "relevance_score": p.relevance_score,
                    "predicted_label": p.predicted_label,
                    "relevance_tier": p.relevance_tier,
                    "model_version": p.model_version,
                    "shap_explanation_json": (
                        json.dumps(shap_by_event_id[p.event_id])
                        if p.event_id in shap_by_event_id
                        else None
                    ),
                }
                for p in predictions
            ],
        )

    prediction_dicts: list[dict[str, Any]] = []
    for p in predictions:
        d = p.to_dict()
        if p.event_id in shap_by_event_id:
            d["shap_explanation"] = shap_by_event_id[p.event_id]
        prediction_dicts.append(d)

    return {
        "attack_id": attack_id,
        "candidate_count": len(candidates),
        "model_status": model_status,
        "predictions": prediction_dicts,
        "shap_global_importance": shap_global,
    }
