"""
backend/api/investigation.py — FastAPI routers for Part 2 post-attack investigation & ML model management.

Prompt 7 Canonical Endpoints
----------------------------
POST /attacks/{attack_id}/investigate          — Run complete investigation workflow
GET  /attacks/{attack_id}/relevant-events      — Filtered & paginated relevant events + explanations
GET  /attacks/{attack_id}/correlation-graph    — Attack correlation graph (nodes + edges)
GET  /attacks/{attack_id}/timeline             — Chronological attack timeline
GET  /attacks/{attack_id}/explanation/{event_id} — Event-level SHAP explanation
GET  /attacks/{attack_id}/summary              — Incident summary & evidence references
GET  /models/relevance/status                  — Relevance ML model status, metrics & schema version

Backward-Compatible Aliases
---------------------------
POST /investigation/{attack_id}
GET  /investigation/{attack_id}/graph|timeline|summary|relevant-events
GET  /model/status
POST /model/train
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.services.investigation_service import (
    InvestigationStageError,
    get_event_shap_explanation,
    get_investigation_graph,
    get_investigation_relevant_events,
    get_investigation_summary,
    get_investigation_timeline,
    get_relevance_model_status,
    run_full_investigation,
)
from config import ML_DIR
from database.database import get_db
from relevance.trainer import train_relevance_models

logger = logging.getLogger(__name__)

# Canonical Prompt 7 routers
attacks_part2_router = APIRouter(prefix="/attacks", tags=["Investigation"])
models_part2_router = APIRouter(prefix="/models", tags=["Model"])

# Backward-compatible routers
router = APIRouter(prefix="/investigation", tags=["Investigation"])
model_router = APIRouter(prefix="/model", tags=["Model"])


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------

class InvestigationRequest(BaseModel):
    lookback_seconds: Optional[int] = Field(None, ge=0, le=86400)
    lookahead_seconds: Optional[int] = Field(None, ge=0, le=86400)
    relevance_threshold: Optional[float] = Field(None, ge=0.0, le=1.0)
    min_edge_score: Optional[float] = Field(None, ge=0.0, le=1.0)
    include_shap: bool = True


class TrainModelRequest(BaseModel):
    primary_model: str = Field(
        default="RandomForestClassifier",
        description="RandomForestClassifier | XGBClassifier | LogisticRegression",
    )


# ---------------------------------------------------------------------------
# Shared handler helpers
# ---------------------------------------------------------------------------

def _execute_investigation(
    attack_id: str,
    payload: Optional[InvestigationRequest],
    db: Session,
) -> dict[str, Any]:
    req = payload or InvestigationRequest()
    try:
        return run_full_investigation(
            db,
            attack_id,
            lookback_seconds=req.lookback_seconds,
            lookahead_seconds=req.lookahead_seconds,
            relevance_threshold=req.relevance_threshold,
            min_edge_score=req.min_edge_score,
            include_shap=req.include_shap,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except InvestigationStageError as exc:
        logger.error("Investigation failed at stage '%s': %s", exc.stage, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"failed_stage": exc.stage, "error": str(exc)},
        ) from exc


# ---------------------------------------------------------------------------
# Prompt 7 Canonical Endpoints (/attacks/{attack_id}/... and /models/...)
# ---------------------------------------------------------------------------

@attacks_part2_router.post(
    "/{attack_id}/investigate",
    status_code=status.HTTP_200_OK,
    summary="Execute complete post-attack investigation",
    description=(
        "Idempotently executes candidate retrieval, feature extraction, ML relevance "
        "scoring, event correlation, NetworkX graph construction, timeline reconstruction, "
        "SHAP explanations, and incident summarization."
    ),
    responses={
        404: {"description": "Attack incident not found"},
        500: {"description": "Investigation stage failed"},
    },
)
def investigate_attack(
    attack_id: str,
    payload: Optional[InvestigationRequest] = Body(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    return _execute_investigation(attack_id, payload, db)


@attacks_part2_router.get(
    "/{attack_id}/relevant-events",
    status_code=status.HTTP_200_OK,
    summary="Get filtered & paginated relevant events for an incident",
    responses={404: {"description": "Attack incident not found"}},
)
def list_attack_relevant_events(
    attack_id: str,
    tier: Optional[str] = Query(
        None,
        description="Filter by classification tier: HIGH_RELEVANCE | REVIEW | LOW_RELEVANCE | UNAVAILABLE",
    ),
    event_type: Optional[str] = Query(None, description="Filter by normalized event_type"),
    source_ip: Optional[str] = Query(None, description="Filter by source IP"),
    min_score: Optional[float] = Query(None, ge=0.0, le=1.0, description="Minimum relevance score"),
    search: Optional[str] = Query(None, description="Case-insensitive search across message, IPs, username, explanation"),
    skip: int = Query(0, ge=0, description="Pagination offset"),
    limit: int = Query(100, ge=1, le=2000, description="Maximum items to return"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        return get_investigation_relevant_events(
            db,
            attack_id,
            tier=tier,
            event_type=event_type,
            source_ip=source_ip,
            min_score=min_score,
            search=search,
            skip=skip,
            limit=limit,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@attacks_part2_router.get(
    "/{attack_id}/correlation-graph",
    status_code=status.HTTP_200_OK,
    summary="Get attack correlation graph (nodes and edges with scores & explanations)",
    responses={404: {"description": "Attack incident not found"}},
)
def get_attack_correlation_graph(
    attack_id: str,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        return get_investigation_graph(db, attack_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@attacks_part2_router.get(
    "/{attack_id}/timeline",
    status_code=status.HTTP_200_OK,
    summary="Get reconstructed chronological attack timeline",
    responses={404: {"description": "Attack incident not found"}},
)
def get_attack_timeline_endpoint(
    attack_id: str,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        return get_investigation_timeline(db, attack_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@attacks_part2_router.get(
    "/{attack_id}/explanation/{event_id}",
    status_code=status.HTTP_200_OK,
    summary="Get SHAP explanation for a specific event in an incident investigation",
    responses={404: {"description": "Incident or incident-event investigation record not found"}},
)
def get_attack_event_explanation(
    attack_id: str,
    event_id: str,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        return get_event_shap_explanation(db, attack_id, event_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@attacks_part2_router.get(
    "/{attack_id}/summary",
    status_code=status.HTTP_200_OK,
    summary="Get generated incident summary and evidence references",
    responses={404: {"description": "Attack incident not found"}},
)
def get_attack_summary_endpoint(
    attack_id: str,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        return get_investigation_summary(db, attack_id)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@models_part2_router.get(
    "/relevance/status",
    status_code=status.HTTP_200_OK,
    summary="Get relevance ML model availability, training info, metrics & schema version",
)
def get_models_relevance_status(db: Session = Depends(get_db)) -> dict[str, Any]:
    return get_relevance_model_status(db)


# ---------------------------------------------------------------------------
# Backward-Compatible /investigation/... and /model/... Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/{attack_id}",
    status_code=status.HTTP_200_OK,
    summary="Run full post-attack investigation",
    responses={404: {"description": "Attack incident not found"}},
)
def trigger_investigation(
    attack_id: str,
    payload: Optional[InvestigationRequest] = Body(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    return _execute_investigation(attack_id, payload, db)


@router.get(
    "/{attack_id}/graph",
    status_code=status.HTTP_200_OK,
    summary="Get attack relationship graph",
    responses={404: {"description": "Attack incident not found"}},
)
def get_graph(
    attack_id: str,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        return get_investigation_graph(db, attack_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/{attack_id}/timeline",
    status_code=status.HTTP_200_OK,
    summary="Get chronological attack timeline",
    responses={404: {"description": "Attack incident not found"}},
)
def get_timeline(
    attack_id: str,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        return get_investigation_timeline(db, attack_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/{attack_id}/summary",
    status_code=status.HTTP_200_OK,
    summary="Get incident summary",
    responses={404: {"description": "Attack incident not found"}},
)
def get_summary(
    attack_id: str,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        return get_investigation_summary(db, attack_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/{attack_id}/relevant-events",
    status_code=status.HTTP_200_OK,
    summary="Get scored relevant events and SHAP explanations",
    responses={404: {"description": "Attack incident not found"}},
)
def get_relevant_events(
    attack_id: str,
    tier: Optional[str] = Query(None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        return get_investigation_relevant_events(db, attack_id, tier=tier)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@model_router.get(
    "/status",
    status_code=status.HTTP_200_OK,
    summary="Get relevance ML model status",
)
def get_model_status(db: Session = Depends(get_db)) -> dict[str, Any]:
    return get_relevance_model_status(db)


@model_router.post(
    "/train",
    status_code=status.HTTP_200_OK,
    summary="Train relevance ML classifier",
)
def trigger_model_training(
    payload: Optional[TrainModelRequest] = Body(default=None),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    req = payload or TrainModelRequest()
    train_csv = ML_DIR / "train.csv"
    if not train_csv.exists():
        return {
            "status": "DATASET_MISSING",
            "message": f"Training dataset not found at {train_csv}. Generate labeled splits first.",
        }

    return train_relevance_models(
        dataset_dir=ML_DIR,
        db=db,
    )
