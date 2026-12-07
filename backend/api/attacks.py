"""
backend/api/attacks.py — FastAPI router for attack incident endpoints.

Endpoints
---------
GET /attacks                — Paginated list of attack incidents with optional filters
GET /attacks/{attack_id}    — Single attack incident by ID
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from database.database import get_db
from database import crud
from backend.schemas.schemas import AttackIncidentPage, AttackIncidentRead

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/attacks", tags=["Attacks"])


# ===========================================================================
# GET /attacks
# ===========================================================================

@router.get(
    "",
    response_model=AttackIncidentPage,
    status_code=status.HTTP_200_OK,
    summary="List detected attack incidents",
    description=(
        "Retrieve a paginated list of attack incidents detected by the rule-based engine. "
        "Filter by attack type or source IP. Results are ordered by detection time descending."
    ),
)
def list_attacks(
    attack_type: Optional[str] = Query(
        None,
        description="Filter by attack type: SSH_BRUTE_FORCE, PORT_SCAN, SUSPICIOUS_WEB_REQUEST",
    ),
    source_ip: Optional[str] = Query(
        None,
        description="Filter by attacker source IP address",
    ),
    skip: int  = Query(0,   ge=0,         description="Pagination offset"),
    limit: int = Query(100, ge=1, le=1000, description="Maximum records to return"),
    db: Session = Depends(get_db),
) -> AttackIncidentPage:
    """
    List attack incidents with optional filtering.

    Each incident includes:
    - `attack_type`: SSH_BRUTE_FORCE | PORT_SCAN | SUSPICIOUS_WEB_REQUEST
    - `source_ip` / `target_ip`: attacker and victim addresses
    - `event_count`: number of events that triggered this incident
    - `severity` / `confidence`: rule assessment
    - `explanation`: human-readable description of why the rule fired
    """
    return crud.get_attack_incidents(
        db,
        attack_type=attack_type,
        source_ip=source_ip,
        skip=skip,
        limit=limit,
    )


# ===========================================================================
# GET /attacks/{attack_id}
# ===========================================================================

@router.get(
    "/{attack_id}",
    response_model=AttackIncidentRead,
    status_code=status.HTTP_200_OK,
    summary="Get a single attack incident by ID",
    description="Retrieve full details of a single attack incident using its UUID.",
    responses={
        404: {"description": "Attack incident not found"},
    },
)
def get_attack(
    attack_id: str,
    db: Session = Depends(get_db),
) -> AttackIncidentRead:
    """
    Retrieve a single attack incident by its UUID.

    Returns HTTP 404 if no incident with that ID exists.
    """
    incident = crud.get_attack_incident(db, attack_id)
    if incident is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Attack incident '{attack_id}' not found.",
        )
    return incident
