"""
detection/base_detector.py — Abstract base class for all attack detectors.

Every concrete detector must implement `detect()`. The engine calls each
registered detector in sequence and collects their results.

Extension contract (for Part 2):
    Subclass BaseDetector, implement detect(), register in engine.py.
    DO NOT modify existing detector classes to add new detection logic.

Security note:
    Detectors receive event data as read-only Pydantic schemas.
    They MUST NOT modify events, execute log content, or write to the database.
    Database writes are the responsibility of the service layer only.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import datetime

from backend.schemas.schemas import AttackIncidentCreate, LogEventRead

logger = logging.getLogger(__name__)


def _to_naive(dt: datetime | None) -> datetime | None:
    """
    Strip timezone info from a datetime for consistent comparison.

    SQLite returns timezone-naive datetimes; test fixtures often use
    timezone-aware ones. Normalising to naive prevents TypeError on subtraction.
    """
    if dt is None:
        return None
    return dt.replace(tzinfo=None) if dt.tzinfo is not None else dt


class BaseDetector(ABC):
    """
    Abstract base class that every attack detector must implement.

    Contract
    --------
    - `detect(events)` receives the full list of LogEventRead objects.
    - It returns zero or more AttackIncidentCreate objects.
    - It must NEVER raise for unusual or empty input — return [] instead.
    - It must NEVER execute, eval, or shell-out using log content.
    - All thresholds must be read from `config.settings`, never hardcoded.

    Part 2 extension points
    -----------------------
    - Override `pre_filter(events)` to apply ML relevance scoring before rules.
    - Override `post_process(incidents)` to attach SHAP / MITRE data.
    """

    # Subclasses set this to a stable uppercase identifier
    detector_name: str = "BASE"

    @abstractmethod
    def detect(self, events: list[LogEventRead]) -> list[AttackIncidentCreate]:
        """
        Run detection on a list of log events.

        Parameters
        ----------
        events : list[LogEventRead]
            All events available for analysis (may contain events from
            multiple log sources, IPs, and time ranges).

        Returns
        -------
        list[AttackIncidentCreate]
            Detected attack incidents (may be empty).
        """

    # TODO [Part 2]: pre_filter — apply ML relevance score before rule evaluation
    # def pre_filter(self, events: list[LogEventRead]) -> list[LogEventRead]:
    #     raise NotImplementedError

    # TODO [Part 2]: post_process — attach SHAP, MITRE, attack chain data
    # def post_process(self, incidents: list[AttackIncidentCreate]) -> list[AttackIncidentCreate]:
    #     raise NotImplementedError
