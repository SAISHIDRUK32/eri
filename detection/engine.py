"""
detection/engine.py — Detection Engine: orchestrates all rule-based detectors.

The engine is the single entry point for running attack detection.
It maintains a registry of active detectors and runs them all against
the provided event list, returning all incidents found.

Usage (service layer):
    from detection.engine import DetectionEngine
    engine = DetectionEngine()
    incidents = engine.run(events)   # events: list[LogEventRead]

Extension (Part 2):
    - Register new detectors by calling engine.register(MyNewDetector())
    - The engine handles ordering, error isolation, and result aggregation.
    - TODO [Part 2]: Add relevance pre-filtering and SHAP post-processing hooks.
"""

from __future__ import annotations

import logging
from typing import Optional

from backend.schemas.schemas import AttackIncidentCreate, LogEventRead
from detection.base_detector import BaseDetector
from detection.brute_force import SSHBruteForceDetector
from detection.port_scan import PortScanDetector
from detection.web_attack import WebAttackDetector

logger = logging.getLogger(__name__)


class DetectionEngine:
    """
    Orchestrates all registered attack detectors.

    Each detector is run independently; an error in one detector does NOT
    prevent the others from running.  All results are aggregated and returned.

    Attributes
    ----------
    detectors : list[BaseDetector]
        The ordered list of active detectors.
    """

    def __init__(self, detectors: Optional[list[BaseDetector]] = None) -> None:
        """
        Initialise the engine with the default Part 1 detector set.

        Parameters
        ----------
        detectors : list[BaseDetector] | None
            If provided, replaces the default detector list.
            Pass an empty list [] for a no-op engine (useful in tests).
        """
        if detectors is not None:
            self.detectors: list[BaseDetector] = detectors
        else:
            self.detectors = [
                SSHBruteForceDetector(),
                PortScanDetector(),
                WebAttackDetector(),
                # TODO [Part 2]: Register LateralMovementDetector, DataExfilDetector, etc.
            ]

    def register(self, detector: BaseDetector) -> None:
        """
        Add a detector to the engine at runtime.

        Parameters
        ----------
        detector : BaseDetector
            Any concrete subclass of BaseDetector.
        """
        self.detectors.append(detector)
        logger.info("Registered detector: %s", detector.detector_name)

    def run(self, events: list[LogEventRead]) -> list[AttackIncidentCreate]:
        """
        Run all registered detectors against the event list.

        Parameters
        ----------
        events : list[LogEventRead]
            All log events to analyse.

        Returns
        -------
        list[AttackIncidentCreate]
            All detected attack incidents from all detectors.
            An empty list means no attacks were detected.
        """
        if not events:
            logger.debug("[Engine] No events to analyse")
            return []

        all_incidents: list[AttackIncidentCreate] = []

        for detector in self.detectors:
            try:
                incidents = detector.detect(events)
                count = len(incidents)
                all_incidents.extend(incidents)
                logger.info(
                    "[Engine] %s → %d incident(s)",
                    detector.detector_name, count,
                )
            except Exception as exc:  # noqa: BLE001
                # Isolate detector failures — one broken detector must not
                # prevent the others from running
                logger.error(
                    "[Engine] Detector %s raised an exception: %s",
                    detector.detector_name, exc, exc_info=True,
                )

        logger.info(
            "[Engine] Detection complete: %d events → %d total incident(s)",
            len(events), len(all_incidents),
        )

        # TODO [Part 2]: Apply event correlation and attack-chain reconstruction here
        # TODO [Part 2]: Apply MITRE ATT&CK mapping to each incident here

        return all_incidents

    def detector_names(self) -> list[str]:
        """Return the names of all registered detectors."""
        return [d.detector_name for d in self.detectors]

    def __repr__(self) -> str:
        names = ", ".join(self.detector_names())
        return f"<DetectionEngine detectors=[{names}]>"
