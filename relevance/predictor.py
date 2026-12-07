"""
relevance/predictor.py — Reusable ML Relevance Predictor with safe fallback handling.

Loads a Joblib-serialized relevance classifier, validates its feature schema,
and scores (AttackIncident, LogEvent) candidate pairs.

Failure modes handled gracefully without crashing:
  - Missing model file        → status = MODEL_MISSING
  - Corrupt / invalid artifact → status = MODEL_CORRUPT
  - Feature schema mismatch    → status = SCHEMA_MISMATCH
  - Empty candidate list       → returns []
  - Runtime prediction error   → returns fallback predictions with status = PREDICTION_ERROR
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional, Sequence

import joblib
import pandas as pd

from backend.schemas.schemas import AttackIncidentRead, LogEventRead
from config import settings
from relevance.feature_engineering import (
    FEATURE_NAMES,
    IncidentContext,
    build_incident_context,
    extract_pair_features_batch,
)

logger = logging.getLogger(__name__)


@dataclass
class RelevancePrediction:
    """Prediction output for a single (AttackIncident, LogEvent) pair."""

    incident_id: str
    event_id: str
    relevance_score: Optional[float]
    predicted_label: Optional[int]
    relevance_tier: str  # HIGH_RELEVANCE | REVIEW | LOW_RELEVANCE | UNAVAILABLE
    model_version: Optional[str]
    status: str = "OK"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RelevancePredictor:
    """
    Loads and serves the trained relevance classifier.
    """

    def __init__(
        self,
        model_path: Optional[str | Path] = None,
        *,
        high_threshold: Optional[float] = None,
        low_threshold: Optional[float] = None,
    ) -> None:
        self.model_path = Path(model_path or settings.relevance_model_path)
        self.high_threshold = (
            high_threshold if high_threshold is not None else settings.relevance_high_threshold
        )
        self.low_threshold = (
            low_threshold if low_threshold is not None else settings.relevance_low_threshold
        )

        self._model: Any = None
        self._model_name: Optional[str] = None
        self._model_version: Optional[str] = None
        self._expected_features: list[str] = list(FEATURE_NAMES)
        self._status: str = "UNINITIALIZED"
        self._error: Optional[str] = None

        self._load_model()

    def _load_model(self) -> None:
        if not self.model_path.exists():
            self._status = "MODEL_MISSING"
            self._error = f"Model file not found at {self.model_path}"
            logger.warning("[Predictor] %s", self._error)
            return

        try:
            artifact = joblib.load(self.model_path)
        except Exception as exc:  # noqa: BLE001
            self._status = "MODEL_CORRUPT"
            self._error = f"Failed to load model artifact: {exc}"
            logger.error("[Predictor] %s", self._error)
            return

        if not isinstance(artifact, dict) or "model" not in artifact or "feature_names" not in artifact:
            self._status = "MODEL_CORRUPT"
            self._error = "Artifact missing required 'model' or 'feature_names' keys."
            logger.error("[Predictor] %s", self._error)
            return

        saved_features = list(artifact["feature_names"])
        if saved_features != list(FEATURE_NAMES):
            self._status = "SCHEMA_MISMATCH"
            self._error = (
                f"Feature schema mismatch: model expects {len(saved_features)} features, "
                f"pipeline produces {len(FEATURE_NAMES)}."
            )
            logger.error("[Predictor] %s", self._error)
            return

        self._model = artifact["model"]
        self._model_name = artifact.get("model_name", type(self._model).__name__)
        self._model_version = artifact.get("model_version", "unknown")
        self._expected_features = saved_features
        self._status = "READY"
        self._error = None

    def reload(self) -> dict[str, Any]:
        """Reload the model from disk and return updated status."""
        self._model = None
        self._load_model()
        return self.get_model_status()

    def get_model_status(self) -> dict[str, Any]:
        """Return diagnostic status of the relevance model."""
        return {
            "status": self._status,
            "model_path": str(self.model_path),
            "model_name": self._model_name,
            "model_version": self._model_version,
            "feature_count": len(self._expected_features),
            "high_threshold": self.high_threshold,
            "low_threshold": self.low_threshold,
            "error": self._error,
        }

    def _classify_score(self, score: float) -> tuple[int, str]:
        """Convert probability score into (binary_label, tier) using configured thresholds."""
        if score >= self.high_threshold:
            return 1, "HIGH_RELEVANCE"
        if score >= self.low_threshold:
            return (1 if score >= 0.5 else 0), "REVIEW"
        return 0, "LOW_RELEVANCE"

    def predict_batch(
        self,
        incident: AttackIncidentRead,
        events: Sequence[LogEventRead],
        *,
        features_df: Optional[pd.DataFrame] = None,
        incident_context: Optional[IncidentContext] = None,
    ) -> list[RelevancePrediction]:
        """
        Predict relevance scores for a batch of candidate LogEvents for `incident`.
        Never raises on empty inputs or missing/corrupt models.
        """
        if not events:
            return []

        if self._status != "READY" or self._model is None:
            return [
                RelevancePrediction(
                    incident_id=incident.attack_id,
                    event_id=ev.id,
                    relevance_score=None,
                    predicted_label=None,
                    relevance_tier="UNAVAILABLE",
                    model_version=self._model_version,
                    status=self._status,
                )
                for ev in events
            ]

        try:
            if features_df is None:
                ctx = incident_context or build_incident_context(incident, events)
                df = extract_pair_features_batch(incident, events, incident_context=ctx)
            else:
                df = features_df.copy()

            # Ensure all expected feature columns exist in exact training order
            for col in self._expected_features:
                if col not in df.columns:
                    raise KeyError(f"Missing required feature column: {col}")
            X = df[self._expected_features].fillna(0.0)

            probs = self._model.predict_proba(X)[:, 1]
        except Exception as exc:  # noqa: BLE001
            logger.error("[Predictor] Prediction failed: %s", exc, exc_info=True)
            return [
                RelevancePrediction(
                    incident_id=incident.attack_id,
                    event_id=ev.id,
                    relevance_score=None,
                    predicted_label=None,
                    relevance_tier="UNAVAILABLE",
                    model_version=self._model_version,
                    status="PREDICTION_ERROR",
                )
                for ev in events
            ]

        results: list[RelevancePrediction] = []
        for ev, prob in zip(events, probs):
            score = round(float(prob), 6)
            label, tier = self._classify_score(score)
            results.append(
                RelevancePrediction(
                    incident_id=incident.attack_id,
                    event_id=ev.id,
                    relevance_score=score,
                    predicted_label=label,
                    relevance_tier=tier,
                    model_version=self._model_version,
                    status="OK",
                )
            )
        return results

    def predict_one(
        self,
        incident: AttackIncidentRead,
        event: LogEventRead,
        *,
        features_df: Optional[pd.DataFrame] = None,
    ) -> RelevancePrediction:
        """Convenience wrapper to score a single (AttackIncident, LogEvent) pair."""
        return self.predict_batch(incident, [event], features_df=features_df)[0]
