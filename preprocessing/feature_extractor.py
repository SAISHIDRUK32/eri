"""
preprocessing/feature_extractor.py — Extracts structured features from NormalizedEvent.

Part 1: Returns a simple feature dict used by rule-based detectors.
Part 2: Will return ML-ready feature vectors (TODO stubs below).
"""

from __future__ import annotations
import logging
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from preprocessing.normalizer import NormalizedEvent

logger = logging.getLogger(__name__)


def extract_features(event: "NormalizedEvent") -> dict[str, Any]:
    """
    Extract a flat feature dictionary from a NormalizedEvent.

    Part 1 usage: rule-based detection reads these features directly.
    Part 2 usage: ML models will read additional numeric features here.

    Parameters
    ----------
    event : NormalizedEvent
        A normalized log event.

    Returns
    -------
    dict[str, Any]
        Feature dictionary with keys used by detection rules.
    """
    features: dict[str, Any] = {
        # Identity
        "id":               event.id,
        "log_source":       event.log_source,
        "event_type":       event.event_type,
        "severity":         event.severity,

        # Network
        "source_ip":        event.source_ip,
        "destination_ip":   event.destination_ip,
        "source_port":      event.source_port,
        "destination_port": event.destination_port,
        "protocol":         event.protocol,

        # Auth
        "username":         event.username,

        # Temporal
        "timestamp":        event.timestamp,
        "timestamp_unix":   (
            event.timestamp.timestamp()
            if event.timestamp is not None
            else None
        ),

        # Content
        "message":          event.message,
        "message_length":   len(event.message) if event.message else 0,
    }

    # TODO [Part 2]: Add ML feature extraction here
    #   - TF-IDF on message text
    #   - Time-of-day, day-of-week numeric features
    #   - Port entropy
    #   - Geo-IP country features (requires external DB)
    #   - User-agent fingerprint
    #   - Byte/request ratio anomaly features

    return features


def extract_batch(events: list["NormalizedEvent"]) -> list[dict[str, Any]]:
    """
    Extract features from a list of NormalizedEvents.

    Parameters
    ----------
    events : list[NormalizedEvent]
        Batch of normalized events.

    Returns
    -------
    list[dict[str, Any]]
        List of feature dictionaries, one per event.
    """
    return [extract_features(e) for e in events]


# ---------------------------------------------------------------------------
# Part 2 stubs — do NOT implement, leave as interface placeholders
# ---------------------------------------------------------------------------

def extract_ml_features(event: "NormalizedEvent") -> dict[str, Any]:
    """
    TODO [Part 2]: Extract ML-ready numeric feature vector.

    Will be used by the relevance classifier to assign an importance score
    to each log event, enabling intelligent post-attack filtering.

    Raises
    ------
    NotImplementedError
        Always — not implemented in Part 1.
    """
    raise NotImplementedError(
        "ML feature extraction is reserved for Part 2. "
        "Use extract_features() for rule-based detection."
    )


def score_relevance(event: "NormalizedEvent") -> float:
    """
    TODO [Part 2]: Return an ML-predicted relevance score in [0.0, 1.0].

    0.0 = completely irrelevant background noise
    1.0 = highly relevant to an ongoing/past attack

    Raises
    ------
    NotImplementedError
        Always — not implemented in Part 1.
    """
    raise NotImplementedError(
        "Relevance scoring is reserved for Part 2. "
        "Part 1 uses rule-based detection only."
    )
