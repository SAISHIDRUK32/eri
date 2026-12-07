"""
database/models.py — SQLAlchemy ORM models.

Defines LogEvent and AttackIncident tables with proper indexes.
Nullable Part 2 columns are present but unused in Part 1.
"""

import uuid
from datetime import datetime
from sqlalchemy import (
    String, Integer, Float, DateTime, Text, Index, Boolean, ForeignKey, UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from database.database import Base


def _new_uuid() -> str:
    """Generate a new UUID4 string."""
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# LogEvent
# ---------------------------------------------------------------------------

class LogEvent(Base):
    """
    Represents a single normalized log entry stored in the database.

    All fields from the common normalized event schema are represented.
    Fields that cannot be parsed from a given log source are stored as NULL.
    """

    __tablename__ = "log_events"

    # Primary key
    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=_new_uuid, index=True
    )

    # Core event fields
    timestamp: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    source_ip: Mapped[str | None] = mapped_column(String(45), nullable=True)   # max IPv6 len
    destination_ip: Mapped[str | None] = mapped_column(String(45), nullable=True)
    source_port: Mapped[int | None] = mapped_column(Integer, nullable=True)
    destination_port: Mapped[int | None] = mapped_column(Integer, nullable=True)
    username: Mapped[str | None] = mapped_column(String(256), nullable=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, default="UNKNOWN")
    protocol: Mapped[str | None] = mapped_column(String(32), nullable=True)
    severity: Mapped[str] = mapped_column(String(16), nullable=False, default="INFO")
    message: Mapped[str | None] = mapped_column(Text, nullable=True)
    log_source: Mapped[str] = mapped_column(String(64), nullable=False, default="UNKNOWN")

    # Audit
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now()
    )

    # TODO [Part 2]: relevance_score — ML-assigned score indicating event importance
    relevance_score: Mapped[float | None] = mapped_column(Float, nullable=True)

    # TODO [Part 2]: mitre_technique — mapped MITRE ATT&CK technique ID (e.g. T1110)
    mitre_technique: Mapped[str | None] = mapped_column(String(32), nullable=True)

    # Composite indexes for frequently filtered queries
    __table_args__ = (
        Index("ix_log_events_timestamp", "timestamp"),
        Index("ix_log_events_source_ip", "source_ip"),
        Index("ix_log_events_destination_ip", "destination_ip"),
        Index("ix_log_events_event_type", "event_type"),
        Index("ix_log_events_log_source", "log_source"),
        Index("ix_log_events_severity", "severity"),
    )

    def __repr__(self) -> str:
        return (
            f"<LogEvent id={self.id!r} ts={self.timestamp} "
            f"src={self.source_ip} type={self.event_type}>"
        )


# ---------------------------------------------------------------------------
# AttackIncident
# ---------------------------------------------------------------------------

class AttackIncident(Base):
    """
    Represents a detected attack incident produced by a detection rule.

    The explanation field provides a human-readable description of why the
    rule fired, satisfying the 'explainability' requirement for Part 1.
    """

    __tablename__ = "attack_incidents"

    # Primary key
    attack_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=_new_uuid, index=True
    )

    attack_type: Mapped[str] = mapped_column(String(64), nullable=False)
    source_ip: Mapped[str | None] = mapped_column(String(45), nullable=True)
    target_ip: Mapped[str | None] = mapped_column(String(45), nullable=True)
    start_time: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    end_time: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    event_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    severity: Mapped[str] = mapped_column(String(16), nullable=False, default="HIGH")
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    explanation: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Audit
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now()
    )

    # TODO [Part 2]: attack_chain_id — links incidents into a correlated attack chain
    attack_chain_id: Mapped[str | None] = mapped_column(String(36), nullable=True)

    # TODO [Part 2]: mitre_technique — MITRE ATT&CK technique (e.g. T1046 for port scan)
    mitre_technique: Mapped[str | None] = mapped_column(String(32), nullable=True)

    # TODO [Part 2]: ai_summary — LLM-generated incident narrative
    ai_summary: Mapped[str | None] = mapped_column(Text, nullable=True)

    __table_args__ = (
        Index("ix_attack_incidents_attack_type", "attack_type"),
        Index("ix_attack_incidents_source_ip", "source_ip"),
        Index("ix_attack_incidents_created_at", "created_at"),
    )

    def __repr__(self) -> str:
        return (
            f"<AttackIncident id={self.attack_id!r} type={self.attack_type!r} "
            f"src={self.source_ip}>"
        )


# ---------------------------------------------------------------------------
# Part 2: RelevanceModelMetadata
# ---------------------------------------------------------------------------

class RelevanceModelMetadata(Base):
    """
    Stores metadata and evaluation metrics for trained relevance ML models.
    """

    __tablename__ = "relevance_model_metadata"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=_new_uuid, index=True
    )
    model_version: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    algorithm: Mapped[str] = mapped_column(String(64), nullable=False)
    feature_names_json: Mapped[str] = mapped_column(Text, nullable=False)
    hyperparameters_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    metrics_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    train_size: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    val_size: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    test_size: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    high_threshold: Mapped[float] = mapped_column(Float, nullable=False, default=0.70)
    low_threshold: Mapped[float] = mapped_column(Float, nullable=False, default=0.35)
    model_path: Mapped[str] = mapped_column(Text, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    trained_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now()
    )


# ---------------------------------------------------------------------------
# Part 2: EventRelevance
# ---------------------------------------------------------------------------

class EventRelevance(Base):
    """
    Stores ML relevance classification results for an (AttackIncident, LogEvent) pair.
    Preserves all original LogEvent rows regardless of relevance score.
    """

    __tablename__ = "event_relevance"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=_new_uuid, index=True
    )
    attack_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("attack_incidents.attack_id", ondelete="CASCADE"), nullable=False, index=True
    )
    event_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("log_events.id", ondelete="CASCADE"), nullable=False, index=True
    )
    relevance_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    predicted_label: Mapped[int | None] = mapped_column(Integer, nullable=True)
    relevance_tier: Mapped[str] = mapped_column(String(32), nullable=False, default="UNAVAILABLE")
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    shap_explanation_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    scored_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now()
    )

    __table_args__ = (
        Index("ix_event_relevance_attack_event", "attack_id", "event_id"),
    )


# ---------------------------------------------------------------------------
# Part 2: EventCorrelation
# ---------------------------------------------------------------------------

class EventCorrelation(Base):
    """
    Stores directed correlation links between relevant LogEvents within an AttackIncident.
    """

    __tablename__ = "event_correlations"

    correlation_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=_new_uuid, index=True
    )
    attack_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("attack_incidents.attack_id", ondelete="CASCADE"), nullable=False, index=True
    )
    source_event_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("log_events.id", ondelete="CASCADE"), nullable=False, index=True
    )
    target_event_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("log_events.id", ondelete="CASCADE"), nullable=False, index=True
    )
    correlation_score: Mapped[float] = mapped_column(Float, nullable=False)
    correlation_type: Mapped[str] = mapped_column(String(64), nullable=False)
    explanation: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now()
    )

    __table_args__ = (
        UniqueConstraint("attack_id", "source_event_id", "target_event_id", name="uq_corr_attack_src_tgt"),
    )


# ---------------------------------------------------------------------------
# Part 2: AttackTimeline
# ---------------------------------------------------------------------------

class AttackTimeline(Base):
    """
    Stores reconstructed chronological attack timeline entries for an AttackIncident.
    """

    __tablename__ = "attack_timeline"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=_new_uuid, index=True
    )
    attack_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("attack_incidents.attack_id", ondelete="CASCADE"), nullable=False, index=True
    )
    event_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("log_events.id", ondelete="CASCADE"), nullable=False, index=True
    )
    sequence_order: Mapped[int] = mapped_column(Integer, nullable=False)
    timestamp: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    stage: Mapped[str] = mapped_column(String(64), nullable=False)
    mitre_tactic: Mapped[str | None] = mapped_column(String(64), nullable=True)
    stage_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    relevance_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_explanation: Mapped[str | None] = mapped_column(Text, nullable=True)
    timing_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    ordering_uncertain: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    branch_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now()
    )

    __table_args__ = (
        UniqueConstraint("attack_id", "event_id", name="uq_timeline_attack_event"),
    )


# ---------------------------------------------------------------------------
# Part 2: IncidentSummary
# ---------------------------------------------------------------------------

class IncidentSummary(Base):
    """
    Stores deterministic (or optionally AI-enhanced, evidence-validated) post-attack
    incident summaries and structured evidence references.
    """

    __tablename__ = "incident_summaries"

    id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=_new_uuid, index=True
    )
    attack_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("attack_incidents.attack_id", ondelete="CASCADE"), nullable=False, unique=True, index=True
    )
    summary_text: Mapped[str] = mapped_column(Text, nullable=False)
    attack_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    source_ip: Mapped[str | None] = mapped_column(String(45), nullable=True)
    target_ip: Mapped[str | None] = mapped_column(String(45), nullable=True)
    affected_user: Mapped[str | None] = mapped_column(String(256), nullable=True)
    observed_impact: Mapped[str | None] = mapped_column(Text, nullable=True)
    evidence_references_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    uncertainties_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    generation_method: Mapped[str] = mapped_column(
        String(64), nullable=False, default="DETERMINISTIC_TEMPLATE"
    )
    key_indicators_json: Mapped[str] = mapped_column(Text, nullable=False)
    affected_assets_json: Mapped[str] = mapped_column(Text, nullable=False)
    recommended_actions_json: Mapped[str] = mapped_column(Text, nullable=False)
    generated_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, server_default=func.now()
    )
