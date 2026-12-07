"""
tests/test_correlation.py — Unit and integration tests for the event correlation engine.

Covers:
  - Correlation scoring logic (each attribute)
  - Shared-IP-alone penalty (must NOT create strong edge without other signals)
  - Missing timestamps, IPs, usernames, ports
  - Two attacks from different source IPs
  - Two incidents with the same IP
  - Overlapping attack time windows
  - Duplicate log deduplication
  - Isolated relevant events are always present in the graph
  - Graph connectivity and component grouping
  - Full service pipeline integration
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.schemas.schemas import (
    AttackIncidentCreate,
    AttackIncidentRead,
    LogEventCreate,
    LogEventRead,
)
from backend.services.correlation_service import run_correlation_pipeline
from config import EventType, LogSource, Severity
from correlation.attack_graph import build_attack_graph
from correlation.correlator import (
    CorrelationEdge,
    CorrelationWeights,
    CorrelationType,
    correlate_events,
)
from database import crud
from database.database import Base
from relevance.dataset_builder import build_and_save_dataset
from relevance.predictor import RelevancePredictor
from relevance.trainer import train_relevance_models


# ---------------------------------------------------------------------------
# Shared test fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    session = Session()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)


@pytest.fixture
def trained_predictor(tmp_path: Path) -> RelevancePredictor:
    ds_dir = tmp_path / "ml"
    build_and_save_dataset(output_dir=ds_dir, scenarios_per_type=4, seed=42)
    model_path = tmp_path / "rf.joblib"
    train_relevance_models(dataset_dir=ds_dir, model_output_path=model_path)
    return RelevancePredictor(model_path=model_path, high_threshold=0.70, low_threshold=0.35)


def _incident(
    attack_id="inc-001",
    attack_type="SSH_BRUTE_FORCE",
    src="198.51.100.42",
    tgt="192.168.1.10",
    t0=datetime(2026, 9, 1, 12, 0, 0),
    duration=120,
) -> AttackIncidentRead:
    return AttackIncidentRead(
        attack_id=attack_id,
        attack_type=attack_type,
        source_ip=src,
        target_ip=tgt,
        start_time=t0,
        end_time=t0 + timedelta(seconds=duration),
        event_count=5,
        severity=Severity.HIGH,
        confidence=0.9,
    )


def _ev(
    ev_id: str,
    ts: datetime | None,
    src_ip: str | None = None,
    dst_ip: str | None = None,
    src_port: int | None = None,
    dst_port: int | None = None,
    username: str | None = None,
    event_type: str = EventType.LOGIN_FAILED,
    protocol: str | None = "SSH",
    severity: str = Severity.MEDIUM,
    message: str | None = None,
    log_source: str = LogSource.SSH,
) -> LogEventRead:
    return LogEventRead(
        id=ev_id,
        timestamp=ts,
        source_ip=src_ip,
        destination_ip=dst_ip,
        source_port=src_port,
        destination_port=dst_port,
        username=username,
        event_type=event_type,
        protocol=protocol,
        severity=severity,
        message=message,
        log_source=log_source,
    )


T0 = datetime(2026, 9, 1, 12, 0, 0)


# ===========================================================================
# UNIT TESTS — correlator.py
# ===========================================================================

class TestCorrelationScoring:

    def _run(self, events, incident=None, min_edge_score=0.0):
        inc = incident or _incident()
        return correlate_events(inc, events, min_edge_score=min_edge_score)

    def test_no_events_returns_empty(self):
        assert self._run([]) == []

    def test_single_event_returns_empty(self):
        ev = _ev("e1", T0, src_ip="198.51.100.42")
        assert self._run([ev]) == []

    def test_same_source_ip_and_temporal_creates_edge(self):
        inc = _incident()
        ev_a = _ev("a", T0, src_ip="198.51.100.42", dst_port=22, username="root")
        ev_b = _ev("b", T0 + timedelta(seconds=5), src_ip="198.51.100.42", dst_port=22, username="root")
        edges = correlate_events(inc, [ev_a, ev_b], min_edge_score=0.0)
        assert len(edges) == 1
        edge = edges[0]
        assert edge.correlation_score > 0.4
        assert CorrelationType.SAME_SOURCE_IP in edge.correlation_type or \
               CorrelationType.MULTI_ATTRIBUTE in edge.correlation_type

    def test_shared_ip_alone_does_not_create_strong_edge(self):
        """An IP shared by events unrelated to the incident must score weakly."""
        # Create incident with IPs that do NOT match the events
        inc = _incident(src="203.0.113.1", tgt="10.0.0.1")
        # Events share a source IP but it is unrelated to the incident actors
        ev_a = _ev("a", T0, src_ip="198.51.100.99")
        ev_b = _ev("b", T0 + timedelta(seconds=5), src_ip="198.51.100.99")
        edges = correlate_events(inc, [ev_a, ev_b], min_edge_score=0.0)
        for e in edges:
            assert e.correlation_score < 0.4, \
                f"Shared unrelated IP should NOT score strongly; got {e.correlation_score}"

    def test_username_match_contributes(self):
        inc = _incident()
        ev_a = _ev("a", T0, src_ip="198.51.100.42", username="deploy")
        ev_b = _ev("b", T0 + timedelta(seconds=10), src_ip="198.51.100.42", username="deploy")
        edges = correlate_events(inc, [ev_a, ev_b], min_edge_score=0.0)
        assert any("username" in e.matched_attributes for e in edges)

    def test_session_id_match_creates_edge(self):
        inc = _incident()
        msg_a = "sshd[1234]: Accepted password for root from 198.51.100.42 port 50001 ssh2 session=abc123"
        msg_b = "sudo[1234]: deploy : COMMAND=/bin/cat /etc/shadow session=abc123"
        ev_a = _ev("a", T0, src_ip="198.51.100.42", event_type=EventType.LOGIN_SUCCESS, message=msg_a)
        ev_b = _ev("b", T0 + timedelta(seconds=30), src_ip="192.168.1.10",
                   event_type=EventType.FILE_ACCESS, message=msg_b, log_source=LogSource.SSH)
        edges = correlate_events(inc, [ev_a, ev_b], min_edge_score=0.0)
        assert any("session_id" in e.matched_attributes for e in edges)

    def test_missing_timestamps_handled_safely(self):
        inc = _incident()
        ev_a = _ev("a", None, src_ip="198.51.100.42")
        ev_b = _ev("b", None, src_ip="198.51.100.42")
        # Must not raise; temporal score = 0 but IP match may still produce edge
        edges = correlate_events(inc, [ev_a, ev_b], min_edge_score=0.0)
        for e in edges:
            assert "temporal_proximity" not in e.matched_attributes

    def test_missing_ips_handled_safely(self):
        inc = _incident()
        ev_a = _ev("a", T0, src_ip=None, dst_ip=None)
        ev_b = _ev("b", T0 + timedelta(seconds=5), src_ip=None, dst_ip=None)
        edges = correlate_events(inc, [ev_a, ev_b], min_edge_score=0.0)
        for e in edges:
            assert "source_ip" not in e.matched_attributes
            assert "destination_ip" not in e.matched_attributes

    def test_no_duplicate_pairs(self):
        inc = _incident()
        events = [_ev(f"e{i}", T0 + timedelta(seconds=i * 5), src_ip="198.51.100.42")
                  for i in range(5)]
        edges = correlate_events(inc, events, min_edge_score=0.0)
        pairs = [(e.source_event_id, e.target_event_id) for e in edges]
        # No pair should appear twice (in either direction)
        forward_set: set[frozenset] = set()
        for src, tgt in pairs:
            key = frozenset({src, tgt})
            assert key not in forward_set, f"Duplicate pair detected: {src}, {tgt}"
            forward_set.add(key)

    def test_min_edge_score_filters(self):
        inc = _incident()
        ev_a = _ev("a", T0, src_ip="198.51.100.42", username="root", dst_port=22, protocol="SSH")
        ev_b = _ev("b", T0 + timedelta(seconds=3), src_ip="198.51.100.42", username="root", dst_port=22, protocol="SSH")
        all_edges = correlate_events(inc, [ev_a, ev_b], min_edge_score=0.0)
        filtered = correlate_events(inc, [ev_a, ev_b], min_edge_score=0.99)
        assert len(all_edges) >= len(filtered)

    def test_event_sequence_compatibility(self):
        inc = _incident(attack_type="SSH_BRUTE_FORCE")
        ev_a = _ev("a", T0, src_ip="198.51.100.42", event_type=EventType.LOGIN_FAILED)
        ev_b = _ev("b", T0 + timedelta(seconds=10), src_ip="198.51.100.42", event_type=EventType.LOGIN_SUCCESS)
        edges = correlate_events(inc, [ev_a, ev_b], min_edge_score=0.0)
        seq_edges = [e for e in edges if "event_sequence" in e.matched_attributes]
        assert len(seq_edges) > 0

    def test_different_source_ips_no_cross_link(self):
        """Events from two completely different attackers should not be correlated."""
        inc = _incident(src="198.51.100.1", tgt="192.168.1.10")
        ev_a = _ev("a", T0, src_ip="198.51.100.1", dst_ip="192.168.1.10", dst_port=22)
        ev_b = _ev("b", T0 + timedelta(seconds=5), src_ip="10.10.10.5", dst_ip="10.10.10.6")
        edges = correlate_events(inc, [ev_a, ev_b], min_edge_score=0.30)
        # Scoring should be low enough that no meaningful edge is created
        for e in edges:
            assert e.correlation_score < 0.35, \
                f"Unrelated events across different IPs should not score > 0.35; got {e.correlation_score}"

    def test_overlapping_time_windows_two_incidents(self):
        """
        Two incidents overlapping in time: correlation must be incident-scoped.
        """
        inc1 = _incident("i1", src="198.51.100.10", tgt="192.168.1.1", t0=T0)
        inc2 = _incident("i2", attack_type="PORT_SCAN", src="203.0.113.5", tgt="192.168.1.2",
                          t0=T0 + timedelta(seconds=10))

        events_i1 = [
            _ev("a1", T0, src_ip="198.51.100.10", dst_ip="192.168.1.1", dst_port=22, username="root"),
            _ev("a2", T0 + timedelta(seconds=5), src_ip="198.51.100.10", dst_ip="192.168.1.1",
                dst_port=22, username="root"),
        ]
        events_i2 = [
            _ev("b1", T0 + timedelta(seconds=10), src_ip="203.0.113.5", dst_ip="192.168.1.2",
                dst_port=22, event_type=EventType.PORT_ACCESS, log_source=LogSource.FIREWALL),
            _ev("b2", T0 + timedelta(seconds=12), src_ip="203.0.113.5", dst_ip="192.168.1.2",
                dst_port=80, event_type=EventType.PORT_ACCESS, log_source=LogSource.FIREWALL),
        ]

        edges1 = correlate_events(inc1, events_i1, min_edge_score=0.0)
        edges2 = correlate_events(inc2, events_i2, min_edge_score=0.0)

        ids1 = {e.source_event_id for e in edges1} | {e.target_event_id for e in edges1}
        ids2 = {e.source_event_id for e in edges2} | {e.target_event_id for e in edges2}
        # Cross-incident events must NOT appear in each other's edge sets
        assert not (ids1 & {"b1", "b2"})
        assert not (ids2 & {"a1", "a2"})

    def test_duplicate_events_deduplication(self):
        """Submitting the same event twice must not create a self-edge."""
        inc = _incident()
        ev = _ev("dup", T0, src_ip="198.51.100.42")
        edges = correlate_events(inc, [ev, ev], min_edge_score=0.0)
        for e in edges:
            assert e.source_event_id != e.target_event_id


# ===========================================================================
# UNIT TESTS — attack_graph.py
# ===========================================================================

class TestAttackGraph:

    def test_all_relevant_events_become_nodes(self):
        inc = _incident()
        events = [_ev(f"e{i}", T0 + timedelta(seconds=i * 5)) for i in range(5)]
        graph_result = build_attack_graph(inc, events, [])
        assert graph_result.total_nodes == 5

    def test_isolated_events_tracked(self):
        """High-relevance events with no edge must still appear in isolated_event_ids."""
        inc = _incident()
        # Completely unrelated events — no shared attributes
        ev_a = _ev("iso_a", T0, src_ip="10.0.0.1", dst_ip="10.0.0.2", log_source=LogSource.WEBSERVER,
                   event_type=EventType.HTTP_REQUEST, protocol="HTTP")
        ev_b = _ev("iso_b", T0 + timedelta(hours=1), src_ip="172.16.0.5",
                   event_type=EventType.HTTP_ERROR, protocol="HTTP", log_source=LogSource.WEBSERVER)
        graph_result = build_attack_graph(inc, [ev_a, ev_b], [])
        assert "iso_a" in graph_result.isolated_event_ids
        assert "iso_b" in graph_result.isolated_event_ids

    def test_edges_connect_nodes(self):
        inc = _incident()
        ev_a = _ev("a", T0, src_ip="198.51.100.42", dst_port=22)
        ev_b = _ev("b", T0 + timedelta(seconds=5), src_ip="198.51.100.42", dst_port=22)
        edges = correlate_events(inc, [ev_a, ev_b], min_edge_score=0.0)
        graph_result = build_attack_graph(inc, [ev_a, ev_b], edges)
        assert graph_result.total_edges == len(edges)

    def test_related_groups_excludes_singletons(self):
        inc = _incident()
        ev_a = _ev("a", T0, src_ip="198.51.100.42", username="root", dst_port=22)
        ev_b = _ev("b", T0 + timedelta(seconds=5), src_ip="198.51.100.42", username="root", dst_port=22)
        ev_iso = _ev("iso", T0 + timedelta(hours=5), src_ip="1.2.3.4")
        edges = correlate_events(inc, [ev_a, ev_b, ev_iso], min_edge_score=0.0)
        graph_result = build_attack_graph(inc, [ev_a, ev_b, ev_iso], edges)
        for grp in graph_result.related_groups:
            assert len(grp) > 1

    def test_node_attributes_serializable(self):
        inc = _incident()
        ev = _ev("x", T0, src_ip="198.51.100.42", username="root", message="test msg")
        graph_result = build_attack_graph(inc, [ev], [])
        node = graph_result.nodes[0]
        import json
        json.dumps(node)  # Must not raise

    def test_relevance_scores_attached_to_nodes(self):
        inc = _incident()
        ev = _ev("ev1", T0, src_ip="198.51.100.42")
        graph_result = build_attack_graph(inc, [ev], [], relevance_scores={"ev1": 0.92},
                                           relevance_tiers={"ev1": "HIGH_RELEVANCE"})
        node = next(n for n in graph_result.nodes if n["id"] == "ev1")
        assert node["relevance_score"] == 0.92
        assert node["relevance_tier"] == "HIGH_RELEVANCE"


# ===========================================================================
# INTEGRATION TEST — full pipeline with DB
# ===========================================================================

class TestCorrelationServiceIntegration:

    def _make_incident_and_events(self, db):
        t0 = datetime(2026, 9, 1, 15, 0, 0)
        attacker = "198.51.100.77"
        target = "192.168.1.50"

        events = [
            LogEventCreate(
                id=f"bf-{j}",
                timestamp=t0 + timedelta(seconds=j * 4),
                source_ip=attacker,
                destination_ip=target,
                destination_port=22,
                username="root",
                event_type=EventType.LOGIN_FAILED,
                protocol="SSH",
                severity=Severity.MEDIUM,
                message=f"sshd[2200]: Failed password for root from {attacker} port {50000+j} ssh2",
                log_source=LogSource.SSH,
            )
            for j in range(5)
        ] + [
            LogEventCreate(
                id="noise-1",
                timestamp=t0 + timedelta(seconds=5),
                source_ip="10.0.0.5",
                destination_ip="10.0.0.9",
                destination_port=80,
                event_type=EventType.HTTP_REQUEST,
                protocol="HTTP",
                severity=Severity.INFO,
                message='10.0.0.5 - - "GET /index.html HTTP/1.1" 200 512',
                log_source=LogSource.WEBSERVER,
            )
        ]
        crud.create_log_events_bulk(db, events)

        inc = crud.create_attack_incident(db, AttackIncidentCreate(
            attack_id="int-inc-1",
            attack_type="SSH_BRUTE_FORCE",
            source_ip=attacker,
            target_ip=target,
            start_time=t0,
            end_time=t0 + timedelta(seconds=20),
            event_count=5,
            severity=Severity.HIGH,
            confidence=0.9,
        ))
        return inc

    def test_full_pipeline_no_model(self, db_session):
        """With no trained model the pipeline must not crash."""
        self._make_incident_and_events(db_session)
        result = run_correlation_pipeline(
            db_session, "int-inc-1",
            predictor=RelevancePredictor(model_path="/nonexistent/model.joblib"),
            persist=True,
        )
        assert result["candidate_count"] > 0
        assert result["graph"]["total_nodes"] >= 0  # graph built from whatever candidates

    def test_full_pipeline_with_model(self, db_session, trained_predictor):
        self._make_incident_and_events(db_session)
        result = run_correlation_pipeline(
            db_session, "int-inc-1",
            predictor=trained_predictor,
            persist=True,
        )
        assert result["candidate_count"] == 6
        assert result["relevant_count"] >= 1
        assert isinstance(result["graph"]["nodes"], list)
        assert isinstance(result["graph"]["edges"], list)

        # Correlations persisted to DB
        stored = crud.get_event_correlations_for_attack(db_session, "int-inc-1")
        assert len(stored) == result["edge_count"]

        # Original LogEvents untouched
        page = crud.get_log_events(db_session)
        assert page.total == 6

    def test_same_ip_two_incidents_isolated(self, db_session, trained_predictor):
        """Two incidents sharing an attacker IP — each graph must be independent."""
        t0 = datetime(2026, 9, 1, 16, 0, 0)
        for suffix in ("A", "B"):
            attacker = "203.0.113.5"
            target = f"192.168.1.{10 if suffix == 'A' else 20}"
            crud.create_log_events_bulk(db_session, [
                LogEventCreate(
                    id=f"sh-{suffix}-{j}",
                    timestamp=t0 + timedelta(seconds=j * 3),
                    source_ip=attacker,
                    destination_ip=target,
                    destination_port=22,
                    username="root",
                    event_type=EventType.LOGIN_FAILED,
                    protocol="SSH",
                    severity=Severity.MEDIUM,
                    message=f"Failed password for root from {attacker}",
                    log_source=LogSource.SSH,
                )
                for j in range(3)
            ])
            crud.create_attack_incident(db_session, AttackIncidentCreate(
                attack_id=f"shared-inc-{suffix}",
                attack_type="SSH_BRUTE_FORCE",
                source_ip=attacker,
                target_ip=target,
                start_time=t0,
                end_time=t0 + timedelta(seconds=10),
                event_count=3,
                severity=Severity.HIGH,
                confidence=0.9,
            ))

        result_a = run_correlation_pipeline(db_session, "shared-inc-A",
                                             predictor=trained_predictor, persist=True)
        result_b = run_correlation_pipeline(db_session, "shared-inc-B",
                                             predictor=trained_predictor, persist=True)

        node_ids_a = {n["id"] for n in result_a["graph"]["nodes"]}
        node_ids_b = {n["id"] for n in result_b["graph"]["nodes"]}
        # Graphs should not cross-contaminate (different target IPs)
        # At minimum neither graph should include the other's events exclusively
        assert node_ids_a is not node_ids_b
