"""
tests/test_relevance_dataset.py — Unit tests for Part 2 candidate retrieval,
pairwise feature engineering, and leakage-free dataset generation.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.schemas.schemas import AttackIncidentCreate, AttackIncidentRead, LogEventCreate, LogEventRead
from config import EventType, LogSource, Severity
from database import crud
from database.database import Base
from relevance.candidate_retriever import (
    CandidateRetrievalConfig,
    retrieve_candidates,
    retrieve_candidates_from_events,
)
from relevance.dataset_builder import (
    build_and_save_dataset,
    export_candidates_for_labeling,
    generate_synthetic_scenarios,
    import_labeled_events,
    scenarios_to_dataframe,
    split_by_scenario,
)
from relevance.feature_engineering import (
    FEATURE_NAMES,
    IncidentContext,
    extract_pair_features,
    extract_pair_features_batch,
)


def _base_incident() -> AttackIncidentRead:
    return AttackIncidentRead(
        attack_id="inc-001",
        attack_type="SSH_BRUTE_FORCE",
        source_ip="198.51.100.42",
        target_ip="192.168.1.10",
        start_time=datetime(2026, 9, 1, 12, 0, 0),
        end_time=datetime(2026, 9, 1, 12, 2, 0),
        event_count=20,
        severity=Severity.HIGH,
        confidence=0.95,
        explanation="20+ failed SSH logins.",
    )


def _make_ev(
    ev_id: str = "ev-1",
    ts: datetime | None = datetime(2026, 9, 1, 12, 1, 0),
    src_ip: str | None = "198.51.100.42",
    dst_ip: str | None = "192.168.1.10",
    src_port: int | None = 54321,
    dst_port: int | None = 22,
    username: str | None = "root",
    event_type: str = EventType.LOGIN_FAILED,
    protocol: str | None = "SSH",
    severity: str = Severity.MEDIUM,
    message: str | None = "sshd[1234]: Failed password for root from 198.51.100.42 port 54321 ssh2",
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


# ---------------------------------------------------------------------------
# Feature Engineering Edge Cases
# ---------------------------------------------------------------------------

def test_missing_ip_addresses_handled_safely() -> None:
    inc = _base_incident()
    ev = _make_ev(src_ip=None, dst_ip=None)
    feats = extract_pair_features(inc, ev)
    assert feats["source_ip_match"] == 0
    assert feats["destination_ip_match"] == 0
    assert feats["source_to_target_match"] == 0
    assert feats["destination_to_target_match"] == 0
    assert set(feats.keys()) == set(FEATURE_NAMES)


def test_missing_username_handled_safely() -> None:
    inc = _base_incident()
    ev = _make_ev(username=None)
    ctx = IncidentContext(usernames=frozenset({"root"}))
    feats = extract_pair_features(inc, ev, incident_context=ctx)
    assert feats["username_match"] == 0


def test_missing_timestamp_handled_safely() -> None:
    inc = _base_incident()
    ev = _make_ev(ts=None)
    feats = extract_pair_features(inc, ev)
    assert feats["has_valid_timestamps"] == 0
    assert feats["within_attack_window"] == 0
    assert feats["temporal_proximity_score"] == 0.0
    assert feats["time_difference_seconds"] == 0.0
    assert feats["absolute_time_difference"] == 0.0


def test_matching_source_and_target_ip_features() -> None:
    inc = _base_incident()
    ev_match = _make_ev(src_ip="198.51.100.42", dst_ip="192.168.1.10")
    feats = extract_pair_features(inc, ev_match)
    assert feats["source_ip_match"] == 1
    assert feats["destination_ip_match"] == 1
    assert feats["source_to_target_match"] == 0

    # Victim host acting as source (post-compromise outbound/lateral)
    ev_victim_src = _make_ev(ev_id="ev-2", src_ip="192.168.1.10", dst_ip="198.51.100.42")
    feats_v = extract_pair_features(inc, ev_victim_src)
    assert feats_v["source_to_target_match"] == 1
    assert feats_v["destination_to_target_match"] == 1


def test_unrelated_event_features() -> None:
    inc = _base_incident()
    ev = _make_ev(
        src_ip="10.0.0.99",
        dst_ip="10.0.0.5",
        dst_port=443,
        username="alice",
        event_type=EventType.HTTP_REQUEST,
        protocol="HTTP",
        severity=Severity.INFO,
        message='10.0.0.99 - - "GET /index.html HTTP/1.1" 200 1024',
        log_source=LogSource.WEBSERVER,
    )
    feats = extract_pair_features(inc, ev)
    assert feats["source_ip_match"] == 0
    assert feats["destination_ip_match"] == 0
    assert feats["failed_login_indicator"] == 0
    assert feats["suspicious_request_indicator"] == 0


def test_events_outside_time_window() -> None:
    inc = _base_incident()
    ev_before = _make_ev(ev_id="before", ts=inc.start_time - timedelta(minutes=3))
    ev_after = _make_ev(ev_id="after", ts=inc.end_time + timedelta(minutes=8))

    f_before = extract_pair_features(inc, ev_before)
    assert f_before["within_attack_window"] == 0
    assert f_before["event_before_incident"] == 1
    assert f_before["event_after_incident"] == 0
    assert 0.0 < f_before["temporal_proximity_score"] < 1.0

    f_after = extract_pair_features(inc, ev_after)
    assert f_after["within_attack_window"] == 0
    assert f_after["event_before_incident"] == 0
    assert f_after["event_after_incident"] == 1
    assert 0.0 < f_after["temporal_proximity_score"] < 1.0


def test_malicious_payload_in_message_not_executed(tmp_path: Path) -> None:
    marker = tmp_path / "should_not_exist.txt"
    inc = _base_incident()
    ev = _make_ev(
        event_type=EventType.HTTP_ERROR,
        message=f"GET /?q=<script>alert(1)</script>; python -c \"open('{marker}', 'w').write('x')\"",
        log_source=LogSource.WEBSERVER,
    )
    feats = extract_pair_features(inc, ev)
    assert feats["suspicious_request_indicator"] == 1
    assert not marker.exists()


# ---------------------------------------------------------------------------
# Candidate Retrieval Tests
# ---------------------------------------------------------------------------

def test_candidate_retrieval_window_and_entity_matching() -> None:
    inc = _base_incident()
    ev_in = _make_ev(ev_id="in_win", ts=inc.start_time + timedelta(seconds=30), src_ip="10.0.0.5")
    ev_lookback = _make_ev(ev_id="lookback", ts=inc.start_time - timedelta(minutes=4), src_ip="10.0.0.5")
    ev_far_unrelated = _make_ev(ev_id="far_unrel", ts=inc.end_time + timedelta(hours=2), src_ip="10.0.0.5", dst_ip="10.0.0.6")
    ev_far_same_ip = _make_ev(ev_id="far_same_ip", ts=inc.end_time + timedelta(hours=2), src_ip="198.51.100.42")
    ev_missing_ts_match = _make_ev(ev_id="no_ts_match", ts=None, src_ip="198.51.100.42")
    ev_missing_ts_nomatch = _make_ev(ev_id="no_ts_nomatch", ts=None, src_ip="10.0.0.5", dst_ip="10.0.0.6")

    cfg = CandidateRetrievalConfig(lookback_seconds=300, lookahead_seconds=600)
    cands = retrieve_candidates_from_events(
        inc,
        [ev_in, ev_lookback, ev_far_unrelated, ev_far_same_ip, ev_missing_ts_match, ev_missing_ts_nomatch],
        cfg,
    )
    cand_ids = {c.id for c in cands}
    assert "in_win" in cand_ids
    assert "lookback" in cand_ids
    assert "far_same_ip" in cand_ids
    assert "no_ts_match" in cand_ids
    assert "far_unrelated" not in cand_ids
    assert "no_ts_nomatch" not in cand_ids


# ---------------------------------------------------------------------------
# Dataset Generation & Leakage-Free Split Tests
# ---------------------------------------------------------------------------

def test_overlapping_scenarios_and_no_leakage_split() -> None:
    bundles = generate_synthetic_scenarios(scenarios_per_type=5, seed=42)
    df = scenarios_to_dataframe(bundles)
    train_df, val_df, test_df = split_by_scenario(bundles, df, seed=42)

    assert len(train_df) > 0
    assert len(val_df) > 0
    assert len(test_df) > 0

    train_scens = set(train_df["scenario_id"].unique())
    val_scens = set(val_df["scenario_id"].unique())
    test_scens = set(test_df["scenario_id"].unique())

    # Strict zero scenario overlap across splits
    assert train_scens.isdisjoint(val_scens)
    assert train_scens.isdisjoint(test_scens)
    assert val_scens.isdisjoint(test_scens)

    # Both labels (0 and 1) present in all splits
    for split_df in (train_df, val_df, test_df):
        assert set(split_df["relevance_label"].unique()) == {0, 1}
        for col in FEATURE_NAMES:
            assert col in split_df.columns


def test_reproducibility_with_fixed_seed(tmp_path: Path) -> None:
    dir1 = tmp_path / "run1"
    dir2 = tmp_path / "run2"
    p1 = build_and_save_dataset(output_dir=dir1, scenarios_per_type=3, seed=42)
    p2 = build_and_save_dataset(output_dir=dir2, scenarios_per_type=3, seed=42)

    for key in ("train", "val", "test"):
        df1 = pd.read_csv(p1[key])
        df2 = pd.read_csv(p2[key])
        pd.testing.assert_frame_equal(df1, df2)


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


def test_manual_labeling_export_and_import(db_session, tmp_path: Path) -> None:
    ts = datetime(2026, 9, 1, 14, 0, 0)
    crud.create_log_events_bulk(db_session, [
        LogEventCreate(
            id="real-ev-1",
            timestamp=ts,
            source_ip="198.51.100.77",
            destination_ip="192.168.1.50",
            destination_port=22,
            username="root",
            event_type=EventType.LOGIN_FAILED,
            protocol="SSH",
            severity=Severity.MEDIUM,
            message="Failed password for root from 198.51.100.77 port 50001 ssh2",
            log_source=LogSource.SSH,
        ),
        LogEventCreate(
            id="real-ev-2",
            timestamp=ts + timedelta(seconds=10),
            source_ip="10.0.0.8",
            destination_ip="192.168.1.50",
            destination_port=80,
            event_type=EventType.HTTP_REQUEST,
            protocol="HTTP",
            severity=Severity.INFO,
            message='10.0.0.8 - - "GET /home HTTP/1.1" 200 512',
            log_source=LogSource.WEBSERVER,
        ),
    ])
    inc = crud.create_attack_incident(db_session, AttackIncidentCreate(
        attack_id="real-inc-1",
        attack_type="SSH_BRUTE_FORCE",
        source_ip="198.51.100.77",
        target_ip="192.168.1.50",
        start_time=ts - timedelta(seconds=10),
        end_time=ts + timedelta(seconds=30),
        event_count=1,
        severity=Severity.HIGH,
        confidence=0.9,
        explanation="Manual test incident",
    ))

    csv_path = tmp_path / "manual_review.csv"
    count = export_candidates_for_labeling(db_session, inc.attack_id, csv_path)
    assert count == 2
    assert csv_path.exists()

    # Simulate analyst filling in manual_label
    review_df = pd.read_csv(csv_path)
    review_df.loc[review_df["event_id"] == "real-ev-1", "manual_label"] = 1
    review_df.loc[review_df["event_id"] == "real-ev-2", "manual_label"] = 0
    review_df.to_csv(csv_path, index=False)

    labeled_df = import_labeled_events(csv_path)
    assert len(labeled_df) == 2
    assert set(labeled_df["relevance_label"]) == {0, 1}
