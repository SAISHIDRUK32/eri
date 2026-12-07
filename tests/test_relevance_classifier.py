"""
tests/test_relevance_classifier.py — Unit tests for ML relevance training,
prediction, threshold tiers, metadata persistence, and failure handling.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.schemas.schemas import AttackIncidentCreate, AttackIncidentRead, LogEventCreate, LogEventRead
from backend.services.relevance_service import score_incident_relevance
from config import EventType, LogSource, Severity
from database import crud
from database.database import Base
from relevance.dataset_builder import build_and_save_dataset
from relevance.feature_engineering import FEATURE_NAMES
from relevance.predictor import RelevancePredictor
from relevance.trainer import train_relevance_models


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


def test_training_and_metadata_persistence(db_session, tmp_path: Path) -> None:
    ds_dir = tmp_path / "ml"
    build_and_save_dataset(output_dir=ds_dir, scenarios_per_type=4, seed=42)
    model_path = tmp_path / "models" / "rf_test.joblib"

    result = train_relevance_models(
        dataset_dir=ds_dir,
        model_output_path=model_path,
        db=db_session,
    )

    assert result["status"] == "TRAINED"
    assert model_path.exists()
    assert "RandomForestClassifier" in result["test_metrics"]
    assert "RuleBaseline" in result["test_metrics"]

    meta = crud.get_active_relevance_model_metadata(db_session)
    assert meta is not None
    assert meta.model_version == result["model_version"]
    assert meta.is_active is True


def test_insufficient_data_handled_honestly(tmp_path: Path) -> None:
    ds_dir = tmp_path / "small_ml"
    ds_dir.mkdir(parents=True, exist_ok=True)
    cols = ["incident_id", "event_id", "scenario_id"] + list(FEATURE_NAMES) + ["relevance_label"]
    tiny_df = pd.DataFrame([[f"i{i}", f"e{i}", f"s{i}"] + [0] * len(FEATURE_NAMES) + [i % 2] for i in range(4)], columns=cols)
    for split in ("train.csv", "val.csv", "test.csv"):
        tiny_df.to_csv(ds_dir / split, index=False)

    res = train_relevance_models(dataset_dir=ds_dir, model_output_path=tmp_path / "m.joblib")
    assert res["status"] == "INSUFFICIENT_DATA"
    assert not (tmp_path / "m.joblib").exists()


def test_scenario_leakage_rejected(tmp_path: Path) -> None:
    ds_dir = tmp_path / "leak_ml"
    build_and_save_dataset(output_dir=ds_dir, scenarios_per_type=3, seed=42)
    # Introduce scenario_id overlap between train and test
    train_df = pd.read_csv(ds_dir / "train.csv")
    test_df = pd.read_csv(ds_dir / "test.csv")
    test_df.loc[0, "scenario_id"] = train_df.loc[0, "scenario_id"]
    test_df.to_csv(ds_dir / "test.csv", index=False)

    res = train_relevance_models(dataset_dir=ds_dir, model_output_path=tmp_path / "m.joblib")
    assert res["status"] == "INVALID_SPLIT"
    assert "DATA_LEAKAGE_DETECTED" in res["message"]


def test_predictor_failure_modes(tmp_path: Path) -> None:
    inc = AttackIncidentRead(
        attack_id="inc-1",
        attack_type="SSH_BRUTE_FORCE",
        source_ip="198.51.100.10",
        target_ip="192.168.1.10",
        start_time=datetime(2026, 9, 1, 10, 0, 0),
        end_time=datetime(2026, 9, 1, 10, 2, 0),
        event_count=20,
        severity=Severity.HIGH,
        confidence=0.9,
    )
    ev = LogEventRead(
        id="ev-1",
        timestamp=datetime(2026, 9, 1, 10, 1, 0),
        source_ip="198.51.100.10",
        event_type=EventType.LOGIN_FAILED,
        severity=Severity.MEDIUM,
        log_source=LogSource.SSH,
        message="Failed password for root from 198.51.100.10 port 50000 ssh2",
    )

    # 1. Missing model
    p_missing = RelevancePredictor(model_path=tmp_path / "does_not_exist.joblib")
    assert p_missing.get_model_status()["status"] == "MODEL_MISSING"
    assert p_missing.predict_batch(inc, []) == []
    res_missing = p_missing.predict_one(inc, ev)
    assert res_missing.status == "MODEL_MISSING"
    assert res_missing.relevance_score is None
    assert res_missing.relevance_tier == "UNAVAILABLE"

    # 2. Corrupt model
    corrupt_path = tmp_path / "corrupt.joblib"
    corrupt_path.write_text("not a valid joblib pickle", encoding="utf-8")
    p_corrupt = RelevancePredictor(model_path=corrupt_path)
    assert p_corrupt.get_model_status()["status"] == "MODEL_CORRUPT"
    assert p_corrupt.predict_one(inc, ev).relevance_tier == "UNAVAILABLE"

    # 3. Schema mismatch
    mismatch_path = tmp_path / "mismatch.joblib"
    joblib.dump({"model": object(), "feature_names": ["wrong_col"]}, mismatch_path)
    p_mismatch = RelevancePredictor(model_path=mismatch_path)
    assert p_mismatch.get_model_status()["status"] == "SCHEMA_MISMATCH"
    assert p_mismatch.predict_one(inc, ev).status == "SCHEMA_MISMATCH"


def test_predictor_thresholds_and_service_integration(db_session, tmp_path: Path) -> None:
    ds_dir = tmp_path / "ml"
    build_and_save_dataset(output_dir=ds_dir, scenarios_per_type=4, seed=42)
    model_path = tmp_path / "rf.joblib"
    train_relevance_models(dataset_dir=ds_dir, model_output_path=model_path, db=db_session)

    ts = datetime(2026, 9, 1, 15, 0, 0)
    crud.create_log_events_bulk(db_session, [
        LogEventCreate(
            id="srv-ev-rel",
            timestamp=ts + timedelta(seconds=10),
            source_ip="198.51.100.99",
            destination_ip="192.168.1.10",
            destination_port=22,
            username="root",
            event_type=EventType.LOGIN_FAILED,
            protocol="SSH",
            severity=Severity.MEDIUM,
            message="sshd[111]: Failed password for root from 198.51.100.99 port 51000 ssh2",
            log_source=LogSource.SSH,
        ),
        LogEventCreate(
            id="srv-ev-noise",
            timestamp=ts + timedelta(seconds=15),
            source_ip="10.0.0.5",
            destination_ip="10.0.0.8",
            destination_port=80,
            event_type=EventType.HTTP_REQUEST,
            protocol="HTTP",
            severity=Severity.INFO,
            message='10.0.0.5 - - "GET /index.html HTTP/1.1" 200 512',
            log_source=LogSource.WEBSERVER,
        ),
    ])
    inc = crud.create_attack_incident(db_session, AttackIncidentCreate(
        attack_id="srv-inc-1",
        attack_type="SSH_BRUTE_FORCE",
        source_ip="198.51.100.99",
        target_ip="192.168.1.10",
        start_time=ts,
        end_time=ts + timedelta(seconds=60),
        event_count=20,
        severity=Severity.HIGH,
        confidence=0.9,
    ))

    predictor = RelevancePredictor(model_path=model_path, high_threshold=0.70, low_threshold=0.35)
    assert predictor.get_model_status()["status"] == "READY"

    # Missing features DataFrame handled cleanly
    bad_df = pd.DataFrame([{"wrong_feature": 1.0}])
    err_pred = predictor.predict_batch(inc, [LogEventRead(id="x", event_type="UNKNOWN", severity="INFO", log_source="UNKNOWN")], features_df=bad_df)
    assert err_pred[0].status == "PREDICTION_ERROR"

    # Full service run
    out = score_incident_relevance(db_session, inc.attack_id, predictor=predictor, persist=True)
    assert out["candidate_count"] == 2
    preds = {p["event_id"]: p for p in out["predictions"]}
    assert preds["srv-ev-rel"]["relevance_score"] >= 0.70
    assert preds["srv-ev-rel"]["relevance_tier"] == "HIGH_RELEVANCE"
    assert preds["srv-ev-noise"]["relevance_score"] < 0.35
    assert preds["srv-ev-noise"]["relevance_tier"] == "LOW_RELEVANCE"

    # Original LogEvents are preserved (not deleted even when irrelevant)
    stored_logs = crud.get_log_events(db_session)
    assert stored_logs.total == 2
    stored_rel = crud.get_event_relevance_for_attack(db_session, inc.attack_id)
    assert len(stored_rel) == 2
