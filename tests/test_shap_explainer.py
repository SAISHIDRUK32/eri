"""
tests/test_shap_explainer.py — Unit and integration tests for SHAP explainability.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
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
from backend.services.relevance_service import score_incident_relevance
from config import EventType, LogSource, Severity
from database import crud
from database.database import Base
from explainability.shap_explainer import (
    SHAP_EXPLANATION_DISCLAIMER,
    aggregate_shap_importance,
    build_event_contribution_plot,
    build_shap_summary_plot,
    explain_event_relevance,
    explain_events_batch,
    explain_incident_shap,
    get_feature_label,
)
from relevance.dataset_builder import build_and_save_dataset
from relevance.feature_engineering import FEATURE_NAMES, extract_pair_features_batch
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


@pytest.fixture
def trained_rf_predictor(tmp_path: Path) -> RelevancePredictor:
    ds_dir = tmp_path / "ml"
    build_and_save_dataset(output_dir=ds_dir, scenarios_per_type=4, seed=42)
    model_path = tmp_path / "rf_shap.joblib"
    train_relevance_models(dataset_dir=ds_dir, model_output_path=model_path)
    return RelevancePredictor(model_path=model_path, high_threshold=0.70, low_threshold=0.35)


def _sample_incident(t0: datetime) -> AttackIncidentRead:
    return AttackIncidentRead(
        attack_id="inc-shap-1",
        attack_type="SSH_BRUTE_FORCE",
        source_ip="198.51.100.77",
        target_ip="192.168.1.50",
        start_time=t0,
        end_time=t0 + timedelta(seconds=60),
        event_count=20,
        severity=Severity.HIGH,
        confidence=0.95,
    )


def _sample_events(t0: datetime) -> list[LogEventRead]:
    return [
        LogEventRead(
            id="ev-rel-1",
            timestamp=t0 + timedelta(seconds=10),
            source_ip="198.51.100.77",
            destination_ip="192.168.1.50",
            destination_port=22,
            username="root",
            event_type=EventType.LOGIN_FAILED,
            protocol="SSH",
            severity=Severity.MEDIUM,
            log_source=LogSource.SSH,
            message="Failed password for root from 198.51.100.77 port 51000 ssh2",
        ),
        LogEventRead(
            id="ev-irrel-2",
            timestamp=t0 + timedelta(seconds=20),
            source_ip="10.0.0.99",
            destination_ip="192.168.1.200",
            destination_port=80,
            event_type=EventType.HTTP_REQUEST,
            protocol="HTTP",
            severity=Severity.INFO,
            log_source=LogSource.WEBSERVER,
            message="GET /index.html HTTP/1.1 200",
        ),
    ]


def test_feature_label_formatting() -> None:
    assert "source IP" in get_feature_label("source_ip_match")
    assert "LOGIN_FAILED" in get_feature_label("event_type_LOGIN_FAILED")
    assert "HIGH" in get_feature_label("severity_HIGH")
    assert "SSH" in get_feature_label("log_source_SSH")


def test_explain_single_event_random_forest(trained_rf_predictor: RelevancePredictor) -> None:
    t0 = datetime(2026, 9, 1, 10, 0, 0)
    inc = _sample_incident(t0)
    events = _sample_events(t0)

    exp = explain_event_relevance(trained_rf_predictor, inc, events[0], top_n=5)
    assert exp["status"] == "OK"
    assert exp["event_id"] == "ev-rel-1"
    assert exp["incident_id"] == "inc-shap-1"
    assert isinstance(exp["base_value"], float)
    assert 1 <= len(exp["explanations"]) <= 5

    # Sorted by descending |shap_value|
    abs_vals = [item["abs_shap"] for item in exp["explanations"]]
    assert abs_vals == sorted(abs_vals, reverse=True)
    for item in exp["explanations"]:
        assert item["direction"] in ("INCREASES_RELEVANCE", "DECREASES_RELEVANCE", "NEUTRAL")
        assert item["feature"] in FEATURE_NAMES
    assert isinstance(exp["summary_text"], str) and len(exp["summary_text"]) > 0


def test_explain_events_batch_and_aggregate(trained_rf_predictor: RelevancePredictor) -> None:
    t0 = datetime(2026, 9, 1, 10, 0, 0)
    inc = _sample_incident(t0)
    events = _sample_events(t0)

    assert explain_events_batch(trained_rf_predictor, inc, []) == []

    batch = explain_events_batch(trained_rf_predictor, inc, events, top_n=6)
    assert len(batch) == 2
    assert [b["event_id"] for b in batch] == ["ev-rel-1", "ev-irrel-2"]
    assert all(b["status"] == "OK" for b in batch)

    agg = aggregate_shap_importance(batch, top_n=5)
    assert len(agg) > 0
    assert len(agg) <= 5
    mean_abs = [a["mean_abs_shap"] for a in agg]
    assert mean_abs == sorted(mean_abs, reverse=True)


def test_explain_linear_pipeline_model(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ml_lin"
    build_and_save_dataset(output_dir=ds_dir, scenarios_per_type=3, seed=42)
    train_df = pd.read_csv(ds_dir / "train.csv")
    X = train_df[list(FEATURE_NAMES)].fillna(0.0)
    y = train_df["relevance_label"].astype(int)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)),
    ])
    pipe.fit(X, y)

    model_path = tmp_path / "linear.joblib"
    joblib.dump(
        {
            "model": pipe,
            "model_name": "LogisticRegression",
            "model_version": "logreg_test_v1",
            "feature_names": list(FEATURE_NAMES),
        },
        model_path,
    )
    predictor = RelevancePredictor(model_path=model_path)

    t0 = datetime(2026, 9, 1, 10, 0, 0)
    inc = _sample_incident(t0)
    events = _sample_events(t0)
    batch = explain_events_batch(predictor, inc, events, top_n=4)
    assert len(batch) == 2
    assert all(b["status"] == "OK" for b in batch)
    assert all(1 <= len(b["explanations"]) <= 4 for b in batch)


def test_missing_and_corrupt_model_graceful(tmp_path: Path) -> None:
    t0 = datetime(2026, 9, 1, 10, 0, 0)
    inc = _sample_incident(t0)
    events = _sample_events(t0)

    missing_pred = RelevancePredictor(model_path=tmp_path / "absent.joblib")
    out_missing = explain_event_relevance(missing_pred, inc, events[0])
    assert out_missing["status"] == "MODEL_MISSING"
    assert out_missing["explanations"] == []

    bad_path = tmp_path / "corrupt.joblib"
    bad_path.write_text("not a joblib archive", encoding="utf-8")
    corrupt_pred = RelevancePredictor(model_path=bad_path)
    out_corrupt = explain_events_batch(corrupt_pred, inc, events)
    assert all(item["status"] == "MODEL_CORRUPT" and item["explanations"] == [] for item in out_corrupt)


def test_shap_persisted_in_event_relevance(
    db_session,
    trained_rf_predictor: RelevancePredictor,
) -> None:
    t0 = datetime(2026, 9, 1, 14, 0, 0)
    crud.create_log_events_bulk(
        db_session,
        [
            LogEventCreate(
                id="ev-db-1",
                timestamp=t0 + timedelta(seconds=5),
                source_ip="198.51.100.77",
                destination_ip="192.168.1.50",
                destination_port=22,
                username="root",
                event_type=EventType.LOGIN_FAILED,
                protocol="SSH",
                severity=Severity.MEDIUM,
                log_source=LogSource.SSH,
                message="Failed password for root from 198.51.100.77 port 51000 ssh2",
            ),
            LogEventCreate(
                id="ev-db-2",
                timestamp=t0 + timedelta(seconds=15),
                source_ip="198.51.100.77",
                destination_ip="192.168.1.50",
                destination_port=22,
                username="root",
                event_type=EventType.LOGIN_SUCCESS,
                protocol="SSH",
                severity=Severity.HIGH,
                log_source=LogSource.SSH,
                message="Accepted password for root from 198.51.100.77 port 51001 ssh2",
            ),
        ],
    )
    inc = crud.create_attack_incident(
        db_session,
        AttackIncidentCreate(
            attack_id="inc-db-shap-1",
            attack_type="SSH_BRUTE_FORCE",
            source_ip="198.51.100.77",
            target_ip="192.168.1.50",
            start_time=t0,
            end_time=t0 + timedelta(seconds=60),
            event_count=20,
            severity=Severity.HIGH,
            confidence=0.95,
        ),
    )

    rel_out = score_incident_relevance(
        db_session,
        inc.attack_id,
        predictor=trained_rf_predictor,
        persist=True,
        include_shap=True,
        shap_top_n=5,
    )
    assert len(rel_out["shap_global_importance"]) > 0
    assert "shap_explanation" in rel_out["predictions"][0]

    stored_rows = crud.get_event_relevance_for_attack(db_session, inc.attack_id)
    assert len(stored_rows) == 2
    for row in stored_rows:
        assert row.shap_explanation_json is not None
        parsed = json.loads(row.shap_explanation_json)
        assert parsed["status"] == "OK"
        assert len(parsed["explanations"]) <= 5

    # Verify correlation pipeline also preserves & populates SHAP explanations
    corr_out = run_correlation_pipeline(
        db_session,
        inc.attack_id,
        predictor=trained_rf_predictor,
        persist=True,
        include_shap=True,
    )
    assert len(corr_out["shap_global_importance"]) > 0


def test_incident_shap_and_plotly_visualizations(trained_rf_predictor: RelevancePredictor) -> None:
    t0 = datetime(2026, 9, 1, 10, 0, 0)
    inc = _sample_incident(t0)
    events = _sample_events(t0)

    preds = trained_rf_predictor.predict_batch(inc, events)
    assert preds[0].relevance_score > preds[1].relevance_score

    inc_shap = explain_incident_shap(trained_rf_predictor, inc, events, top_n=6)
    assert inc_shap["status"] == "OK"
    assert inc_shap["disclaimer"] == SHAP_EXPLANATION_DISCLAIMER
    assert len(inc_shap["global_feature_importance"]) > 0
    assert len(inc_shap["summary_plot_data"]) > 0
    assert "SHAP" in inc_shap["incident_explanation_text"]

    # High-confidence relevant event vs low-confidence irrelevant event both have disclaimers
    assert inc_shap["per_event_explanations"][0]["disclaimer"] == SHAP_EXPLANATION_DISCLAIMER
    assert inc_shap["per_event_explanations"][1]["disclaimer"] == SHAP_EXPLANATION_DISCLAIMER

    fig_summary = build_shap_summary_plot(inc_shap)
    fig_event = build_event_contribution_plot(inc_shap["per_event_explanations"][0])
    assert len(fig_summary.data) == 1
    assert len(fig_event.data) == 1
