"""
relevance/trainer.py — ML Relevance Classifier training & evaluation pipeline.

Trains and compares:
  1. RandomForestClassifier (primary)
  2. XGBClassifier (optional comparison)
  3. LogisticRegression baseline (scaled)
  4. Simple rule-based relevance baseline

Enforces scenario-based group splits (zero data leakage), tunes/selects strictly
on the validation split, reports honest evaluation metrics on the held-out test
split, serializes the winning model with Joblib, and persists metadata to SQLite.

Usage:
    python -m relevance.trainer
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sqlalchemy.orm import Session
from xgboost import XGBClassifier

from config import ML_DIR, settings
from database import crud
from database.database import SessionLocal, init_db
from relevance.dataset_builder import TARGET_COLUMN
from relevance.feature_engineering import FEATURE_NAMES

logger = logging.getLogger(__name__)


@dataclass
class EvaluationMetrics:
    """Evaluation metrics computed on a dataset split."""

    accuracy: float
    precision: float
    recall: float
    f1_score: float
    pr_auc: float
    confusion_matrix: list[list[int]]
    support_positive: int
    support_negative: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> EvaluationMetrics:
    """Compute classification metrics with zero-division safety."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return EvaluationMetrics(
        accuracy=round(float(accuracy_score(y_true, y_pred)), 4),
        precision=round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        recall=round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        f1_score=round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        pr_auc=round(float(average_precision_score(y_true, y_prob)), 4),
        confusion_matrix=cm.tolist(),
        support_positive=int((y_true == 1).sum()),
        support_negative=int((y_true == 0).sum()),
    )


def evaluate_rule_baseline(X: pd.DataFrame, y_true: np.ndarray) -> EvaluationMetrics:
    """
    Simple rule-based baseline for comparison:
    Relevant iff event is inside the attack window AND matches source, target, or cross IP.
    """
    ip_match = (
        (X["source_ip_match"] == 1)
        | (X["destination_ip_match"] == 1)
        | (X["source_to_target_match"] == 1)
    )
    rule_pred = ((X["within_attack_window"] == 1) & ip_match).astype(int).to_numpy()
    rule_prob = rule_pred.astype(float)
    return compute_metrics(y_true, rule_pred, rule_prob)


def analyze_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: tuple[float, ...] = (0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80),
) -> list[dict[str, float]]:
    """Evaluate precision/recall/F1 trade-off across candidate probability thresholds."""
    results: list[dict[str, float]] = []
    for thr in thresholds:
        preds = (y_prob >= thr).astype(int)
        results.append({
            "threshold": thr,
            "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        })
    return results


def _validate_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Optional[str]:
    """
    Verify feature schema, scenario-level non-overlap (anti-leakage),
    and data sufficiency. Returns an error/status message or None if valid.
    """
    required_cols = set(FEATURE_NAMES) | {TARGET_COLUMN, "scenario_id"}
    for name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        missing = required_cols - set(df.columns)
        if missing:
            return f"Split '{name}' is missing required columns: {sorted(missing)}"
        if len(df) < 10:
            return f"INSUFFICIENT_DATA: '{name}' split has only {len(df)} rows (minimum 10 required)."
        if df[TARGET_COLUMN].nunique() < 2:
            return f"INSUFFICIENT_DATA: '{name}' split contains only one class; cannot evaluate."

    train_s = set(train_df["scenario_id"].unique())
    val_s = set(val_df["scenario_id"].unique())
    test_s = set(test_df["scenario_id"].unique())
    if (train_s & val_s) or (train_s & test_s) or (val_s & test_s):
        return "DATA_LEAKAGE_DETECTED: scenario_id overlaps across train/val/test splits."

    return None


def train_relevance_models(
    *,
    dataset_dir: Path = ML_DIR,
    model_output_path: Optional[Path] = None,
    db: Optional[Session] = None,
    high_threshold: float = settings.relevance_high_threshold,
    low_threshold: float = settings.relevance_low_threshold,
    random_state: int = settings.ml_random_seed,
) -> dict[str, Any]:
    """
    Train Random Forest, XGBoost, and Logistic Regression classifiers on
    `train.csv`, select the best model on `val.csv`, evaluate once on `test.csv`,
    save the winning artifact via Joblib, and store metadata in the database.
    """
    train_path = dataset_dir / "train.csv"
    val_path = dataset_dir / "val.csv"
    test_path = dataset_dir / "test.csv"

    for p in (train_path, val_path, test_path):
        if not p.exists():
            return {
                "status": "DATASET_MISSING",
                "message": f"Required dataset split not found: {p}",
            }

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    validation_err = _validate_splits(train_df, val_df, test_df)
    if validation_err is not None:
        logger.warning("[Trainer] %s", validation_err)
        return {
            "status": "INSUFFICIENT_DATA" if validation_err.startswith("INSUFFICIENT_DATA") else "INVALID_SPLIT",
            "message": validation_err,
        }

    feature_cols = list(FEATURE_NAMES)
    X_train, y_train = train_df[feature_cols], train_df[TARGET_COLUMN].to_numpy(dtype=int)
    X_val, y_val = val_df[feature_cols], val_df[TARGET_COLUMN].to_numpy(dtype=int)
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COLUMN].to_numpy(dtype=int)

    pos_count = max(1, int((y_train == 1).sum()))
    neg_count = max(1, int((y_train == 0).sum()))
    scale_pos_weight = neg_count / pos_count

    rf_params = {
        "n_estimators": settings.rf_n_estimators,
        "max_depth": settings.rf_max_depth,
        "min_samples_leaf": settings.rf_min_samples_leaf,
        "class_weight": settings.rf_class_weight,
        "random_state": random_state,
        "n_jobs": -1,
    }
    xgb_params = {
        "n_estimators": 150,
        "max_depth": 5,
        "learning_rate": 0.1,
        "scale_pos_weight": round(scale_pos_weight, 4),
        "eval_metric": "logloss",
        "random_state": random_state,
    }

    candidates: dict[str, tuple[Any, dict[str, Any]]] = {
        "RandomForestClassifier": (RandomForestClassifier(**rf_params), rf_params),
        "XGBClassifier": (XGBClassifier(**xgb_params), xgb_params),
        "LogisticRegression": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_state)),
            ]),
            {"class_weight": "balanced", "max_iter": 1000, "random_state": random_state},
        ),
    }

    val_results: dict[str, dict[str, Any]] = {}
    fitted_models: dict[str, Any] = {}

    for name, (estimator, _) in candidates.items():
        estimator.fit(X_train, y_train)
        fitted_models[name] = estimator
        val_prob = estimator.predict_proba(X_val)[:, 1]
        val_pred = (val_prob >= 0.5).astype(int)
        val_results[name] = compute_metrics(y_val, val_pred, val_prob).to_dict()

    val_results["RuleBaseline"] = evaluate_rule_baseline(X_val, y_val).to_dict()

    # Select best ML model on validation recall + F1 + PR-AUC (preferring RandomForest on tie)
    ml_names = ["RandomForestClassifier", "XGBClassifier", "LogisticRegression"]
    best_name = max(
        ml_names,
        key=lambda n: (
            val_results[n]["f1_score"],
            val_results[n]["recall"],
            val_results[n]["pr_auc"],
            1 if n == "RandomForestClassifier" else 0,
        ),
    )
    best_model = fitted_models[best_name]
    best_params = candidates[best_name][1]

    # Threshold trade-off analysis strictly on validation set
    best_val_prob = best_model.predict_proba(X_val)[:, 1]
    threshold_analysis = analyze_thresholds(y_val, best_val_prob)

    # Final held-out test evaluation (evaluated once, never used for tuning)
    test_results: dict[str, dict[str, Any]] = {}
    for name, est in fitted_models.items():
        t_prob = est.predict_proba(X_test)[:, 1]
        t_pred = (t_prob >= 0.5).astype(int)
        test_results[name] = compute_metrics(y_test, t_pred, t_prob).to_dict()
    test_results["RuleBaseline"] = evaluate_rule_baseline(X_test, y_test).to_dict()

    trained_at = datetime.now(timezone.utc).isoformat()
    model_version = f"{best_name.lower()}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"

    out_path = Path(model_output_path or settings.relevance_model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": best_model,
        "model_name": best_name,
        "model_version": model_version,
        "feature_names": feature_cols,
        "hyperparameters": best_params,
        "trained_at": trained_at,
        "high_threshold": high_threshold,
        "low_threshold": low_threshold,
        "val_metrics": val_results[best_name],
        "test_metrics": test_results[best_name],
    }
    joblib.dump(artifact, out_path)
    logger.info("[Trainer] Saved %s (%s) to %s", best_name, model_version, out_path)

    if db is not None:
        crud.save_relevance_model_metadata(
            db,
            model_version=model_version,
            algorithm=best_name,
            feature_names_json=json.dumps(feature_cols),
            hyperparameters_json=json.dumps(best_params, default=str),
            metrics_json=json.dumps({"validation": val_results, "test": test_results}),
            train_size=len(train_df),
            val_size=len(val_df),
            test_size=len(test_df),
            high_threshold=high_threshold,
            low_threshold=low_threshold,
            model_path=str(out_path),
            is_active=True,
        )

    return {
        "status": "TRAINED",
        "selected_model": best_name,
        "model_version": model_version,
        "model_path": str(out_path),
        "train_size": len(train_df),
        "val_size": len(val_df),
        "test_size": len(test_df),
        "high_threshold": high_threshold,
        "low_threshold": low_threshold,
        "validation_metrics": val_results,
        "test_metrics": test_results,
        "threshold_analysis": threshold_analysis,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    init_db()
    db = SessionLocal()
    try:
        summary = train_relevance_models(db=db)
        print(json.dumps(summary, indent=2))
    finally:
        db.close()


if __name__ == "__main__":
    main()
