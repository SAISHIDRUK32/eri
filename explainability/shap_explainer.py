"""
explainability/shap_explainer.py — SHAP feature attribution for ML relevance classification.

Explains why the relevance classifier predicted a given LogEvent as relevant
or irrelevant to a specific AttackIncident.

Supports:
  - TreeExplainer for tree ensembles (RandomForest, XGBoost, etc.)
  - LinearExplainer / KernelExplainer fallback for linear or pipeline models
  - Graceful handling of missing, corrupt, or unready models
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from backend.schemas.schemas import AttackIncidentRead, LogEventRead
from config import settings
from relevance.feature_engineering import (
    FEATURE_NAMES,
    IncidentContext,
    build_incident_context,
    extract_pair_features_batch,
)
from relevance.predictor import RelevancePredictor

logger = logging.getLogger(__name__)

SHAP_EXPLANATION_DISCLAIMER: str = (
    "SHAP values explain how observable features influenced the ML model's relevance "
    "score for this incident; a high relevance score or SHAP contribution is not "
    "independent proof that an event was malicious."
)


# ---------------------------------------------------------------------------
# Human-readable feature descriptions
# ---------------------------------------------------------------------------

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "time_difference_seconds": "Signed time offset from incident start (s)",
    "absolute_time_difference": "Absolute time distance from incident (s)",
    "within_attack_window": "Occurred inside incident time window",
    "temporal_proximity_score": "Exponential temporal proximity score",
    "event_before_incident": "Occurred before incident start",
    "event_after_incident": "Occurred after incident end",
    "has_valid_timestamps": "Valid timestamps present on pair",
    "source_ip_match": "Event source IP matches incident source IP",
    "destination_ip_match": "Event destination IP matches incident target IP",
    "source_to_target_match": "Event source IP matches incident target IP (lateral/reverse)",
    "destination_to_target_match": "Event destination IP matches incident source IP (return traffic)",
    "source_port_match": "Event source port matches incident context ports",
    "destination_port_match": "Event destination port matches expected attack/target ports",
    "protocol_match": "Protocol matches expected incident protocol",
    "username_match": "Username appears in incident context",
    "session_id_match": "Session ID matches incident context",
    "process_id_match": "Process ID matches incident context",
    "event_severity_numeric": "Event severity level (numeric)",
    "event_frequency": "Frequency of (source IP, event type) in candidate window",
    "repeated_event_indicator": "Repeated (source IP, event type) activity",
    "failed_login_indicator": "Authentication failure indicator",
    "successful_login_indicator": "Successful login / session opened indicator",
    "suspicious_request_indicator": "Suspicious web payload indicator",
    "privilege_command_indicator": "Privilege escalation / sudo command indicator",
    "file_access_indicator": "Sensitive file access indicator",
    "connection_indicator": "Network connection / port probe indicator",
}


def get_feature_label(feature_name: str) -> str:
    """Return a concise human-readable label for a model feature."""
    if feature_name in FEATURE_DESCRIPTIONS:
        return FEATURE_DESCRIPTIONS[feature_name]
    if feature_name.startswith("event_type_"):
        return f"Event type is {feature_name.removeprefix('event_type_')}"
    if feature_name.startswith("severity_"):
        return f"Event severity is {feature_name.removeprefix('severity_')}"
    if feature_name.startswith("log_source_"):
        return f"Log source is {feature_name.removeprefix('log_source_')}"
    return feature_name.replace("_", " ").capitalize()


# ---------------------------------------------------------------------------
# Internal SHAP computation helpers
# ---------------------------------------------------------------------------

def _unwrap_positive_class(
    shap_values: Any,
    expected_value: Any,
    n_samples: int,
    n_features: int,
) -> tuple[np.ndarray, float]:
    """
    Normalize SHAP outputs across library versions and model families
    to a 2D array `(n_samples, n_features)` for the positive (relevant=1) class
    and a float `base_value`.
    """
    # Normalize expected_value
    if isinstance(expected_value, (list, tuple, np.ndarray)):
        ev_arr = np.asarray(expected_value, dtype=float).ravel()
        base_val = float(ev_arr[1]) if ev_arr.size >= 2 else float(ev_arr[0])
    else:
        base_val = float(expected_value)

    # Normalize shap_values
    if isinstance(shap_values, list):
        # Older SHAP returns [class0_2d, class1_2d] for binary classification
        arr = np.asarray(shap_values[1] if len(shap_values) >= 2 else shap_values[0], dtype=float)
    else:
        arr = np.asarray(shap_values, dtype=float)

    if arr.ndim == 3:
        # Newer SHAP returns (n_samples, n_features, n_classes)
        class_idx = 1 if arr.shape[2] >= 2 else 0
        arr = arr[:, :, class_idx]
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)

    if arr.shape != (n_samples, n_features):
        arr = arr.reshape(n_samples, n_features)

    return arr, base_val


def _compute_shap_matrix(
    model: Any,
    X: pd.DataFrame,
) -> tuple[np.ndarray, float]:
    """
    Compute class-1 SHAP values for feature matrix `X` using the appropriate explainer.
    Imports `shap` lazily to avoid slow import cost during app startup.
    """
    import shap  # noqa: PLC0415

    n_samples, n_features = X.shape

    # 1. Tree-based classifiers (RandomForest, XGBoost, ExtraTrees, DecisionTree)
    tree_types = ("Forest", "Tree", "XGB", "GradientBoosting", "LGBM")
    model_cls_name = type(model).__name__
    if any(tok in model_cls_name for tok in tree_types):
        explainer = shap.TreeExplainer(model)
        raw_sv = explainer.shap_values(X, check_additivity=False)
        return _unwrap_positive_class(raw_sv, explainer.expected_value, n_samples, n_features)

    # 2. scikit-learn Pipeline (e.g. StandardScaler -> LogisticRegression)
    if hasattr(model, "named_steps"):
        steps = list(model.named_steps.values())
        if len(steps) >= 2 and hasattr(steps[-1], "coef_"):
            # Transform through all preprocessing steps except final estimator
            X_trans = X.values
            for step in steps[:-1]:
                X_trans = step.transform(X_trans)
            bg = np.zeros((1, X_trans.shape[1]), dtype=float)
            explainer = shap.LinearExplainer(steps[-1], bg)
            raw_sv = explainer.shap_values(X_trans)
            return _unwrap_positive_class(raw_sv, explainer.expected_value, n_samples, n_features)

    # 3. Standalone linear estimator
    if hasattr(model, "coef_"):
        bg = np.zeros((1, n_features), dtype=float)
        explainer = shap.LinearExplainer(model, bg)
        raw_sv = explainer.shap_values(X)
        return _unwrap_positive_class(raw_sv, explainer.expected_value, n_samples, n_features)

    # 4. Model-agnostic KernelExplainer fallback (works for any predict_proba model)
    bg_rows = min(len(X), settings.shap_background_samples)
    background = shap.kmeans(X, min(5, bg_rows)) if bg_rows >= 5 else X.iloc[:bg_rows]

    def _predict_pos(data: Any) -> np.ndarray:
        df_in = pd.DataFrame(data, columns=list(X.columns))
        return model.predict_proba(df_in)[:, 1]

    explainer = shap.KernelExplainer(_predict_pos, background)
    raw_sv = explainer.shap_values(X, silent=True)
    return _unwrap_positive_class(raw_sv, explainer.expected_value, n_samples, n_features)


def _format_summary_text(contributions: list[dict[str, Any]]) -> str:
    """Build a concise factual explanation string from top SHAP contributions."""
    positives = [c for c in contributions if c["shap_value"] > 0.005]
    negatives = [c for c in contributions if c["shap_value"] < -0.005]

    parts: list[str] = []
    if positives:
        pos_str = ", ".join(
            f"{c['label']} ({c['shap_value']:+.3f})" for c in positives[:3]
        )
        parts.append(f"Supporting signals: {pos_str}")
    if negatives:
        neg_str = ", ".join(
            f"{c['label']} ({c['shap_value']:+.3f})" for c in negatives[:2]
        )
        parts.append(f"Counter-signals: {neg_str}")

    if not parts:
        return "Model relied weakly on baseline feature priors with no dominant single signal."
    return ". ".join(parts) + "."


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def explain_events_batch(
    predictor: RelevancePredictor,
    incident: AttackIncidentRead,
    events: Sequence[LogEventRead],
    *,
    features_df: Optional[pd.DataFrame] = None,
    incident_context: Optional[IncidentContext] = None,
    top_n: Optional[int] = None,
) -> list[dict[str, Any]]:
    """
    Compute per-event SHAP feature attributions for a batch of candidate LogEvents
    scored against `incident`.

    Never raises when the model is missing, corrupt, or schema-mismatched;
    instead returns diagnostic explanation payloads with `explanations=[]`.
    """
    if not events:
        return []

    k = top_n if top_n is not None else settings.shap_top_n_features
    status_info = predictor.get_model_status()

    if status_info["status"] != "READY" or predictor._model is None:
        return [
            {
                "status": status_info["status"],
                "incident_id": incident.attack_id,
                "event_id": ev.id,
                "model_version": status_info.get("model_version"),
                "base_value": None,
                "explanations": [],
                "summary_text": f"SHAP explanation unavailable ({status_info['status']}).",
                "disclaimer": SHAP_EXPLANATION_DISCLAIMER,
            }
            for ev in events
        ]

    try:
        if features_df is None:
            ctx = incident_context or build_incident_context(incident, events)
            df = extract_pair_features_batch(incident, events, incident_context=ctx)
        else:
            df = features_df.copy()

        expected_cols = list(predictor._expected_features or FEATURE_NAMES)
        for col in expected_cols:
            if col not in df.columns:
                raise KeyError(f"Missing required feature column: {col}")
        X = df[expected_cols].fillna(0.0).astype(float)

        shap_matrix, base_val = _compute_shap_matrix(predictor._model, X)
    except Exception as exc:  # noqa: BLE001
        logger.error("[SHAP] Failed to compute explanations: %s", exc, exc_info=True)
        return [
            {
                "status": "EXPLANATION_ERROR",
                "incident_id": incident.attack_id,
                "event_id": ev.id,
                "model_version": status_info.get("model_version"),
                "base_value": None,
                "explanations": [],
                "summary_text": f"SHAP explanation failed: {exc}",
                "disclaimer": SHAP_EXPLANATION_DISCLAIMER,
            }
            for ev in events
        ]

    results: list[dict[str, Any]] = []
    for row_idx, ev in enumerate(events):
        row_sv = shap_matrix[row_idx]
        row_vals = X.iloc[row_idx]

        contributions: list[dict[str, Any]] = []
        for feat_idx, feat_name in enumerate(expected_cols):
            sv = float(row_sv[feat_idx])
            fval = float(row_vals.iloc[feat_idx])
            if sv > 0:
                direction = "INCREASES_RELEVANCE"
            elif sv < 0:
                direction = "DECREASES_RELEVANCE"
            else:
                direction = "NEUTRAL"

            contributions.append({
                "feature": feat_name,
                "label": get_feature_label(feat_name),
                "feature_value": round(fval, 4),
                "shap_value": round(sv, 6),
                "abs_shap": round(abs(sv), 6),
                "direction": direction,
            })

        contributions.sort(key=lambda item: item["abs_shap"], reverse=True)
        top_contributions = contributions[:k]

        results.append({
            "status": "OK",
            "incident_id": incident.attack_id,
            "event_id": ev.id,
            "model_version": status_info.get("model_version"),
            "base_value": round(base_val, 6),
            "explanations": top_contributions,
            "summary_text": _format_summary_text(top_contributions),
            "disclaimer": SHAP_EXPLANATION_DISCLAIMER,
        })

    return results


def explain_event_relevance(
    predictor: RelevancePredictor,
    incident: AttackIncidentRead,
    event: LogEventRead,
    *,
    features_df: Optional[pd.DataFrame] = None,
    top_n: Optional[int] = None,
) -> dict[str, Any]:
    """Compute SHAP feature attributions for a single `(AttackIncident, LogEvent)` pair."""
    return explain_events_batch(
        predictor,
        incident,
        [event],
        features_df=features_df,
        top_n=top_n,
    )[0]


def aggregate_shap_importance(
    explanations: Sequence[dict[str, Any]],
    *,
    top_n: Optional[int] = None,
) -> list[dict[str, Any]]:
    """
    Aggregate per-event SHAP explanations across an incident to show overall
    top feature drivers (mean |SHAP| and mean signed SHAP).
    """
    k = top_n if top_n is not None else settings.shap_top_n_features
    abs_sums: dict[str, float] = defaultdict(float)
    signed_sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)

    valid_items = [e for e in explanations if e.get("status") == "OK" and e.get("explanations")]
    if not valid_items:
        return []

    for item in valid_items:
        for contrib in item["explanations"]:
            feat = contrib["feature"]
            abs_sums[feat] += abs(float(contrib["shap_value"]))
            signed_sums[feat] += float(contrib["shap_value"])
            counts[feat] += 1

    n_events = len(valid_items)
    summary: list[dict[str, Any]] = []
    for feat, abs_total in abs_sums.items():
        mean_signed = signed_sums[feat] / n_events
        summary.append({
            "feature": feat,
            "label": get_feature_label(feat),
            "mean_abs_shap": round(abs_total / n_events, 6),
            "mean_shap": round(mean_signed, 6),
            "events_present": counts[feat],
            "direction": (
                "INCREASES_RELEVANCE"
                if mean_signed > 0
                else ("DECREASES_RELEVANCE" if mean_signed < 0 else "NEUTRAL")
            ),
        })

    summary.sort(key=lambda row: row["mean_abs_shap"], reverse=True)
    return summary[:k]


def explain_incident_shap(
    predictor: RelevancePredictor,
    incident: AttackIncidentRead,
    events: Sequence[LogEventRead],
    *,
    features_df: Optional[pd.DataFrame] = None,
    incident_context: Optional[IncidentContext] = None,
    top_n: Optional[int] = None,
) -> dict[str, Any]:
    """
    Generate both per-event and incident-level SHAP explanations, including
    summary-plot data points and a human-readable incident-level narrative.
    """
    status_info = predictor.get_model_status()
    per_event = explain_events_batch(
        predictor,
        incident,
        events,
        features_df=features_df,
        incident_context=incident_context,
        top_n=top_n,
    )
    global_imp = aggregate_shap_importance(per_event, top_n=top_n)

    # Collect per-feature SHAP & feature values across events for summary plot
    plot_points: dict[str, dict[str, Any]] = {}
    for ev_res in per_event:
        if ev_res.get("status") != "OK":
            continue
        for c in ev_res.get("explanations", []):
            feat = c["feature"]
            bucket = plot_points.setdefault(
                feat,
                {
                    "feature": feat,
                    "label": c["label"],
                    "shap_values": [],
                    "feature_values": [],
                },
            )
            bucket["shap_values"].append(c["shap_value"])
            bucket["feature_values"].append(c["feature_value"])

    ordered_plot_data = [
        plot_points[item["feature"]]
        for item in global_imp
        if item["feature"] in plot_points
    ]

    if global_imp:
        top_drivers = ", ".join(
            f"{d['label']} (mean |SHAP|={d['mean_abs_shap']:.3f})"
            for d in global_imp[:3]
        )
        inc_text = (
            f"Across {len(per_event)} candidate event(s) for {incident.attack_type}, "
            f"the strongest ML relevance drivers were: {top_drivers}."
        )
    else:
        inc_text = (
            f"Incident-level SHAP explanation unavailable ({status_info['status']})."
            if status_info["status"] != "READY"
            else "No candidate events available for incident-level SHAP explanation."
        )

    return {
        "status": status_info["status"] if not per_event else per_event[0]["status"],
        "incident_id": incident.attack_id,
        "model_version": status_info.get("model_version"),
        "disclaimer": SHAP_EXPLANATION_DISCLAIMER,
        "global_feature_importance": global_imp,
        "per_event_explanations": per_event,
        "summary_plot_data": ordered_plot_data,
        "incident_explanation_text": inc_text,
    }


def build_shap_summary_plot(incident_shap_result: dict[str, Any]) -> Any:
    """
    Build a Plotly SHAP summary bar/scatter figure from `explain_incident_shap()` output.
    """
    import plotly.graph_objects as go  # noqa: PLC0415

    global_imp = list(incident_shap_result.get("global_feature_importance", []))
    fig = go.Figure()
    if not global_imp:
        fig.update_layout(title="SHAP Summary Plot (No Explanation Data Available)")
        return fig

    ordered = list(reversed(global_imp))
    colors = [
        "#ef4444" if row.get("mean_shap", 0.0) >= 0 else "#3b82f6"
        for row in ordered
    ]
    fig.add_trace(
        go.Bar(
            x=[row["mean_abs_shap"] for row in ordered],
            y=[row["label"] for row in ordered],
            orientation="h",
            marker_color=colors,
            hovertext=[
                f"{row['feature']}: mean |SHAP|={row['mean_abs_shap']:.4f}, "
                f"mean signed={row['mean_shap']:+.4f}"
                for row in ordered
            ],
            hoverinfo="text",
        )
    )
    fig.update_layout(
        title="SHAP Incident Feature Importance Summary",
        xaxis_title="Mean |SHAP Value|",
        yaxis_title="",
        height=max(280, len(ordered) * 34 + 90),
    )
    return fig


def build_event_contribution_plot(event_shap_result: dict[str, Any]) -> Any:
    """
    Build a Plotly horizontal feature-contribution figure for a single event's
    `explain_event_relevance()` result.
    """
    import plotly.graph_objects as go  # noqa: PLC0415

    contribs = list(event_shap_result.get("explanations", []))
    fig = go.Figure()
    if not contribs:
        fig.update_layout(title="Event SHAP Contributions (Unavailable)")
        return fig

    ordered = list(reversed(contribs))
    colors = ["#ef4444" if c["shap_value"] >= 0 else "#3b82f6" for c in ordered]
    fig.add_trace(
        go.Bar(
            x=[c["shap_value"] for c in ordered],
            y=[c["label"] for c in ordered],
            orientation="h",
            marker_color=colors,
            hovertext=[
                f"{c['feature']}={c['feature_value']}: SHAP={c['shap_value']:+.4f} ({c['direction']})"
                for c in ordered
            ],
            hoverinfo="text",
        )
    )
    fig.update_layout(
        title=f"SHAP Feature Contributions (Event {str(event_shap_result.get('event_id', ''))[:8]})",
        xaxis_title="SHAP Value (impact on relevance score)",
        yaxis_title="",
        height=max(260, len(ordered) * 34 + 90),
    )
    return fig

