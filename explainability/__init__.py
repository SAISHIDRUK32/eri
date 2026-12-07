"""
explainability/ — SHAP-based explainability for ML relevance predictions.
"""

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

__all__ = [
    "SHAP_EXPLANATION_DISCLAIMER",
    "aggregate_shap_importance",
    "build_event_contribution_plot",
    "build_shap_summary_plot",
    "explain_event_relevance",
    "explain_events_batch",
    "explain_incident_shap",
    "get_feature_label",
]
