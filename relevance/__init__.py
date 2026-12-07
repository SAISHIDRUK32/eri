"""
relevance — Part 2 ML relevance filtering package.

Stage 1 (Prompt 2): Candidate retrieval, pairwise feature engineering,
and leakage-free synthetic/manual dataset preparation.
"""

from relevance.candidate_retriever import (
    CandidateRetrievalConfig,
    retrieve_candidates,
    retrieve_candidates_from_events,
)
from relevance.feature_engineering import (
    FEATURE_NAMES,
    IncidentContext,
    build_incident_context,
    extract_pair_features,
    extract_pair_features_batch,
    get_feature_names,
)
from relevance.dataset_builder import (
    build_and_save_dataset,
    export_candidates_for_labeling,
    generate_synthetic_scenarios,
    import_labeled_events,
    scenarios_to_dataframe,
    split_by_scenario,
)
from relevance.predictor import RelevancePrediction, RelevancePredictor
from relevance.trainer import train_relevance_models

__all__ = [
    "CandidateRetrievalConfig",
    "retrieve_candidates",
    "retrieve_candidates_from_events",
    "FEATURE_NAMES",
    "IncidentContext",
    "build_incident_context",
    "extract_pair_features",
    "extract_pair_features_batch",
    "get_feature_names",
    "build_and_save_dataset",
    "export_candidates_for_labeling",
    "generate_synthetic_scenarios",
    "import_labeled_events",
    "scenarios_to_dataframe",
    "split_by_scenario",
    "RelevancePrediction",
    "RelevancePredictor",
    "train_relevance_models",
]
