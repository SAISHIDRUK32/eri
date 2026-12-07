"""
config.py — Centralized configuration for the ERI system.

All thresholds, paths, and tuneable parameters live here.
Detection rules must read from this module — never hardcode values in business logic.

Part 2 extension points are marked with TODO comments.
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------

BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
SAMPLE_DIR: Path = DATA_DIR / "sample"
PROCESSED_DIR: Path = DATA_DIR / "processed"
ML_DIR: Path = DATA_DIR / "ml"
MODELS_DIR: Path = BASE_DIR / "relevance" / "models"

# Ensure runtime directories exist
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
ML_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Application settings (can be overridden via .env file)
# ---------------------------------------------------------------------------

class Settings(BaseSettings):
    """
    Application-wide settings loaded from environment variables or a .env file.
    Pydantic-settings automatically reads from the environment and coerces types.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application ---
    app_name: str = "ERI — Intelligent Post-Attack Information Filtering System"
    app_version: str = "2.0.0"
    debug: bool = False

    # --- Server ---
    backend_host: str = "127.0.0.1"
    backend_port: int = 8000
    dashboard_port: int = 8501

    # --- Database ---
    database_url: str = Field(
        default=f"sqlite:///{PROCESSED_DIR / 'eri.db'}",
        description="SQLAlchemy database URL",
    )

    # --- File upload limits ---
    max_upload_size_mb: int = 50
    allowed_log_extensions: list[str] = Field(
        default=[".log", ".txt", ".csv"],
        description="Permitted file extensions for uploaded logs",
    )

    # ------------------------------------------------------------------ #
    #  DETECTION THRESHOLDS — all configurable, none hardcoded in rules  #
    # ------------------------------------------------------------------ #

    # SSH Brute-Force
    ssh_brute_force_min_attempts: int = Field(
        default=20,
        description="Minimum failed SSH login attempts to trigger brute-force alert",
    )
    ssh_brute_force_window_seconds: int = Field(
        default=120,
        description="Time window in seconds for SSH brute-force detection",
    )

    # Port Scan
    port_scan_min_distinct_ports: int = Field(
        default=10,
        description="Minimum distinct destination ports to trigger port-scan alert",
    )
    port_scan_window_seconds: int = Field(
        default=60,
        description="Time window in seconds for port-scan detection",
    )

    # Web Attack signatures (comma-separated in env, list here)
    web_attack_signatures: list[str] = Field(
        default=[
            "../",
            "..\\",
            "/etc/passwd",
            "/etc/shadow",
            "UNION SELECT",
            "union select",
            "OR 1=1",
            "or 1=1",
            "' OR '",
            "DROP TABLE",
            "drop table",
            "<script>",
            "</script>",
            "javascript:",
            "onerror=",
            "onload=",
            "alert(",
            "cmd.exe",
            "/bin/sh",
            "/bin/bash",
            "wget http",
            "curl http",
            "base64_decode",
            "eval(",
            "exec(",
            "phpinfo()",
        ],
        description="Request path/body substrings that indicate a suspicious web request",
    )

    # Web Attack — minimum number of suspicious requests before creating an incident
    # Setting to 1 means any single matching request triggers an alert.
    web_attack_min_events: int = Field(
        default=1,
        description="Minimum suspicious web requests from one IP to trigger an alert",
    )

    # ------------------------------------------------------------------ #
    #  PART 2: CANDIDATE RETRIEVAL & ML RELEVANCE SETTINGS               #
    # ------------------------------------------------------------------ #

    candidate_lookback_seconds: int = Field(
        default=300,
        description="Seconds before incident start_time to retrieve candidate events (default 5 min)",
    )
    candidate_lookahead_seconds: int = Field(
        default=600,
        description="Seconds after incident end_time to retrieve candidate events (default 10 min)",
    )
    candidate_max_results: int = Field(
        default=5000,
        description="Maximum candidate events retrieved per incident",
    )
    temporal_decay_half_life_seconds: float = Field(
        default=300.0,
        description="Half-life in seconds for exponential temporal proximity decay",
    )
    ml_random_seed: int = Field(
        default=42,
        description="Fixed random seed for reproducible dataset generation and splits",
    )
    ml_train_ratio: float = Field(
        default=0.6,
        description="Proportion of scenarios allocated to training split",
    )
    ml_val_ratio: float = Field(
        default=0.2,
        description="Proportion of scenarios allocated to validation split",
    )
    ml_test_ratio: float = Field(
        default=0.2,
        description="Proportion of scenarios allocated to test split",
    )

    # ------------------------------------------------------------------ #
    #  PART 2: ML RELEVANCE MODEL & THRESHOLD SETTINGS                   #
    # ------------------------------------------------------------------ #

    relevance_model_path: str = Field(
        default=str(MODELS_DIR / "relevance_model.joblib"),
        description="Filesystem path to the serialized relevance classifier artifact",
    )
    relevance_high_threshold: float = Field(
        default=0.70,
        ge=0.0,
        le=1.0,
        description="Probability >= this threshold is classified HIGH_RELEVANCE",
    )
    relevance_low_threshold: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Probability < this threshold is classified LOW_RELEVANCE (between low and high = REVIEW)",
    )
    rf_n_estimators: int = Field(
        default=200,
        ge=10,
        description="Number of trees for RandomForestClassifier",
    )
    rf_max_depth: int | None = Field(
        default=12,
        description="Max depth for RandomForestClassifier",
    )
    rf_min_samples_leaf: int = Field(
        default=2,
        ge=1,
        description="Minimum samples per leaf for RandomForestClassifier",
    )
    rf_class_weight: str = Field(
        default="balanced",
        description="Class weight strategy for imbalanced relevance labels",
    )

    # ------------------------------------------------------------------ #
    #  PART 2: EVENT CORRELATION & GRAPH SETTINGS                        #
    # ------------------------------------------------------------------ #

    correlation_relevance_threshold: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description="Minimum ML relevance score for an event to enter incident correlation",
    )
    correlation_min_edge_score: float = Field(
        default=0.40,
        ge=0.0,
        le=1.0,
        description="Minimum weighted correlation score required to link two events",
    )
    correlation_max_time_gap_seconds: float = Field(
        default=300.0,
        gt=0.0,
        description="Reference time gap in seconds for temporal proximity decay in correlation",
    )
    correlation_weight_ip: float = Field(default=0.25, ge=0.0, le=1.0)
    correlation_weight_username: float = Field(default=0.20, ge=0.0, le=1.0)
    correlation_weight_time: float = Field(default=0.20, ge=0.0, le=1.0)
    correlation_weight_port: float = Field(default=0.10, ge=0.0, le=1.0)
    correlation_weight_protocol: float = Field(default=0.05, ge=0.0, le=1.0)
    correlation_weight_session_process: float = Field(default=0.10, ge=0.0, le=1.0)
    correlation_weight_sequence: float = Field(default=0.10, ge=0.0, le=1.0)

    # ------------------------------------------------------------------ #
    #  PART 2: SHAP EXPLAINABILITY & TIMELINE / SUMMARY SETTINGS         #
    # ------------------------------------------------------------------ #

    shap_top_n_features: int = Field(
        default=8,
        ge=1,
        le=50,
        description="Default number of top SHAP feature contributions returned per event",
    )
    shap_background_samples: int = Field(
        default=25,
        ge=1,
        le=500,
        description="Max background rows used when linear/kernel SHAP explainer fallback is needed",
    )
    llm_summary_enabled: bool = Field(
        default=False,
        description="Optional LLM narrative enhancement (app works fully offline when False)",
    )
    llm_provider: str | None = Field(
        default=None,
        description="Optional configurable LLM provider name when llm_summary_enabled=True",
    )
    llm_api_key: str | None = Field(
        default=None,
        description="Optional API key for configured LLM provider (never required)",
    )


# ---------------------------------------------------------------------------
# Module-level singleton — import this everywhere
# ---------------------------------------------------------------------------

settings = Settings()


# ---------------------------------------------------------------------------
# Event type constants
# ---------------------------------------------------------------------------

class EventType:
    """Standardized event type labels used across parsers and normalizer."""
    LOGIN_FAILED  = "LOGIN_FAILED"
    LOGIN_SUCCESS = "LOGIN_SUCCESS"
    CONNECTION    = "CONNECTION"
    PORT_ACCESS   = "PORT_ACCESS"
    HTTP_REQUEST  = "HTTP_REQUEST"
    HTTP_ERROR    = "HTTP_ERROR"
    FILE_ACCESS   = "FILE_ACCESS"
    UNKNOWN       = "UNKNOWN"

    # TODO [Part 2]: Add LATERAL_MOVEMENT, PRIVILEGE_ESCALATION, DATA_EXFIL


class Severity:
    """Standardized severity labels."""
    INFO     = "INFO"
    LOW      = "LOW"
    MEDIUM   = "MEDIUM"
    HIGH     = "HIGH"
    CRITICAL = "CRITICAL"


class LogSource:
    """Known log source identifiers."""
    SSH       = "SSH"
    FIREWALL  = "FIREWALL"
    WEBSERVER = "WEBSERVER"
    UNKNOWN   = "UNKNOWN"
