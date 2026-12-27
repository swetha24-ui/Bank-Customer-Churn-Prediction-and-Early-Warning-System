"""
Centralized configuration for ChurnGuard Banking AI.
All sensitive secrets are read from environment variables with a cryptographically
secure ephemeral fallback for local runs (no hardcoded secret literals).
"""

from __future__ import annotations

import os
import secrets


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class Config:
    """Base application configuration."""

    APP_NAME = "ChurnGuard Banking AI"
    APP_VERSION = "2.0.0"

    # Security: never hardcode secrets in source
    SECRET_KEY = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
    DEBUG = False
    TESTING = False
    MAX_CONTENT_LENGTH = int(os.environ.get("MAX_UPLOAD_MB", "16")) * 1024 * 1024
    ALLOWED_EXTENSIONS = {"csv"}

    # Directories & Artifacts
    DATASET_PATH = os.path.join(BASE_DIR, "dataset", "Churn_Modelling.csv")
    MODELS_DIR = os.path.join(BASE_DIR, "models")
    BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
    PREPROCESSOR_PATH = os.path.join(MODELS_DIR, "preprocessor.pkl")
    MODEL_METADATA_PATH = os.path.join(MODELS_DIR, "model_metadata.json")

    OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
    CHARTS_DIR = os.path.join(OUTPUTS_DIR, "charts")
    RESULTS_DIR = os.path.join(OUTPUTS_DIR, "results")
    METRICS_PATH = os.path.join(RESULTS_DIR, "metrics.json")
    EDA_SUMMARY_PATH = os.path.join(RESULTS_DIR, "eda_summary.json")
    PORTFOLIO_CSV_PATH = os.path.join(RESULTS_DIR, "customer_risk_predictions.csv")
    BATCH_DIR = os.path.join(RESULTS_DIR, "batches")

    # SQLite Prediction History Database
    INSTANCE_DIR = os.path.join(BASE_DIR, "instance")
    DATABASE_PATH = os.environ.get(
        "CHURNGUARD_DB_PATH",
        os.path.join(INSTANCE_DIR, "churn_history.db"),
    )

    # Default Configurable Risk Classification Thresholds (probabilities in [0, 1])
    DEFAULT_HIGH_RISK_THRESHOLD = float(os.environ.get("HIGH_RISK_THRESHOLD", "0.70"))
    DEFAULT_MEDIUM_RISK_THRESHOLD = float(os.environ.get("MEDIUM_RISK_THRESHOLD", "0.40"))

    # Server Binding
    HOST = os.environ.get("FLASK_HOST", "127.0.0.1")
    PORT = int(os.environ.get("FLASK_PORT", "5000"))
