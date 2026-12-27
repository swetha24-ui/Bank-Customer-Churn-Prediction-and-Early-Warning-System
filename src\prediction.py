"""
Inference service for single-customer and batch CSV churn prediction.
Uses the persisted preprocessing pipeline and champion classifier identically
to training, without exposing internal filesystem paths to callers.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd

from config import Config
from src.preprocessing import FEATURE_COLUMNS, load_preprocessor, normalize_features
from src.risk_engine import classify_risk, generate_retention_recommendations

_ARTIFACT_CACHE: Dict[str, Any] = {}


def load_artifacts(force_reload: bool = False) -> Dict[str, Any]:
    """Load and cache trained estimator, preprocessor, and model metadata."""
    if force_reload or "model" not in _ARTIFACT_CACHE or "preprocessor" not in _ARTIFACT_CACHE:
        if not os.path.exists(Config.BEST_MODEL_PATH) or not os.path.exists(Config.PREPROCESSOR_PATH):
            raise RuntimeError("Trained model artifacts are unavailable.")
        _ARTIFACT_CACHE["preprocessor"] = load_preprocessor(Config.PREPROCESSOR_PATH)
        _ARTIFACT_CACHE["model"] = joblib.load(Config.BEST_MODEL_PATH)
        _ARTIFACT_CACHE["metadata"] = load_model_metadata()
    return _ARTIFACT_CACHE


def load_model_metadata() -> Dict[str, Any]:
    """Read model_metadata.json safely."""
    if not os.path.exists(Config.MODEL_METADATA_PATH):
        return {}
    try:
        with open(Config.MODEL_METADATA_PATH, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return {}


def get_active_model_name() -> str:
    """Return human-readable active champion model name."""
    meta = load_model_metadata()
    if meta.get("model_name"):
        return str(meta["model_name"])
    try:
        artifacts = load_artifacts()
        cls_name = type(artifacts["model"]).__name__
        return "XGBoost" if "XGB" in cls_name else ("Random Forest" if "Forest" in cls_name else cls_name)
    except Exception:
        return "Unavailable"


def predict_single(
    customer: Dict[str, Any],
    high_threshold: float = Config.DEFAULT_HIGH_RISK_THRESHOLD,
    medium_threshold: float = Config.DEFAULT_MEDIUM_RISK_THRESHOLD,
) -> Dict[str, Any]:
    """Score a validated single customer record using the production pipeline."""
    artifacts = load_artifacts()
    preprocessor = artifacts["preprocessor"]
    model = artifacts["model"]
    model_name = get_active_model_name()

    raw_df = pd.DataFrame([customer], columns=FEATURE_COLUMNS)
    normalized = normalize_features(raw_df, require_all_columns=True)
    transformed = preprocessor.transform(normalized)

    prob = float(model.predict_proba(transformed)[0][1])
    pred_class = int(model.predict(transformed)[0])
    risk_level = classify_risk(prob, high_threshold=high_threshold, medium_threshold=medium_threshold)
    advice = generate_retention_recommendations(
        customer,
        prob,
        risk_level=risk_level,
        high_threshold=high_threshold,
        medium_threshold=medium_threshold,
    )

    return {
        "churn_probability": round(prob * 100, 2),
        "probability_raw": round(prob, 4),
        "predicted_churn": pred_class,
        "prediction_label": "Likely to Churn" if pred_class == 1 else "Likely to Retain",
        "risk_level": risk_level,
        "model_used": model_name,
        "thresholds": {
            "high": int(round(high_threshold * 100)),
            "medium": int(round(medium_threshold * 100)),
        },
        "badge_class": advice["badge_class"],
        "color": advice["color"],
        "priority": advice["priority"],
        "sla": advice["sla"],
        "owner": advice["owner"],
        "summary": advice["summary"],
        "drivers": advice["drivers"],
        "recommendations": advice["recommendations"],
        "disclaimer": advice["disclaimer"],
        "customer": customer,
    }


def predict_batch(
    raw_df: pd.DataFrame,
    high_threshold: float = Config.DEFAULT_HIGH_RISK_THRESHOLD,
    medium_threshold: float = Config.DEFAULT_MEDIUM_RISK_THRESHOLD,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Validate, clean, and score an uploaded DataFrame of customer accounts.
    Extra identifier columns are preserved for export only and never enter the model.
    """
    if raw_df.empty:
        raise ValueError("Uploaded CSV file contains no customer records.")

    artifacts = load_artifacts()
    preprocessor = artifacts["preprocessor"]
    model = artifacts["model"]
    model_name = get_active_model_name()

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing_cols = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Uploaded CSV is missing required columns: {', '.join(missing_cols)}."
        )

    normalized = normalize_features(df, require_all_columns=True)
    missing_values_imputed = int(normalized.isna().sum().sum())

    transformed = preprocessor.transform(normalized)
    probas = model.predict_proba(transformed)[:, 1]
    preds = model.predict(transformed).astype(int)

    risks: List[str] = []
    actions: List[str] = []
    for row_dict, p in zip(normalized.to_dict(orient="records"), probas):
        risk = classify_risk(float(p), high_threshold=high_threshold, medium_threshold=medium_threshold)
        risks.append(risk)
        rec = generate_retention_recommendations(
            row_dict,
            float(p),
            risk_level=risk,
            high_threshold=high_threshold,
            medium_threshold=medium_threshold,
        )
        actions.append(rec["recommendations"][0])

    results_df = df.copy()
    results_df["Churn_Probability_%"] = np.round(probas * 100, 2)
    results_df["Predicted_Churn"] = preds
    results_df["Prediction_Label"] = np.where(preds == 1, "Churn", "Retain")
    results_df["Risk_Level"] = risks
    results_df["Primary_Recommendation"] = actions

    total = len(results_df)
    high_cnt = int(sum(1 for r in risks if r == "High Risk"))
    med_cnt = int(sum(1 for r in risks if r == "Medium Risk"))
    low_cnt = int(sum(1 for r in risks if r == "Low Risk"))
    churn_cnt = int(preds.sum())

    summary = {
        "total_customers": total,
        "predicted_churn": churn_cnt,
        "predicted_retain": total - churn_cnt,
        "churn_rate": round(churn_cnt / total * 100, 2),
        "high_risk": high_cnt,
        "medium_risk": med_cnt,
        "low_risk": low_cnt,
        "avg_probability": round(float(np.mean(probas) * 100), 2),
        "missing_imputed": missing_values_imputed,
        "model_used": model_name,
    }
    return results_df, summary
