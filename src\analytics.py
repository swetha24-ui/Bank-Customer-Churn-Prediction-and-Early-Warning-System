"""
Portfolio analytics aggregation module backed by real scored CSV outputs.
Caches parsed DataFrame in memory and reloads automatically when updated on disk.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict

import pandas as pd

from config import Config

_PORTFOLIO_CACHE: Dict[str, Any] = {"mtime": None, "df": None, "analytics": None}


def load_json_safe(filepath: str) -> Dict[str, Any]:
    """Safely read JSON from disk; return empty dict if unavailable."""
    if not os.path.exists(filepath):
        return {}
    try:
        with open(filepath, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def get_portfolio_df() -> pd.DataFrame:
    """Load and cache the scored customer portfolio CSV."""
    path = Config.PORTFOLIO_CSV_PATH
    if not os.path.exists(path):
        return pd.DataFrame()
    mtime = os.path.getmtime(path)
    if _PORTFOLIO_CACHE["df"] is None or _PORTFOLIO_CACHE["mtime"] != mtime:
        df = pd.read_csv(path)
        _PORTFOLIO_CACHE["df"] = df
        _PORTFOLIO_CACHE["mtime"] = mtime
        _PORTFOLIO_CACHE["analytics"] = compute_portfolio_analytics(df)
    return _PORTFOLIO_CACHE["df"]


def compute_portfolio_analytics(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute real cohort, segment, and risk-tier aggregates from portfolio data."""
    if df.empty:
        return {
            "tenure_stats": [],
            "balance_stats": [],
            "top_high_risk": [],
            "balance_at_risk": 0.0,
            "avg_probability": 0.0,
            "high_risk_share": 0.0,
        }

    tenure_grp = df.groupby("Tenure").agg(
        total=("Exited", "count"),
        actual_churn_rate=("Exited", lambda s: float(s.mean() * 100)),
        predicted_avg_prob=("Churn_Probability", "mean"),
        high_risk=("Risk_Level", lambda s: int((s == "High Risk").sum())),
    )
    tenure_stats = [
        {
            "tenure": f"{int(idx)}y",
            "tenure_num": int(idx),
            "total": int(row["total"]),
            "actual_churn_rate": round(float(row["actual_churn_rate"]), 2),
            "predicted_avg_prob": round(float(row["predicted_avg_prob"]), 2),
            "high_risk": int(row["high_risk"]),
        }
        for idx, row in tenure_grp.sort_index().iterrows()
    ]

    bal_df = df.copy()
    bal_df["BalanceBand"] = pd.cut(
        bal_df["Balance"],
        bins=[-1, 0, 75000, 125000, 175000, 1_000_000],
        labels=["$0 (Zero)", "$1–75k", "$75–125k", "$125–175k", ">$175k"],
    )
    bal_grp = bal_df.groupby("BalanceBand", observed=False).agg(
        total=("Exited", "count"),
        churned=("Exited", "sum"),
        churn_rate=("Exited", lambda s: float(s.mean() * 100) if len(s) else 0.0),
    )
    balance_stats = [
        {
            "band": str(idx),
            "total": int(row["total"]),
            "churned": int(row["churned"]),
            "churn_rate": round(float(row["churn_rate"]), 2),
        }
        for idx, row in bal_grp.iterrows()
    ]

    top_df = df.sort_values(by=["Churn_Probability", "Balance"], ascending=[False, False]).head(8)
    top_cols = [
        "CustomerId",
        "Surname",
        "Geography",
        "Gender",
        "Age",
        "Balance",
        "NumOfProducts",
        "IsActiveMember",
        "CreditScore",
        "Tenure",
        "EstimatedSalary",
        "HasCrCard",
        "Churn_Probability",
        "Risk_Level",
        "Recommended_Action",
    ]
    existing_cols = [c for c in top_cols if c in top_df.columns]
    top_high_risk = top_df[existing_cols].to_dict(orient="records")

    high_mask = df["Risk_Level"] == "High Risk"
    return {
        "tenure_stats": tenure_stats,
        "balance_stats": balance_stats,
        "top_high_risk": top_high_risk,
        "balance_at_risk": round(float(df.loc[high_mask, "Balance"].sum()), 2),
        "avg_probability": round(float(df["Churn_Probability"].mean()), 2),
        "high_risk_share": round(float(high_mask.mean() * 100), 2),
    }


def get_portfolio_analytics() -> Dict[str, Any]:
    """Return cached portfolio analytics."""
    get_portfolio_df()
    return _PORTFOLIO_CACHE["analytics"] or {
        "tenure_stats": [],
        "balance_stats": [],
        "top_high_risk": [],
        "balance_at_risk": 0.0,
        "avg_probability": 0.0,
        "high_risk_share": 0.0,
    }


def get_portfolio_risk_counts(high_threshold: float, medium_threshold: float) -> Dict[str, Any]:
    """Compute real-time portfolio risk tier counts using active configurable thresholds."""
    df = get_portfolio_df()
    if df.empty or "Churn_Probability" not in df.columns:
        return {
            "total_customers": 0,
            "predicted_churn": 0,
            "predicted_churn_rate": 0.0,
            "high_risk": 0,
            "medium_risk": 0,
            "low_risk": 0,
        }
    probs = df["Churn_Probability"] / 100.0
    high = int((probs >= high_threshold).sum())
    medium = int(((probs >= medium_threshold) & (probs < high_threshold)).sum())
    low = int((probs < medium_threshold).sum())
    pred_churn = int(df["Predicted_Churn"].sum()) if "Predicted_Churn" in df.columns else 0
    total = len(df)
    return {
        "total_customers": total,
        "predicted_churn": pred_churn,
        "predicted_churn_rate": round(pred_churn / total * 100, 2) if total else 0.0,
        "high_risk": high,
        "medium_risk": medium,
        "low_risk": low,
    }
