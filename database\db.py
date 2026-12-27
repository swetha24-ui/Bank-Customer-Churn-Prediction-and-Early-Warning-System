"""
SQLite persistence layer for ChurnGuard Banking AI prediction history
and configurable risk thresholds.

Privacy design: Stores anonymized feature summaries and prediction metadata only
(no customer surnames, raw bank account numbers, or unnecessary PII).
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from config import Config


def _connect(db_path: Optional[str] = None) -> sqlite3.Connection:
    path = db_path or Config.DATABASE_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    """Create tables if they do not exist."""
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS prediction_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,           -- 'individual' or 'batch'
                source TEXT NOT NULL,               -- 'Individual Form', 'REST API', 'Batch Upload'
                reference_label TEXT NOT NULL,      -- anonymized summary or sanitized filename
                geography TEXT,
                gender TEXT,
                age INTEGER,
                tenure INTEGER,
                credit_score INTEGER,
                balance REAL,
                num_products INTEGER,
                is_active INTEGER,
                churn_probability REAL NOT NULL,    -- percentage 0..100
                predicted_churn INTEGER,            -- 0 or 1 (individual)
                risk_level TEXT NOT NULL,
                model_used TEXT NOT NULL,
                record_count INTEGER DEFAULT 1,
                high_risk_count INTEGER DEFAULT 0,
                medium_risk_count INTEGER DEFAULT 0,
                low_risk_count INTEGER DEFAULT 0,
                download_token TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_history_created ON prediction_history(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_history_risk ON prediction_history(risk_level);
            CREATE INDEX IF NOT EXISTS idx_history_type ON prediction_history(event_type);
            """
        )


def _utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def get_thresholds(db_path: Optional[str] = None) -> Tuple[float, float]:
    """Return active (high_threshold, medium_threshold) as decimals in [0, 1]."""
    high = Config.DEFAULT_HIGH_RISK_THRESHOLD
    medium = Config.DEFAULT_MEDIUM_RISK_THRESHOLD
    try:
        with closing(_connect(db_path)) as conn:
            rows = conn.execute(
                "SELECT key, value FROM app_settings WHERE key IN ('high_risk_threshold', 'medium_risk_threshold')"
            ).fetchall()
            mapping = {r["key"]: float(r["value"]) for r in rows}
            if "high_risk_threshold" in mapping and "medium_risk_threshold" in mapping:
                h, m = mapping["high_risk_threshold"], mapping["medium_risk_threshold"]
                if 0.05 <= m < h <= 0.99:
                    high, medium = h, m
    except (sqlite3.Error, ValueError):
        pass
    return high, medium


def save_thresholds(high: float, medium: float, db_path: Optional[str] = None) -> None:
    """Persist validated risk thresholds."""
    now = _utc_now_str()
    with closing(_connect(db_path)) as conn:
        with conn:
            conn.execute(
                "INSERT INTO app_settings (key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                ("high_risk_threshold", str(round(high, 2)), now),
            )
            conn.execute(
                "INSERT INTO app_settings (key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                ("medium_risk_threshold", str(round(medium, 2)), now),
            )


def log_individual_prediction(
    customer: Dict[str, Any],
    result: Dict[str, Any],
    source: str,
    model_used: str,
    db_path: Optional[str] = None,
) -> int:
    """Store an anonymized individual prediction record."""
    label = f"{customer.get('Geography', 'N/A')} · {customer.get('Gender', 'N/A')}, Age {customer.get('Age', 'N/A')}"
    risk = str(result.get("risk_level", "Low Risk"))
    with closing(_connect(db_path)) as conn:
        with conn:
            cur = conn.execute(
                """
                INSERT INTO prediction_history (
                    event_type, source, reference_label, geography, gender, age, tenure,
                    credit_score, balance, num_products, is_active, churn_probability,
                    predicted_churn, risk_level, model_used, record_count,
                    high_risk_count, medium_risk_count, low_risk_count, download_token, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, NULL, ?)
                """,
                (
                    "individual",
                    source,
                    label,
                    str(customer.get("Geography", "")),
                    str(customer.get("Gender", "")),
                    int(customer.get("Age", 0)),
                    int(customer.get("Tenure", 0)),
                    int(customer.get("CreditScore", 0)),
                    float(customer.get("Balance", 0.0)),
                    int(customer.get("NumOfProducts", 0)),
                    int(customer.get("IsActiveMember", 0)),
                    float(result.get("churn_probability", 0.0)),
                    int(result.get("predicted_churn", 0)),
                    risk,
                    model_used,
                    1 if risk == "High Risk" else 0,
                    1 if risk == "Medium Risk" else 0,
                    1 if risk == "Low Risk" else 0,
                    _utc_now_str(),
                ),
            )
            return int(cur.lastrowid)


def log_batch_prediction(
    safe_filename: str,
    summary: Dict[str, Any],
    download_token: str,
    model_used: str,
    db_path: Optional[str] = None,
) -> int:
    """Store a batch scoring summary record without duplicating raw customer rows."""
    high_cnt = int(summary.get("high_risk", 0))
    med_cnt = int(summary.get("medium_risk", 0))
    low_cnt = int(summary.get("low_risk", 0))
    dominant_risk = "High Risk" if high_cnt > 0 else ("Medium Risk" if med_cnt > 0 else "Low Risk")

    with closing(_connect(db_path)) as conn:
        with conn:
            cur = conn.execute(
                """
                INSERT INTO prediction_history (
                    event_type, source, reference_label, churn_probability,
                    predicted_churn, risk_level, model_used, record_count,
                    high_risk_count, medium_risk_count, low_risk_count, download_token, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "batch",
                    "Batch Upload",
                    safe_filename,
                    float(summary.get("avg_probability", 0.0)),
                    int(summary.get("predicted_churn", 0)),
                    dominant_risk,
                    model_used,
                    int(summary.get("total_customers", 0)),
                    high_cnt,
                    med_cnt,
                    low_cnt,
                    download_token,
                    _utc_now_str(),
                ),
            )
            return int(cur.lastrowid)


def query_history(
    event_type: str = "ALL",
    risk_level: str = "ALL",
    search: str = "",
    limit: int = 100,
    offset: int = 0,
    db_path: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], int]:
    """Fetch filtered prediction history rows and total count."""
    clauses: List[str] = []
    params: List[Any] = []

    if event_type in {"individual", "batch"}:
        clauses.append("event_type = ?")
        params.append(event_type)
    if risk_level in {"High Risk", "Medium Risk", "Low Risk"}:
        clauses.append("risk_level = ?")
        params.append(risk_level)
    if search.strip():
        like = f"%{search.strip()}%"
        clauses.append("(reference_label LIKE ? OR geography LIKE ? OR source LIKE ? OR model_used LIKE ?)")
        params.extend([like, like, like, like])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with closing(_connect(db_path)) as conn:
        total = int(conn.execute(f"SELECT COUNT(*) FROM prediction_history {where_sql}", params).fetchone()[0])
        rows = conn.execute(
            f"SELECT * FROM prediction_history {where_sql} ORDER BY id DESC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        ).fetchall()
        return [dict(r) for r in rows], total


def get_history_summary(db_path: Optional[str] = None) -> Dict[str, int]:
    """Return aggregate counts from prediction history."""
    with closing(_connect(db_path)) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_events,
                COALESCE(SUM(CASE WHEN event_type='individual' THEN 1 ELSE 0 END), 0) AS individual_count,
                COALESCE(SUM(CASE WHEN event_type='batch' THEN 1 ELSE 0 END), 0) AS batch_count,
                COALESCE(SUM(record_count), 0) AS total_records_scored,
                COALESCE(SUM(high_risk_count), 0) AS total_high_risk
            FROM prediction_history
            """
        ).fetchone()
        return dict(row) if row else {
            "total_events": 0,
            "individual_count": 0,
            "batch_count": 0,
            "total_records_scored": 0,
            "total_high_risk": 0,
        }


def get_recent_activity(limit: int = 8, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return recent prediction events formatted for dashboard timelines."""
    rows, _ = query_history(limit=limit, offset=0, db_path=db_path)
    items: List[Dict[str, Any]] = []
    for r in rows:
        if r["event_type"] == "batch":
            detail = f"{r['record_count']:,} scored · {r['high_risk_count']:,} high risk"
        else:
            bal = float(r.get("balance") or 0)
            prods = int(r.get("num_products") or 0)
            detail = f"${bal:,.0f} balance · {prods} product(s)"
        items.append(
            {
                "id": r["id"],
                "type": r["event_type"],
                "source": r["source"],
                "label": r["reference_label"],
                "detail": detail,
                "probability": round(float(r["churn_probability"]), 2),
                "risk_level": r["risk_level"],
                "model_used": r["model_used"],
                "download_token": r["download_token"],
                "timestamp": r["created_at"],
            }
        )
    return items
