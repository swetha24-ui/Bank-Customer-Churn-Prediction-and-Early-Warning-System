"""
ChurnGuard Banking AI — Enterprise Flask Application.

Modular architecture using:
- config.py             Centralized environment-driven configuration
- src/preprocessing.py  Leakage-free Scikit-learn pipeline & input validation
- src/prediction.py     Single & batch inference service
- src/risk_engine.py    Configurable risk tiers & retention advisor
- src/analytics.py      Cached real-data portfolio aggregations
- database/db.py        SQLite persistence for prediction history & thresholds

All API endpoints return structured JSON and never expose internal file paths
or raw exception details to clients.
"""

from __future__ import annotations

import csv
import io
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List

import pandas as pd
from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    url_for,
)
from werkzeug.utils import secure_filename

from config import Config
from database.db import (
    get_history_summary,
    get_recent_activity,
    get_thresholds,
    init_db,
    log_batch_prediction,
    log_individual_prediction,
    query_history,
    save_thresholds,
)
from src.analytics import (
    get_portfolio_analytics,
    get_portfolio_df,
    get_portfolio_risk_counts,
    load_json_safe,
)
from src.prediction import (
    get_active_model_name,
    load_artifacts,
    load_model_metadata,
    predict_batch,
    predict_single,
)
from src.preprocessing import (
    FEATURE_COLUMNS,
    GENDER_MAP,
    GEOGRAPHY_MAP,
    validate_single_customer_input,
)
from src.risk_engine import DISCLAIMER, validate_thresholds

# ---------------------------------------------------------------------------
# Logging & App Factory Setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("churnguard")

app = Flask(__name__)
app.config.from_object(Config)

os.makedirs(Config.BATCH_DIR, exist_ok=True)
init_db()


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def _get_recent_batches() -> List[Dict[str, Any]]:
    """List previously scored batch export files safely."""
    if not os.path.isdir(Config.BATCH_DIR):
        return []
    items: List[Dict[str, Any]] = []
    for fname in os.listdir(Config.BATCH_DIR):
        if not (fname.startswith("batch_") and fname.endswith(".csv")):
            continue
        token = fname[len("batch_") : -len(".csv")]
        if not token.isalnum():
            continue
        full_path = os.path.join(Config.BATCH_DIR, fname)
        stat = os.stat(full_path)
        items.append(
            {
                "token": token,
                "filename": fname,
                "size_kb": round(stat.st_size / 1024, 1),
                "modified": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                "mtime": stat.st_mtime,
            }
        )
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return items[:10]


def _get_active_risk_summary() -> tuple[Dict[str, Any], float, float]:
    high_t, med_t = get_thresholds()
    return get_portfolio_risk_counts(high_t, med_t), high_t, med_t


# ---------------------------------------------------------------------------
# Global Template Context (real notifications, model status, thresholds)
# ---------------------------------------------------------------------------

@app.context_processor
def inject_global_context() -> Dict[str, Any]:
    metrics = load_json_safe(Config.METRICS_PATH)
    portfolio, high_t, med_t = _get_active_risk_summary()
    best_name = metrics.get("best_model") or get_active_model_name()
    best_m = metrics.get("models", {}).get(best_name, {})
    history_sum = get_history_summary()

    notifications: List[Dict[str, str]] = []
    if portfolio.get("high_risk"):
        notifications.append(
            {
                "level": "danger",
                "title": f"{portfolio['high_risk']:,} high-risk accounts flagged",
                "meta": f"Probability ≥ {int(round(high_t * 100))}% — 24h Relationship Manager SLA",
            }
        )
    if portfolio.get("medium_risk"):
        notifications.append(
            {
                "level": "warning",
                "title": f"{portfolio['medium_risk']:,} medium-risk accounts",
                "meta": f"Probability {int(round(med_t * 100))}–{int(round(high_t * 100)) - 1}% — 7-day outreach window",
            }
        )
    if best_m:
        notifications.append(
            {
                "level": "info",
                "title": f"{best_name} active in production",
                "meta": f"ROC-AUC {best_m.get('roc_auc', 0):.4f} · Accuracy {best_m.get('accuracy', 0) * 100:.2f}%",
            }
        )

    return {
        "global_best_model": best_name,
        "global_high_risk_count": portfolio.get("high_risk", 0),
        "global_history_count": history_sum.get("total_events", 0),
        "global_notifications": notifications,
        "global_last_trained": metrics.get("generated_at", "Not trained"),
        "global_high_threshold": int(round(high_t * 100)),
        "global_medium_threshold": int(round(med_t * 100)),
    }


# ---------------------------------------------------------------------------
# Web Application Routes
# ---------------------------------------------------------------------------

@app.route("/")
@app.route("/dashboard")
def index() -> str:
    """Executive Overview Dashboard backed by real metrics, EDA, and SQLite activity."""
    metrics = load_json_safe(Config.METRICS_PATH)
    eda_summary = load_json_safe(Config.EDA_SUMMARY_PATH)
    analytics = get_portfolio_analytics()
    portfolio, high_t, med_t = _get_active_risk_summary()
    activity = get_recent_activity(limit=6)
    metadata = load_model_metadata()
    return render_template(
        "index.html",
        metrics=metrics,
        eda=eda_summary,
        analytics=analytics,
        portfolio=portfolio,
        activity=activity,
        metadata=metadata,
        high_threshold_pct=int(round(high_t * 100)),
        medium_threshold_pct=int(round(med_t * 100)),
    )


@app.route("/analytics")
def analytics() -> str:
    """Customer Analytics & live searchable 10k Customer Risk Registry."""
    metrics = load_json_safe(Config.METRICS_PATH)
    eda_summary = load_json_safe(Config.EDA_SUMMARY_PATH)
    portfolio_analytics = get_portfolio_analytics()
    portfolio, high_t, med_t = _get_active_risk_summary()

    eda_charts = [
        {"file": "churn_distribution.png", "title": "Customer Churn Distribution", "desc": "Retained vs. churned counts and portfolio share."},
        {"file": "geography_churn.png", "title": "Geography-wise Churn Analysis", "desc": "Volume and attrition rate across France, Germany, and Spain."},
        {"file": "gender_churn.png", "title": "Gender-wise Churn Analysis", "desc": "Retention breakdown and churn comparison by gender."},
        {"file": "age_distribution.png", "title": "Age Distribution & Spread", "desc": "Density curve and boxplot highlighting churn shift by age."},
        {"file": "balance_analysis.png", "title": "Customer Balance Analysis", "desc": "Positive balance distribution and churn rate by balance tier."},
        {"file": "credit_score_distribution.png", "title": "Credit Score Distribution", "desc": "Density overlay and spread comparing retained vs. churned scores."},
        {"file": "tenure_analysis.png", "title": "Tenure Analysis", "desc": "Customer count and churn rate trajectory across years with bank."},
        {"file": "active_inactive_churn.png", "title": "Active vs. Inactive Churn", "desc": "Engagement status volume and attrition comparison."},
        {"file": "correlation_heatmap.png", "title": "Correlation Heatmap", "desc": "Pearson correlation matrix across encoded predictors and target."},
        {"file": "feature_relationship_analysis.png", "title": "Feature Relationship Analysis", "desc": "Products, activity status, Age vs. Credit Score, and Tenure."},
    ]

    return render_template(
        "dashboard.html",
        metrics=metrics,
        eda=eda_summary,
        analytics=portfolio_analytics,
        portfolio=portfolio,
        eda_charts=eda_charts,
        initial_q=request.args.get("q", "").strip(),
        initial_risk=request.args.get("risk", "ALL").strip(),
        initial_geo=request.args.get("geo", "ALL").strip(),
        high_threshold_pct=int(round(high_t * 100)),
        medium_threshold_pct=int(round(med_t * 100)),
    )


@app.route("/predict", methods=["GET", "POST"])
def predict() -> str:
    """Individual customer churn prediction form and risk assessment workspace."""
    best_name = get_active_model_name()
    high_t, med_t = get_thresholds()
    result: Dict[str, Any] | None = None
    errors: List[str] = []

    default_form = {
        "CreditScore": "650",
        "Geography": "France",
        "Gender": "Male",
        "Age": "38",
        "Tenure": "5",
        "Balance": "75000",
        "NumOfProducts": "2",
        "HasCrCard": "1",
        "IsActiveMember": "1",
        "EstimatedSalary": "95000",
    }
    form_values = default_form.copy()

    if request.method == "GET" and any(k in request.args for k in FEATURE_COLUMNS):
        for k in FEATURE_COLUMNS:
            if k in request.args:
                form_values[k] = request.args.get(k, form_values[k])

    if request.method == "POST":
        form_values = {k: request.form.get(k, "") for k in FEATURE_COLUMNS}
        parsed, errors = validate_single_customer_input(form_values)
        if not errors:
            try:
                result = predict_single(parsed, high_threshold=high_t, medium_threshold=med_t)
                log_individual_prediction(parsed, result, source="Individual Form", model_used=result["model_used"])
                logger.info("Scored individual profile | risk=%s prob=%.2f%%", result["risk_level"], result["churn_probability"])
            except Exception:
                logger.exception("Individual prediction failed")
                errors.append("Unable to complete prediction right now. Please try again shortly.")

    return render_template(
        "prediction.html",
        form_values=form_values,
        result=result,
        errors=errors,
        best_model=best_name,
        high_threshold_pct=int(round(high_t * 100)),
        medium_threshold_pct=int(round(med_t * 100)),
        disclaimer=DISCLAIMER,
    )


@app.route("/batch", methods=["GET", "POST"])
def batch_prediction() -> str:
    """Batch CSV upload, secure validation, ML scoring, filtering, and export."""
    best_name = get_active_model_name()
    high_t, med_t = get_thresholds()
    summary: Dict[str, Any] | None = None
    preview_rows: List[Dict[str, Any]] = []
    preview_columns: List[str] = []
    download_token: str | None = None
    error_message: str | None = None
    uploaded_filename: str | None = None

    if request.method == "POST":
        file = request.files.get("file")
        if file is None or not file.filename:
            error_message = "Please select a CSV file to upload."
        elif not _allowed_file(file.filename):
            error_message = "Invalid file type. Only .csv files are supported."
        else:
            uploaded_filename = secure_filename(file.filename) or "customers_batch.csv"
            try:
                raw_bytes = file.read()
                if not raw_bytes:
                    raise ValueError("Uploaded file is empty.")
                try:
                    raw_df = pd.read_csv(io.BytesIO(raw_bytes))
                except UnicodeDecodeError:
                    raw_df = pd.read_csv(io.BytesIO(raw_bytes), encoding="latin-1")

                results_df, summary = predict_batch(raw_df, high_threshold=high_t, medium_threshold=med_t)

                download_token = uuid.uuid4().hex[:12]
                out_path = os.path.join(Config.BATCH_DIR, f"batch_{download_token}.csv")
                results_df.to_csv(out_path, index=False)

                log_batch_prediction(
                    safe_filename=uploaded_filename,
                    summary=summary,
                    download_token=download_token,
                    model_used=summary["model_used"],
                )
                logger.info("Scored batch upload | records=%d high_risk=%d", summary["total_customers"], summary["high_risk"])

                preferred = [
                    "CustomerId",
                    "Surname",
                    "Geography",
                    "Gender",
                    "Age",
                    "Balance",
                    "NumOfProducts",
                    "IsActiveMember",
                    "Churn_Probability_%",
                    "Prediction_Label",
                    "Risk_Level",
                    "Primary_Recommendation",
                ]
                preview_columns = [c for c in preferred if c in results_df.columns] or list(results_df.columns)
                sorted_preview = results_df.sort_values(by="Churn_Probability_%", ascending=False).head(250)
                preview_rows = sorted_preview[preview_columns].to_dict(orient="records")
            except ValueError as exc:
                error_message = str(exc)
            except Exception:
                logger.exception("Batch scoring failed")
                error_message = "Unable to process this CSV file. Please verify its formatting and required columns."

    return render_template(
        "batch_prediction.html",
        summary=summary,
        preview_rows=preview_rows,
        preview_columns=preview_columns,
        download_token=download_token,
        error_message=error_message,
        uploaded_filename=uploaded_filename,
        required_columns=FEATURE_COLUMNS,
        best_model=best_name,
        high_threshold_pct=int(round(high_t * 100)),
        medium_threshold_pct=int(round(med_t * 100)),
        recent_batches=_get_recent_batches(),
    )


@app.route("/models")
def model_performance() -> str:
    """Model Performance comparison dashboard (Random Forest vs. XGBoost)."""
    metrics = load_json_safe(Config.METRICS_PATH)
    best_name = metrics.get("best_model", "")
    best_metrics = metrics.get("models", {}).get(best_name, {})
    metadata = load_model_metadata()

    eval_charts = [
        {"file": "roc_curve_comparison.png", "title": "ROC Curve Comparison", "desc": "Random Forest vs. XGBoost sensitivity/specificity trade-off."},
        {"file": "model_comparison.png", "title": "Model Performance Comparison", "desc": "Accuracy, Precision, Recall, F1-score, and ROC-AUC vs. 85% target."},
        {"file": "confusion_matrix_random_forest.png", "title": "Confusion Matrix — Random Forest", "desc": "Hold-out test set classification breakdown."},
        {"file": "confusion_matrix_xgboost.png", "title": "Confusion Matrix — XGBoost", "desc": "Hold-out test set classification breakdown."},
        {"file": "feature_importance_random_forest.png", "title": "Feature Importance — Random Forest", "desc": "Top drivers ranked by impurity reduction."},
        {"file": "feature_importance_xgboost.png", "title": "Feature Importance — XGBoost", "desc": "Top drivers ranked by gradient-boosted gain."},
    ]

    return render_template(
        "models.html",
        metrics=metrics,
        best_metrics=best_metrics,
        metadata=metadata,
        eval_charts=eval_charts,
    )


@app.route("/history")
def history() -> str:
    """SQLite-backed Prediction History (individual & batch runs, privacy-safe)."""
    event_type = request.args.get("type", "ALL").strip()
    risk_filter = request.args.get("risk", "ALL").strip()
    search_q = request.args.get("q", "").strip()
    rows, total = query_history(event_type=event_type, risk_level=risk_filter, search=search_q, limit=150)
    summary = get_history_summary()

    return render_template(
        "history.html",
        rows=rows,
        total=total,
        summary=summary,
        filter_type=event_type,
        filter_risk=risk_filter,
        filter_q=search_q,
    )


@app.route("/history/export")
def export_history_csv() -> Response:
    """Export filtered SQLite prediction history to CSV."""
    event_type = request.args.get("type", "ALL").strip()
    risk_filter = request.args.get("risk", "ALL").strip()
    search_q = request.args.get("q", "").strip()
    rows, _ = query_history(event_type=event_type, risk_level=risk_filter, search=search_q, limit=5000)

    output = io.StringIO()
    cols = [
        "id",
        "event_type",
        "source",
        "reference_label",
        "geography",
        "gender",
        "age",
        "tenure",
        "credit_score",
        "balance",
        "num_products",
        "is_active",
        "churn_probability",
        "predicted_churn",
        "risk_level",
        "model_used",
        "record_count",
        "high_risk_count",
        "medium_risk_count",
        "low_risk_count",
        "created_at",
    ]
    writer = csv.DictWriter(output, fieldnames=cols, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)

    buf = io.BytesIO(output.getvalue().encode("utf-8"))
    buf.seek(0)
    return send_file(
        buf,
        as_attachment=True,
        download_name="churnguard_prediction_history.csv",
        mimetype="text/csv",
    )


@app.route("/settings", methods=["GET"])
def settings() -> str:
    """Platform configuration, configurable thresholds, runtime status, and API docs."""
    metrics = load_json_safe(Config.METRICS_PATH)
    eda_summary = load_json_safe(Config.EDA_SUMMARY_PATH)
    metadata = load_model_metadata()
    high_t, med_t = get_thresholds()

    model_loaded = False
    model_class = "Unavailable"
    try:
        artifacts = load_artifacts()
        model_class = type(artifacts["model"]).__name__
        model_loaded = True
    except Exception:
        logger.warning("Model artifacts check returned unavailable")

    return render_template(
        "settings.html",
        metrics=metrics,
        eda=eda_summary,
        metadata=metadata,
        model_loaded=model_loaded,
        model_class=model_class,
        geo_map=GEOGRAPHY_MAP,
        gender_map=GENDER_MAP,
        high_threshold=int(round(high_t * 100)),
        medium_threshold=int(round(med_t * 100)),
        feature_columns=FEATURE_COLUMNS,
        max_upload_mb=Config.MAX_CONTENT_LENGTH // (1024 * 1024),
        threshold_saved=request.args.get("saved") == "1",
        threshold_error=request.args.get("err", ""),
    )


@app.route("/settings/thresholds", methods=["POST"])
def update_settings_thresholds() -> Response:
    """Persist configurable High/Medium risk thresholds in SQLite."""
    try:
        high_pct = float(request.form.get("high_threshold", 70))
        med_pct = float(request.form.get("medium_threshold", 40))
        high_f, med_f = validate_thresholds(high_pct / 100.0, med_pct / 100.0)
        save_thresholds(high_f, med_f)
        logger.info("Updated risk thresholds | medium=%.0f%% high=%.0f%%", med_f * 100, high_f * 100)
        return redirect(url_for("settings", saved="1"))
    except ValueError as exc:
        return redirect(url_for("settings", err=str(exc)))
    except Exception:
        logger.exception("Threshold update failed")
        return redirect(url_for("settings", err="Failed to save risk thresholds."))


# ---------------------------------------------------------------------------
# Downloads & Static Chart Serving
# ---------------------------------------------------------------------------

@app.route("/download/batch/<token>")
def download_batch_results(token: str) -> Response:
    """Download scored batch prediction CSV safely by token."""
    if not token.isalnum() or len(token) > 24:
        abort(400)
    target = os.path.join(Config.BATCH_DIR, f"batch_{token}.csv")
    if not os.path.exists(target):
        abort(404)
    return send_file(
        target,
        as_attachment=True,
        download_name=f"churn_predictions_{token}.csv",
        mimetype="text/csv",
    )


@app.route("/download/sample")
def download_sample_csv() -> Response:
    """Provide a realistic 25-row sample CSV ready for testing batch prediction."""
    if not os.path.exists(Config.DATASET_PATH):
        abort(404)
    df = pd.read_csv(Config.DATASET_PATH).head(25)
    if "Exited" in df.columns:
        df = df.drop(columns=["Exited"])
    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return send_file(
        buf,
        as_attachment=True,
        download_name="sample_customers_batch.csv",
        mimetype="text/csv",
    )


@app.route("/outputs/charts/<path:filename>")
def serve_chart(filename: str) -> Response:
    """Serve generated EDA and evaluation PNG charts safely."""
    return send_from_directory(Config.CHARTS_DIR, filename)


@app.route("/favicon.ico")
def favicon() -> Response:
    return Response(status=204)


# ---------------------------------------------------------------------------
# JSON API Endpoints (never expose file paths or internal exceptions)
# ---------------------------------------------------------------------------

@app.route("/api/predict", methods=["POST"])
def api_predict() -> tuple[Response, int]:
    """REST API endpoint for single customer churn prediction."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON body. Expected an object with customer features."}), 400

    parsed, errors = validate_single_customer_input(payload)
    if errors:
        return jsonify({"error": "Validation failed", "details": errors}), 422

    try:
        high_t, med_t = get_thresholds()
        result = predict_single(parsed, high_threshold=high_t, medium_threshold=med_t)
        log_individual_prediction(parsed, result, source="REST API", model_used=result["model_used"])
        return jsonify(result), 200
    except Exception:
        logger.exception("API prediction error")
        return jsonify({"error": "Prediction service temporarily unavailable."}), 500


@app.route("/api/dashboard-data", methods=["GET"])
def api_dashboard_data() -> Response:
    """Return real EDA, evaluation metrics, thresholds, and portfolio analytics JSON."""
    portfolio, high_t, med_t = _get_active_risk_summary()
    return jsonify(
        {
            "metrics": load_json_safe(Config.METRICS_PATH),
            "eda": load_json_safe(Config.EDA_SUMMARY_PATH),
            "analytics": get_portfolio_analytics(),
            "portfolio": portfolio,
            "thresholds": {"high": int(round(high_t * 100)), "medium": int(round(med_t * 100))},
        }
    )


@app.route("/api/customers", methods=["GET"])
def api_customers() -> Response:
    """Paginated, searchable customer risk registry backed by real scored CSV."""
    df = get_portfolio_df()
    if df.empty:
        return jsonify({"total": 0, "page": 1, "per_page": 15, "pages": 0, "rows": []})

    query = request.args.get("q", "").strip().lower()
    risk = request.args.get("risk", "ALL").strip()
    geo = request.args.get("geo", "ALL").strip()
    sort_by = request.args.get("sort", "Churn_Probability").strip()
    order = request.args.get("order", "desc").strip().lower()

    try:
        page = max(1, int(request.args.get("page", 1)))
        per_page = min(100, max(5, int(request.args.get("per_page", 15))))
    except ValueError:
        page, per_page = 1, 15

    filtered = df
    high_t, med_t = get_thresholds()
    if risk in {"High Risk", "Medium Risk", "Low Risk"}:
        probs = filtered["Churn_Probability"] / 100.0
        if risk == "High Risk":
            filtered = filtered[probs >= high_t]
        elif risk == "Medium Risk":
            filtered = filtered[(probs >= med_t) & (probs < high_t)]
        else:
            filtered = filtered[probs < med_t]

    if geo in {"France", "Germany", "Spain"}:
        filtered = filtered[filtered["Geography"] == geo]
    if query:
        id_match = filtered["CustomerId"].astype(str).str.contains(query, case=False, na=False)
        name_match = filtered["Surname"].astype(str).str.lower().str.contains(query, na=False)
        geo_match = filtered["Geography"].astype(str).str.lower().str.contains(query, na=False)
        filtered = filtered[id_match | name_match | geo_match]

    allowed_sorts = {"Churn_Probability", "Balance", "Age", "CreditScore", "Tenure", "CustomerId"}
    if sort_by not in allowed_sorts:
        sort_by = "Churn_Probability"
    filtered = filtered.sort_values(by=sort_by, ascending=(order == "asc"))

    total = len(filtered)
    pages = max(1, (total + per_page - 1) // per_page) if total else 0
    start = (page - 1) * per_page
    slice_df = filtered.iloc[start : start + per_page].copy()

    # Reflect active configurable thresholds dynamically in returned Risk_Level
    probs_slice = slice_df["Churn_Probability"] / 100.0
    slice_df["Risk_Level"] = [
        "High Risk" if p >= high_t else ("Medium Risk" if p >= med_t else "Low Risk")
        for p in probs_slice
    ]

    cols = [
        "CustomerId",
        "Surname",
        "Geography",
        "Gender",
        "Age",
        "Tenure",
        "CreditScore",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
        "Exited",
        "Churn_Probability",
        "Predicted_Churn",
        "Risk_Level",
        "Recommended_Action",
    ]
    available = [c for c in cols if c in slice_df.columns]
    return jsonify(
        {
            "total": int(total),
            "page": page,
            "per_page": per_page,
            "pages": pages,
            "rows": slice_df[available].to_dict(orient="records"),
        }
    )


@app.route("/api/history", methods=["GET"])
def api_history() -> Response:
    """Return paginated SQLite prediction history JSON."""
    event_type = request.args.get("type", "ALL").strip()
    risk_filter = request.args.get("risk", "ALL").strip()
    search_q = request.args.get("q", "").strip()
    try:
        limit = min(200, max(1, int(request.args.get("limit", 50))))
        offset = max(0, int(request.args.get("offset", 0)))
    except ValueError:
        limit, offset = 50, 0
    rows, total = query_history(event_type=event_type, risk_level=risk_filter, search=search_q, limit=limit, offset=offset)
    return jsonify({"total": total, "rows": rows, "summary": get_history_summary()})


@app.route("/api/activity", methods=["GET"])
def api_activity() -> Response:
    """Return recent prediction activity entries from SQLite."""
    return jsonify({"activity": get_recent_activity(limit=12)})


@app.route("/api/settings/thresholds", methods=["GET", "POST"])
def api_thresholds() -> tuple[Response, int]:
    """Read or update configurable risk thresholds."""
    if request.method == "GET":
        high_t, med_t = get_thresholds()
        return jsonify({"high": int(round(high_t * 100)), "medium": int(round(med_t * 100))}), 200

    payload = request.get_json(silent=True) or {}
    try:
        high_f, med_f = validate_thresholds(float(payload["high"]) / 100.0, float(payload["medium"]) / 100.0)
        save_thresholds(high_f, med_f)
        return jsonify({"high": int(round(high_f * 100)), "medium": int(round(med_f * 100))}), 200
    except (KeyError, TypeError, ValueError) as exc:
        return jsonify({"error": str(exc) if isinstance(exc, ValueError) else "Provide numeric 'high' and 'medium' percentages."}), 422


@app.route("/health", methods=["GET"])
def health() -> tuple[Response, int]:
    """Service health check (never leaks filesystem paths or exception internals)."""
    try:
        artifacts = load_artifacts()
        model_type = type(artifacts["model"]).__name__
        meta = load_model_metadata()
        return (
            jsonify(
                {
                    "status": "healthy",
                    "model_loaded": model_type,
                    "version": meta.get("version", Config.APP_VERSION),
                }
            ),
            200,
        )
    except Exception:
        logger.exception("Health check degraded")
        return jsonify({"status": "degraded"}), 503


# ---------------------------------------------------------------------------
# Error Handlers
# ---------------------------------------------------------------------------

@app.errorhandler(404)
def not_found(_err: Any) -> tuple[Any, int]:
    if request.path.startswith("/api/"):
        return jsonify({"error": "Endpoint not found."}), 404
    return (
        render_template(
            "base.html",
            error_code=404,
            error_title="Page Not Found",
            error_message="The page or resource you requested does not exist.",
        ),
        404,
    )


@app.errorhandler(413)
def payload_too_large(_err: Any) -> tuple[Any, int]:
    if request.path.startswith("/api/"):
        return jsonify({"error": "Uploaded payload exceeds the 16 MB size limit."}), 413
    return (
        render_template(
            "base.html",
            error_code=413,
            error_title="File Too Large",
            error_message="Uploaded CSV exceeds the 16 MB limit. Please upload a smaller batch file.",
        ),
        413,
    )


@app.errorhandler(500)
def server_error(_err: Any) -> tuple[Any, int]:
    if request.path.startswith("/api/"):
        return jsonify({"error": "Internal server error."}), 500
    return (
        render_template(
            "base.html",
            error_code=500,
            error_title="Internal Server Error",
            error_message="An unexpected error occurred while processing your request.",
        ),
        500,
    )


if __name__ == "__main__":
    app.run(host=Config.HOST, port=Config.PORT, debug=False)
