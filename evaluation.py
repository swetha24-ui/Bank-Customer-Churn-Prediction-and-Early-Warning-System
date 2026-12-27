"""
Model evaluation metrics, 5-Fold Stratified Cross-Validation, evaluation
chart generation, model selection, customer risk classification, and
personalized retention recommendation engine.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from preprocessing import BASE_DIR

CHARTS_DIR = os.path.join(BASE_DIR, "outputs", "charts")

# Palette aligned with EDA charts and Flask UI
NAVY = "#0B1F3A"
TEAL = "#0EA5A4"
CORAL = "#E63946"
AMBER = "#F59E0B"
EMERALD = "#10B981"
SLATE = "#64748B"

# Risk thresholds defined in specification
HIGH_RISK_THRESHOLD = 0.70
MEDIUM_RISK_THRESHOLD = 0.40


# ---------------------------------------------------------------------------
# Classification Evaluation & Cross-Validation
# ---------------------------------------------------------------------------

def evaluate_classifier(
    model_name: str,
    fitted_model: Any,
    X_test_transformed: np.ndarray,
    y_test: np.ndarray | pd.Series,
    cv_pipeline: Pipeline,
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Evaluate a trained classifier on the hold-out test set and run leakage-free
    5-Fold Stratified Cross-Validation on the training set using a full Pipeline.
    """
    y_pred = fitted_model.predict(X_test_transformed)
    y_proba = fitted_model.predict_proba(X_test_transformed)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    # Downsample ROC curve coordinates for lightweight JSON rendering in Chart.js
    step = max(1, len(fpr) // 120)
    fpr_ds = [round(float(v), 4) for v in fpr[::step]]
    tpr_ds = [round(float(v), 4) for v in tpr[::step]]
    if fpr_ds[-1] != 1.0 or tpr_ds[-1] != 1.0:
        fpr_ds.append(1.0)
        tpr_ds.append(1.0)

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    cv_scores = cross_validate(
        cv_pipeline,
        X_train_raw,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
    )

    result: Dict[str, Any] = {
        "model_name": model_name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "confusion_matrix": {
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "cv_5fold": {
            metric: {
                "mean": round(float(np.mean(cv_scores[f"test_{metric}"])), 4),
                "std": round(float(np.std(cv_scores[f"test_{metric}"])), 4),
            }
            for metric in scoring
        },
        "roc_curve": {
            "fpr": fpr_ds,
            "tpr": tpr_ds,
            "fpr_full": fpr,
            "tpr_full": tpr,
        },
    }
    return result


def select_best_model(evaluations: Dict[str, Dict[str, Any]]) -> Tuple[str, str]:
    """
    Select the best model based on churn recall, precision, F1-score, and ROC-AUC.

    Uses an equally weighted composite score over the four primary churn metrics:
        composite = 0.25 * Recall + 0.25 * Precision + 0.25 * F1 + 0.25 * ROC-AUC
    Returns (best_model_name, selection_rationale).
    """
    scored: List[Tuple[float, str]] = []
    for name, m in evaluations.items():
        composite = (m["recall"] + m["precision"] + m["f1_score"] + m["roc_auc"]) / 4.0
        m["composite_score"] = round(float(composite), 4)
        scored.append((composite, name))

    scored.sort(key=lambda item: (item[0], evaluations[item[1]]["roc_auc"], evaluations[item[1]]["f1_score"]), reverse=True)
    best_name = scored[0][1]
    best_m = evaluations[best_name]

    other_parts = []
    for _, name in scored[1:]:
        om = evaluations[name]
        other_parts.append(
            f"{name} (composite={om['composite_score']:.4f}, Recall={om['recall']:.4f}, "
            f"Precision={om['precision']:.4f}, F1={om['f1_score']:.4f}, ROC-AUC={om['roc_auc']:.4f})"
        )

    rationale = (
        f"{best_name} achieved the highest balanced score across Recall, Precision, F1-score, and ROC-AUC "
        f"(composite={best_m['composite_score']:.4f}, Recall={best_m['recall']:.4f}, "
        f"Precision={best_m['precision']:.4f}, F1={best_m['f1_score']:.4f}, ROC-AUC={best_m['roc_auc']:.4f})"
    )
    if other_parts:
        rationale += f", outperforming {'; '.join(other_parts)}."
    else:
        rationale += "."

    return best_name, rationale


# ---------------------------------------------------------------------------
# Evaluation Chart Generation
# ---------------------------------------------------------------------------

def _apply_eval_theme() -> None:
    sns.set_theme(style="whitegrid", font_scale=1.0)
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.titleweight": "bold",
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def plot_roc_comparison(evaluations: Dict[str, Dict[str, Any]], output_dir: str = CHARTS_DIR) -> str:
    """Plot and save ROC curve comparison for all evaluated models."""
    _apply_eval_theme()
    fig, ax = plt.subplots(figsize=(8, 6))

    palette = {"Random Forest": TEAL, "XGBoost": NAVY}
    for name, metrics in evaluations.items():
        fpr = metrics["roc_curve"]["fpr_full"]
        tpr = metrics["roc_curve"]["tpr_full"]
        auc = metrics["roc_auc"]
        ax.plot(fpr, tpr, linewidth=2.5, color=palette.get(name, CORAL), label=f"{name} (AUC = {auc:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.4, color=SLATE, label="Random Classifier (AUC = 0.5000)")
    ax.fill_between([0, 1], [0, 1], color="#E2E8F0", alpha=0.25)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=11)
    ax.set_title("ROC Curve Comparison: Random Forest vs. XGBoost", fontsize=14, color=NAVY, pad=12)
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=10.5)
    sns.despine(ax=ax)

    path = os.path.join(output_dir, "roc_curve_comparison.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_confusion_matrix(model_name: str, cm_dict: Dict[str, Any], output_dir: str = CHARTS_DIR) -> str:
    """Plot and save a detailed confusion matrix heatmap for one model."""
    _apply_eval_theme()
    matrix = np.array(cm_dict["matrix"])
    row_totals = matrix.sum(axis=1, keepdims=True)
    pcts = np.divide(matrix, row_totals, out=np.zeros_like(matrix, dtype=float), where=row_totals != 0) * 100

    labels = np.array(
        [[f"{matrix[i, j]:,}\n({pcts[i, j]:.1f}%)" for j in range(2)] for i in range(2)]
    )

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    cmap = sns.light_palette(NAVY if model_name == "XGBoost" else TEAL, as_cmap=True)
    sns.heatmap(
        matrix,
        annot=labels,
        fmt="",
        cmap=cmap,
        cbar=False,
        linewidths=2,
        linecolor="white",
        annot_kws={"size": 12.5, "weight": "bold"},
        xticklabels=["Predicted Retained (0)", "Predicted Churned (1)"],
        yticklabels=["Actual Retained (0)", "Actual Churned (1)"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13.5, color=NAVY, pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)

    slug = model_name.lower().replace(" ", "_")
    path = os.path.join(output_dir, f"confusion_matrix_{slug}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_feature_importance(
    model_name: str,
    importances: List[Tuple[str, float]],
    output_dir: str = CHARTS_DIR,
) -> str:
    """Plot and save horizontal feature importance bar chart for one model."""
    _apply_eval_theme()
    sorted_imp = sorted(importances, key=lambda x: x[1])
    features = [item[0] for item in sorted_imp]
    scores = [item[1] for item in sorted_imp]

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    bar_color = NAVY if model_name == "XGBoost" else TEAL
    colors = [CORAL if i >= len(scores) - 3 else bar_color for i in range(len(scores))]
    bars = ax.barh(features, scores, color=colors, edgecolor="white", height=0.68)
    for bar, score in zip(bars, scores):
        ax.text(score + max(scores) * 0.015, bar.get_y() + bar.get_height() / 2, f"{score:.4f}", va="center", fontsize=9.5, color=NAVY, fontweight="bold")
    ax.set_xlim(0, max(scores) * 1.18)
    ax.set_xlabel("Importance Score", fontsize=11)
    ax.set_title(f"Feature Importance — {model_name} (Top 3 Highlighted)", fontsize=13.5, color=NAVY, pad=12)
    sns.despine(ax=ax)

    slug = model_name.lower().replace(" ", "_")
    path = os.path.join(output_dir, f"feature_importance_{slug}.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_model_comparison(evaluations: Dict[str, Dict[str, Any]], output_dir: str = CHARTS_DIR) -> str:
    """Plot grouped bar chart comparing Accuracy, Precision, Recall, F1, and ROC-AUC."""
    _apply_eval_theme()
    metric_keys = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

    x = np.arange(len(metric_keys))
    width = 0.34
    fig, ax = plt.subplots(figsize=(10.5, 5.6))

    palette = {"Random Forest": TEAL, "XGBoost": NAVY}
    model_names = list(evaluations.keys())
    for idx, name in enumerate(model_names):
        vals = [evaluations[name][k] * 100 for k in metric_keys]
        offset = (idx - (len(model_names) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=name, color=palette.get(name, CORAL), edgecolor="white", linewidth=1.2)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.0,
                f"{v:.1f}%",
                ha="center",
                fontsize=8.8,
                fontweight="bold",
                color=NAVY,
            )

    ax.axhline(85, color=CORAL, linestyle="--", linewidth=1.2, alpha=0.85, label="Target Benchmark (85%)")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=11, fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Model Performance Comparison (Hold-Out Test Set)", fontsize=14, color=NAVY, pad=30)
    ax.legend(frameon=True, facecolor="white", loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=3)
    sns.despine(ax=ax)

    path = os.path.join(output_dir, "model_comparison.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def generate_evaluation_charts(
    evaluations: Dict[str, Dict[str, Any]],
    feature_importances: Dict[str, List[Tuple[str, float]]],
    output_dir: str = CHARTS_DIR,
) -> List[str]:
    """Generate and save all evaluation plots."""
    os.makedirs(output_dir, exist_ok=True)
    saved = [
        plot_roc_comparison(evaluations, output_dir),
        plot_model_comparison(evaluations, output_dir),
    ]
    for name, metrics in evaluations.items():
        saved.append(plot_confusion_matrix(name, metrics["confusion_matrix"], output_dir))
        if name in feature_importances:
            saved.append(plot_feature_importance(name, feature_importances[name], output_dir))
    return saved


# ---------------------------------------------------------------------------
# Customer Risk Classification & Retention Recommendations
# ---------------------------------------------------------------------------

def classify_risk(probability: float) -> str:
    """
    Classify churn probability into standardized banking risk tiers.

    - High Risk:   Probability >= 70%
    - Medium Risk: Probability >= 40% and < 70%
    - Low Risk:    Probability < 40%
    """
    if probability >= HIGH_RISK_THRESHOLD:
        return "High Risk"
    if probability >= MEDIUM_RISK_THRESHOLD:
        return "Medium Risk"
    return "Low Risk"


def get_risk_metadata(risk_level: str) -> Dict[str, str]:
    """Return UI styling metadata and SLA guidance for each risk tier."""
    mapping = {
        "High Risk": {
            "badge_class": "danger",
            "color": CORAL,
            "priority": "Immediate Intervention",
            "sla": "Within 24 hours",
            "owner": "Senior Relationship Manager & Retention Desk",
        },
        "Medium Risk": {
            "badge_class": "warning",
            "color": AMBER,
            "priority": "Proactive Engagement",
            "sla": "Within 7 days",
            "owner": "Branch Advisory & CRM Automation",
        },
        "Low Risk": {
            "badge_class": "success",
            "color": EMERALD,
            "priority": "Standard Nurture & Growth",
            "sla": "Quarterly review cycle",
            "owner": "Digital Engagement & Loyalty Program",
        },
    }
    return mapping.get(risk_level, mapping["Low Risk"])


def generate_retention_recommendations(
    customer: Dict[str, Any],
    probability: float,
    risk_level: str | None = None,
) -> Dict[str, Any]:
    """
    Produce structured, actionable retention recommendations tailored to both
    the customer's risk tier and their specific banking profile drivers.
    """
    level = risk_level or classify_risk(probability)
    drivers: List[str] = []
    actions: List[str] = []

    # Risk-tier baseline strategy
    if level == "High Risk":
        summary = "Critical churn alert: prioritize direct personal outreach and a tailored retention package immediately."
        actions.extend(
            [
                "Assign a dedicated Relationship Manager for a personal check-in call within 24 hours.",
                "Offer a targeted fee waiver, preferential savings APY, or loyalty cashback incentive.",
            ]
        )
    elif level == "Medium Risk":
        summary = "Elevated churn signal: strengthen product stickiness and resolve potential friction before disengagement deepens."
        actions.extend(
            [
                "Trigger a personalized outreach email and SMS satisfaction pulse survey within 7 days.",
                "Schedule a complimentary financial health review to align products with customer goals.",
            ]
        )
    else:
        summary = "Healthy retention profile: maintain relationship quality and explore measured cross-sell opportunities."
        actions.extend(
            [
                "Enroll or upgrade customer benefits within the standard rewards and loyalty program.",
                "Share digital banking tips and periodic portfolio check-ins to sustain engagement.",
            ]
        )

    # Profile-specific driver analysis
    age = float(customer.get("Age", 0) or 0)
    balance = float(customer.get("Balance", 0) or 0)
    products = int(float(customer.get("NumOfProducts", 1) or 1))
    is_active = int(float(customer.get("IsActiveMember", 1) or 1))
    geography = str(customer.get("Geography", "")).strip()
    credit_score = float(customer.get("CreditScore", 650) or 650)
    has_card = int(float(customer.get("HasCrCard", 1) or 1))
    tenure = int(float(customer.get("Tenure", 5) or 5))

    if is_active == 0:
        drivers.append("Inactive membership status increases disengagement risk.")
        actions.append("Launch a re-engagement campaign offering bonus rewards for monthly app logins or bill pay setup.")

    if age >= 45:
        drivers.append("Customer is in a higher-churn age cohort (45+).")
        actions.append("Provide dedicated wealth-planning advisory, retirement options, or simplified branch/phone support.")

    if products >= 3:
        drivers.append(f"High product count ({products} products) often correlates with account complexity or fee fatigue.")
        actions.append("Conduct an account consolidation review to eliminate overlapping fees and simplify billing.")
    elif products == 1 and level != "Low Risk":
        drivers.append("Single-product relationship lowers switching costs.")
        actions.append("Cross-sell a complementary zero-fee product (e.g., high-yield savings or automated deposit bundle).")

    if geography.lower() == "germany":
        drivers.append("Regional churn rate in Germany is historically elevated.")
        actions.append("Benchmark deposit rates and service SLAs against local German competitors and highlight local benefits.")

    if balance >= 100000:
        drivers.append(f"High account balance (${balance:,.0f}) represents significant revenue exposure.")
        actions.append("Protect deposits with a VIP relationship tier, preferential rate lock, or priority service desk.")
    elif balance == 0 and level != "Low Risk":
        drivers.append("Zero account balance signals dormant funds held at another institution.")
        actions.append("Offer a direct-deposit or balance-transfer bonus to re-activate primary banking usage.")

    if credit_score < 600:
        drivers.append(f"Lower credit score ({int(credit_score)}) may indicate financial stress.")
        actions.append("Offer financial wellness coaching, flexible repayment terms, or a secured credit-builder option.")

    if has_card == 0 and level == "Low Risk":
        actions.append("Introduce a tailored no-annual-fee credit card with everyday cashback perks.")

    if tenure <= 2 and level != "Low Risk":
        drivers.append(f"Early tenure ({tenure} yrs) indicates onboarding relationship is not yet cemented.")
        actions.append("Run a structured onboarding check-in to confirm smooth digital setup and resolve early friction.")

    if not drivers:
        drivers.append("Balanced account profile with no dominant churn warning signals.")

    meta = get_risk_metadata(level)
    return {
        "risk_level": level,
        "summary": summary,
        "priority": meta["priority"],
        "sla": meta["sla"],
        "owner": meta["owner"],
        "badge_class": meta["badge_class"],
        "color": meta["color"],
        "drivers": drivers,
        "recommendations": actions[:5],
    }

