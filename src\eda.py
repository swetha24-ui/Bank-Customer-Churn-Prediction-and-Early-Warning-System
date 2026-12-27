"""
Extended Exploratory Data Analysis (EDA) module under src/.
Preserves all 7 existing charts from eda.py and adds the 3 missing standalone charts:
- credit_score_distribution.png
- tenure_analysis.png
- active_inactive_churn.png
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import Config
from eda import (  # noqa: F401
    CHARTS_DIR,
    CORAL,
    NAVY,
    RESULTS_DIR,
    SLATE,
    TEAL,
    _apply_theme,
    build_eda_summary,
    run_eda as _run_base_eda,
)
from preprocessing import TARGET_COLUMN, load_dataset


def plot_credit_score_distribution(df: pd.DataFrame, output_dir: str = CHARTS_DIR) -> str:
    """Save credit score distribution by churn outcome (KDE histogram + boxplot)."""
    _apply_theme()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    fig.suptitle("Credit Score Distribution & Churn Comparison", fontsize=14.5, fontweight="bold", color=NAVY, y=1.02)

    retained = df.loc[df[TARGET_COLUMN] == 0, "CreditScore"]
    churned = df.loc[df[TARGET_COLUMN] == 1, "CreditScore"]

    sns.histplot(retained, kde=True, stat="density", bins=30, color=TEAL, alpha=0.45, label="Retained (0)", ax=ax1)
    sns.histplot(churned, kde=True, stat="density", bins=30, color=CORAL, alpha=0.45, label="Churned (1)", ax=ax1)
    ax1.set_title("Density Overlay", color=NAVY)
    ax1.set_xlabel("Credit Score")
    ax1.set_ylabel("Density")
    ax1.legend(frameon=True, facecolor="white")
    sns.despine(ax=ax1)

    sns.boxplot(
        data=df.assign(Status=df[TARGET_COLUMN].map({0: "Retained", 1: "Churned"})),
        x="Status",
        y="CreditScore",
        hue="Status",
        palette={"Retained": TEAL, "Churned": CORAL},
        legend=False,
        width=0.5,
        ax=ax2,
    )
    ax2.set_title("Score Spread by Status", color=NAVY)
    ax2.set_xlabel("")
    ax2.set_ylabel("Credit Score")
    sns.despine(ax=ax2)

    path = os.path.join(output_dir, "credit_score_distribution.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_tenure_analysis(df: pd.DataFrame, output_dir: str = CHARTS_DIR) -> str:
    """Save customer tenure volume and churn rate chart."""
    _apply_theme()
    grp = df.groupby("Tenure")[TARGET_COLUMN].agg(["count", "sum", "mean"]).sort_index()
    rates = grp["mean"] * 100
    overall_rate = float(df[TARGET_COLUMN].mean() * 100)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    fig.suptitle("Tenure Analysis: Volume & Churn Rate", fontsize=14.5, fontweight="bold", color=NAVY, y=1.02)

    ax1.bar(grp.index, grp["count"], color="#CBD5E1", edgecolor="white", label="Total Accounts")
    ax1.bar(grp.index, grp["sum"], color=CORAL, edgecolor="white", label="Churned")
    ax1.set_xticks(grp.index)
    ax1.set_title("Account Volume by Tenure", color=NAVY)
    ax1.set_xlabel("Tenure (Years)")
    ax1.set_ylabel("Customer Count")
    ax1.legend(frameon=True, facecolor="white")
    sns.despine(ax=ax1)

    ax2.plot(grp.index, rates.values, marker="o", linewidth=2.4, markersize=7, color=NAVY, label="Churn Rate (%)")
    ax2.fill_between(grp.index, rates.values, alpha=0.12, color=TEAL)
    ax2.axhline(overall_rate, color=CORAL, linestyle="--", linewidth=1.3, label=f"Overall ({overall_rate:.1f}%)")
    ax2.set_xticks(grp.index)
    ax2.set_ylim(0, max(rates.values) * 1.32)
    ax2.set_title("Churn Rate by Tenure", color=NAVY)
    ax2.set_xlabel("Tenure (Years)")
    ax2.set_ylabel("Churn Rate (%)")
    ax2.legend(frameon=True, facecolor="white")
    sns.despine(ax=ax2)

    path = os.path.join(output_dir, "tenure_analysis.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_active_inactive_churn(df: pd.DataFrame, output_dir: str = CHARTS_DIR) -> str:
    """Save active vs. inactive customer churn comparison chart."""
    _apply_theme()
    labels = ["Inactive (0)", "Active (1)"]
    ct = pd.crosstab(df["IsActiveMember"], df[TARGET_COLUMN]).reindex([0, 1]).fillna(0)
    rates = (ct[1] / ct.sum(axis=1) * 100).values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.suptitle("Active vs. Inactive Customer Churn", fontsize=14.5, fontweight="bold", color=NAVY, y=1.02)

    x = range(len(labels))
    w = 0.35
    ax1.bar([i - w / 2 for i in x], ct[0].values, width=w, color=TEAL, label="Retained (0)", edgecolor="white")
    ax1.bar([i + w / 2 for i in x], ct[1].values, width=w, color=CORAL, label="Churned (1)", edgecolor="white")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels, fontweight="bold")
    ax1.set_title("Customer Count by Engagement", color=NAVY)
    ax1.set_ylabel("Number of Customers")
    ax1.legend(frameon=True, facecolor="white")
    sns.despine(ax=ax1)

    bars = ax2.bar(labels, rates, width=0.52, color=[CORAL, TEAL], edgecolor="white")
    for bar, r in zip(bars, rates):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{r:.2f}%",
            ha="center",
            fontsize=11,
            fontweight="bold",
            color=NAVY,
        )
    ax2.set_ylim(0, max(rates) * 1.25)
    ax2.set_title("Churn Rate (%) by Engagement", color=NAVY)
    ax2.set_ylabel("Churn Rate (%)")
    sns.despine(ax=ax2)

    path = os.path.join(output_dir, "active_inactive_churn.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def generate_extended_charts(df: pd.DataFrame | None = None, output_dir: str = CHARTS_DIR) -> List[str]:
    """Generate the 3 additional standalone EDA charts and return saved paths."""
    os.makedirs(output_dir, exist_ok=True)
    if df is None:
        df = load_dataset(Config.DATASET_PATH)
    return [
        plot_credit_score_distribution(df, output_dir),
        plot_tenure_analysis(df, output_dir),
        plot_active_inactive_churn(df, output_dir),
    ]


def run_eda(output_dir: str = CHARTS_DIR) -> Dict[str, Any]:
    """Run full EDA including all 10 charts."""
    summary = _run_base_eda()
    df = load_dataset(Config.DATASET_PATH)
    generate_extended_charts(df, output_dir)
    all_charts = [
        "churn_distribution.png",
        "geography_churn.png",
        "gender_churn.png",
        "age_distribution.png",
        "balance_analysis.png",
        "credit_score_distribution.png",
        "tenure_analysis.png",
        "active_inactive_churn.png",
        "correlation_heatmap.png",
        "feature_relationship_analysis.png",
    ]
    summary["charts"] = all_charts
    summary["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    summary_path = os.path.join(RESULTS_DIR, "eda_summary.json")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


if __name__ == "__main__":
    run_eda()
