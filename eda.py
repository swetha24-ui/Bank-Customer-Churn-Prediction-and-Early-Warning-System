"""
Exploratory Data Analysis (EDA) visualization generator for the
Bank Customer Churn Prediction and Early Warning System.

Generates and saves all 7 required charts to outputs/charts/ plus a
structured summary JSON in outputs/results/eda_summary.json.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from preprocessing import (
    BASE_DIR,
    DEFAULT_DATASET_PATH,
    TARGET_COLUMN,
    encode_dataframe_for_eda,
    inspect_dataset,
    load_dataset,
)

CHARTS_DIR = os.path.join(BASE_DIR, "outputs", "charts")
RESULTS_DIR = os.path.join(BASE_DIR, "outputs", "results")

# Consistent executive banking color palette
NAVY = "#0B1F3A"
TEAL = "#0EA5A4"
CORAL = "#E63946"
AMBER = "#F59E0B"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"


def _apply_theme() -> None:
    """Configure a clean, publication-quality Matplotlib/Seaborn theme."""
    sns.set_theme(style="whitegrid", font_scale=1.0)
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": LIGHT_BG,
            "axes.edgecolor": "#CBD5E1",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def plot_churn_distribution(df: pd.DataFrame, output_dir: str) -> str:
    """Save customer churn distribution (bar + donut chart)."""
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    retained = int(counts.get(0, 0))
    churned = int(counts.get(1, 0))
    labels = ["Retained (0)", "Churned (1)"]
    values = [retained, churned]
    colors = [TEAL, CORAL]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.suptitle("Customer Churn Distribution", fontsize=15, fontweight="bold", color=NAVY, y=1.02)

    bars = ax1.bar(labels, values, color=colors, width=0.55, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, values):
        pct = val / sum(values) * 100
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + sum(values) * 0.015,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color=NAVY,
        )
    ax1.set_title("Customer Count by Status", color=NAVY)
    ax1.set_ylabel("Number of Customers")
    ax1.set_ylim(0, max(values) * 1.2)
    sns.despine(ax=ax1)

    wedges, texts, autotexts = ax2.pie(
        values,
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.76,
        wedgeprops={"width": 0.44, "edgecolor": "white", "linewidth": 2},
        textprops={"color": NAVY, "fontsize": 11, "fontweight": "bold"},
    )
    for at in autotexts:
        at.set_color("white")
    ax2.text(0, 0, f"Total\n{sum(values):,}", ha="center", va="center", fontsize=12, fontweight="bold", color=NAVY)
    ax2.set_title("Retention vs. Churn Share", color=NAVY)

    path = os.path.join(output_dir, "churn_distribution.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_geography_churn(df: pd.DataFrame, output_dir: str) -> str:
    """Save geography-wise churn count and churn rate analysis."""
    ct = pd.crosstab(df["Geography"], df[TARGET_COLUMN])
    ct = ct.reindex(["France", "Germany", "Spain"]).fillna(0)
    rates = (ct[1] / ct.sum(axis=1) * 100).round(2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.9))
    fig.suptitle("Geography-wise Churn Analysis", fontsize=15, fontweight="bold", color=NAVY, y=1.02)

    x = np.arange(len(ct.index))
    width = 0.36
    b0 = ax1.bar(x - width / 2, ct[0], width, label="Retained", color=TEAL, edgecolor="white")
    b1 = ax1.bar(x + width / 2, ct[1], width, label="Churned", color=CORAL, edgecolor="white")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ct.index, fontsize=11, fontweight="bold")
    ax1.set_ylabel("Number of Customers")
    ax1.set_title("Retained vs. Churned by Country", color=NAVY)
    ax1.legend(frameon=True, facecolor="white")
    for bars in (b0, b1):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 45, f"{int(h):,}", ha="center", fontsize=9, color=NAVY)
    sns.despine(ax=ax1)

    rate_colors = [CORAL if r >= 25 else AMBER if r >= 18 else TEAL for r in rates.values]
    rbars = ax2.bar(ct.index, rates.values, color=rate_colors, width=0.52, edgecolor="white", linewidth=1.5)
    for bar, r in zip(rbars, rates.values):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{r:.1f}%",
            ha="center",
            fontsize=11,
            fontweight="bold",
            color=NAVY,
        )
    ax2.axhline(df[TARGET_COLUMN].mean() * 100, color=NAVY, linestyle="--", linewidth=1.3, label=f"Overall ({df[TARGET_COLUMN].mean()*100:.1f}%)")
    ax2.set_ylabel("Churn Rate (%)")
    ax2.set_ylim(0, max(rates.values) * 1.25)
    ax2.set_title("Churn Rate by Country", color=NAVY)
    ax2.legend(frameon=True, facecolor="white")
    sns.despine(ax=ax2)

    path = os.path.join(output_dir, "geography_churn.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_gender_churn(df: pd.DataFrame, output_dir: str) -> str:
    """Save gender-wise churn count and churn rate analysis."""
    ct = pd.crosstab(df["Gender"], df[TARGET_COLUMN])
    ct = ct.reindex(["Female", "Male"]).fillna(0)
    rates = (ct[1] / ct.sum(axis=1) * 100).round(2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.suptitle("Gender-wise Churn Analysis", fontsize=15, fontweight="bold", color=NAVY, y=1.02)

    x = np.arange(len(ct.index))
    width = 0.34
    b0 = ax1.bar(x - width / 2, ct[0], width, label="Retained", color=TEAL, edgecolor="white")
    b1 = ax1.bar(x + width / 2, ct[1], width, label="Churned", color=CORAL, edgecolor="white")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ct.index, fontsize=11, fontweight="bold")
    ax1.set_ylabel("Number of Customers")
    ax1.set_title("Retained vs. Churned by Gender", color=NAVY)
    ax1.legend(frameon=True, facecolor="white")
    for bars in (b0, b1):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 50, f"{int(h):,}", ha="center", fontsize=9.5, color=NAVY)
    sns.despine(ax=ax1)

    rbars = ax2.bar(ct.index, rates.values, color=[CORAL, NAVY], width=0.45, edgecolor="white", linewidth=1.5)
    for bar, r in zip(rbars, rates.values):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.7,
            f"{r:.1f}%",
            ha="center",
            fontsize=11,
            fontweight="bold",
            color=NAVY,
        )
    ax2.axhline(df[TARGET_COLUMN].mean() * 100, color=AMBER, linestyle="--", linewidth=1.5, label=f"Overall ({df[TARGET_COLUMN].mean()*100:.1f}%)")
    ax2.set_ylabel("Churn Rate (%)")
    ax2.set_ylim(0, max(rates.values) * 1.28)
    ax2.set_title("Churn Rate by Gender", color=NAVY)
    ax2.legend(frameon=True, facecolor="white")
    sns.despine(ax=ax2)

    path = os.path.join(output_dir, "gender_churn.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_age_distribution(df: pd.DataFrame, output_dir: str) -> str:
    """Save age distribution histogram/KDE and boxplot segmented by churn."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.9))
    fig.suptitle("Customer Age Distribution & Churn", fontsize=15, fontweight="bold", color=NAVY, y=1.02)

    sns.histplot(
        data=df,
        x="Age",
        hue=TARGET_COLUMN,
        bins=32,
        kde=True,
        stat="density",
        common_norm=False,
        palette={0: TEAL, 1: CORAL},
        alpha=0.45,
        ax=ax1,
    )
    ax1.set_title("Age Density: Retained vs. Churned", color=NAVY)
    ax1.set_xlabel("Age (Years)")
    ax1.set_ylabel("Density")
    ax1.legend(title="Status", labels=["Churned (1)", "Retained (0)"], frameon=True, facecolor="white")
    sns.despine(ax=ax1)

    plot_df = df.copy()
    plot_df["Status"] = plot_df[TARGET_COLUMN].map({0: "Retained", 1: "Churned"})
    sns.boxplot(
        data=plot_df,
        x="Status",
        y="Age",
        hue="Status",
        order=["Retained", "Churned"],
        palette={"Retained": TEAL, "Churned": CORAL},
        legend=False,
        width=0.45,
        ax=ax2,
    )
    medians = plot_df.groupby("Status")["Age"].median()
    for i, label in enumerate(["Retained", "Churned"]):
        ax2.text(i, medians[label] + 1.2, f"Median: {medians[label]:.0f}", ha="center", fontweight="bold", color="white", fontsize=9.5)
    ax2.set_title("Age Spread by Churn Status", color=NAVY)
    ax2.set_xlabel("")
    ax2.set_ylabel("Age (Years)")
    sns.despine(ax=ax2)

    path = os.path.join(output_dir, "age_distribution.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_balance_analysis(df: pd.DataFrame, output_dir: str) -> str:
    """Save account balance distribution and zero-vs-positive balance churn rate."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.9))
    fig.suptitle("Customer Balance Analysis", fontsize=15, fontweight="bold", color=NAVY, y=1.02)

    positive = df[df["Balance"] > 0]
    sns.histplot(
        data=positive,
        x="Balance",
        hue=TARGET_COLUMN,
        bins=28,
        kde=True,
        palette={0: TEAL, 1: CORAL},
        alpha=0.48,
        ax=ax1,
    )
    ax1.set_title("Positive Account Balance Distribution", color=NAVY)
    ax1.set_xlabel("Account Balance")
    ax1.set_ylabel("Number of Customers")
    ax1.legend(title="Status", labels=["Churned (1)", "Retained (0)"], frameon=True, facecolor="white")
    sns.despine(ax=ax1)

    bal_df = df.copy()
    bal_df["BalanceBand"] = pd.cut(
        bal_df["Balance"],
        bins=[-1, 0, 75000, 125000, 175000, 300000],
        labels=["Zero\n($0)", "Low\n($1-75k)", "Mid\n($75-125k)", "High\n($125-175k)", "Premium\n(>$175k)"],
    )
    rates = bal_df.groupby("BalanceBand", observed=False)[TARGET_COLUMN].agg(["count", "mean"])
    rates["pct"] = rates["mean"] * 100
    colors = [CORAL if p >= 25 else AMBER if p >= 18 else TEAL for p in rates["pct"].values]
    bars = ax2.bar(rates.index.astype(str), rates["pct"].values, color=colors, width=0.6, edgecolor="white")
    for bar, (_, row) in zip(bars, rates.iterrows()):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.7,
            f"{row['pct']:.1f}%\n(n={int(row['count'])})",
            ha="center",
            fontsize=8.8,
            fontweight="bold",
            color=NAVY,
        )
    ax2.set_title("Churn Rate by Balance Segment", color=NAVY)
    ax2.set_ylabel("Churn Rate (%)")
    ax2.set_ylim(0, max(rates["pct"].values) * 1.28)
    sns.despine(ax=ax2)

    path = os.path.join(output_dir, "balance_analysis.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_correlation_heatmap(df: pd.DataFrame, output_dir: str) -> str:
    """Save Pearson correlation heatmap across encoded numeric features."""
    encoded = encode_dataframe_for_eda(df)
    cols = [
        "CreditScore",
        "Geography_Code",
        "Gender_Code",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
        TARGET_COLUMN,
    ]
    rename_map = {"Geography_Code": "Geography", "Gender_Code": "Gender"}
    corr = encoded[cols].rename(columns=rename_map).corr()

    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-0.45,
        vmax=0.45,
        center=0,
        square=True,
        linewidths=0.6,
        linecolor="white",
        cbar_kws={"shrink": 0.82, "label": "Pearson Correlation"},
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap (Encoded Variables)", fontsize=14, fontweight="bold", color=NAVY, pad=14)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)

    path = os.path.join(output_dir, "correlation_heatmap.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_feature_relationships(df: pd.DataFrame, output_dir: str) -> str:
    """Save multi-panel feature relationship analysis against churn."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2))
    fig.suptitle("Feature Relationship Analysis with Churn", fontsize=15, fontweight="bold", color=NAVY, y=1.01)

    # Panel 1: Number of Products
    ax = axes[0, 0]
    prod = df.groupby("NumOfProducts")[TARGET_COLUMN].agg(["count", "mean"])
    prod["pct"] = prod["mean"] * 100
    colors = [CORAL if p >= 40 else AMBER if p >= 20 else TEAL for p in prod["pct"]]
    bars = ax.bar(prod.index.astype(str), prod["pct"], color=colors, width=0.55, edgecolor="white")
    for bar, (_, row) in zip(bars, prod.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{row['pct']:.1f}%\n(n={int(row['count'])})",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color=NAVY,
        )
    ax.set_title("Churn Rate by Number of Products", color=NAVY)
    ax.set_xlabel("Number of Products")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_ylim(0, 118)
    sns.despine(ax=ax)

    # Panel 2: Active Membership
    ax = axes[0, 1]
    act = df.groupby("IsActiveMember")[TARGET_COLUMN].agg(["count", "mean"])
    act["pct"] = act["mean"] * 100
    labels = ["Inactive (0)", "Active (1)"]
    bars = ax.bar(labels, act["pct"].values, color=[CORAL, TEAL], width=0.45, edgecolor="white")
    for bar, (_, row) in zip(bars, act.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{row['pct']:.1f}%\n(n={int(row['count'])})",
            ha="center",
            fontsize=9.5,
            fontweight="bold",
            color=NAVY,
        )
    ax.set_title("Churn Rate by Member Activity", color=NAVY)
    ax.set_ylabel("Churn Rate (%)")
    ax.set_ylim(0, max(act["pct"].values) * 1.28)
    sns.despine(ax=ax)

    # Panel 3: Age vs CreditScore scatter (sampled for legibility)
    ax = axes[1, 0]
    sample = df.sample(n=min(2500, len(df)), random_state=42)
    retained_s = sample[sample[TARGET_COLUMN] == 0]
    churned_s = sample[sample[TARGET_COLUMN] == 1]
    ax.scatter(retained_s["Age"], retained_s["CreditScore"], s=14, alpha=0.35, color=TEAL, label="Retained (0)")
    ax.scatter(churned_s["Age"], churned_s["CreditScore"], s=18, alpha=0.55, color=CORAL, label="Churned (1)")
    ax.set_title("Age vs. Credit Score (Sample n=2,500)", color=NAVY)
    ax.set_xlabel("Age (Years)")
    ax.set_ylabel("Credit Score")
    ax.legend(frameon=True, facecolor="white")
    sns.despine(ax=ax)

    # Panel 4: Tenure vs Churn Rate
    ax = axes[1, 1]
    ten = df.groupby("Tenure")[TARGET_COLUMN].mean() * 100
    ax.plot(ten.index, ten.values, marker="o", linewidth=2.4, markersize=7, color=NAVY)
    ax.fill_between(ten.index, ten.values, alpha=0.12, color=TEAL)
    ax.axhline(df[TARGET_COLUMN].mean() * 100, color=CORAL, linestyle="--", linewidth=1.3, label=f"Overall ({df[TARGET_COLUMN].mean()*100:.1f}%)")
    ax.set_xticks(ten.index)
    ax.set_title("Churn Rate Across Customer Tenure", color=NAVY)
    ax.set_xlabel("Tenure (Years)")
    ax.set_ylabel("Churn Rate (%)")
    ax.set_ylim(0, max(ten.values) * 1.3)
    ax.legend(frameon=True, facecolor="white")
    sns.despine(ax=ax)

    fig.tight_layout()
    path = os.path.join(output_dir, "feature_relationship_analysis.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def build_eda_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute structured EDA statistics for dashboard interactive charts."""
    summary = inspect_dataset(df)

    # Geography breakdown
    geo_grp = df.groupby("Geography")[TARGET_COLUMN].agg(["count", "sum", "mean"])
    geography_stats = [
        {
            "geography": geo,
            "total": int(row["count"]),
            "churned": int(row["sum"]),
            "retained": int(row["count"] - row["sum"]),
            "churn_rate": round(float(row["mean"] * 100), 2),
        }
        for geo, row in geo_grp.reindex(["France", "Germany", "Spain"]).iterrows()
    ]

    # Gender breakdown
    gender_grp = df.groupby("Gender")[TARGET_COLUMN].agg(["count", "sum", "mean"])
    gender_stats = [
        {
            "gender": g,
            "total": int(row["count"]),
            "churned": int(row["sum"]),
            "retained": int(row["count"] - row["sum"]),
            "churn_rate": round(float(row["mean"] * 100), 2),
        }
        for g, row in gender_grp.reindex(["Female", "Male"]).iterrows()
    ]

    # Age bands
    age_df = df.copy()
    age_df["AgeBand"] = pd.cut(
        age_df["Age"],
        bins=[17, 29, 39, 49, 59, 100],
        labels=["18-29", "30-39", "40-49", "50-59", "60+"],
    )
    age_grp = age_df.groupby("AgeBand", observed=False)[TARGET_COLUMN].agg(["count", "sum", "mean"])
    age_stats = [
        {
            "band": str(band),
            "total": int(row["count"]),
            "churned": int(row["sum"]),
            "churn_rate": round(float(row["mean"] * 100), 2),
        }
        for band, row in age_grp.iterrows()
    ]

    # Number of products
    prod_grp = df.groupby("NumOfProducts")[TARGET_COLUMN].agg(["count", "sum", "mean"])
    product_stats = [
        {
            "products": int(p),
            "total": int(row["count"]),
            "churned": int(row["sum"]),
            "churn_rate": round(float(row["mean"] * 100), 2),
        }
        for p, row in prod_grp.iterrows()
    ]

    # Active member
    active_grp = df.groupby("IsActiveMember")[TARGET_COLUMN].agg(["count", "sum", "mean"])
    activity_stats = [
        {
            "status": "Active" if int(k) == 1 else "Inactive",
            "total": int(row["count"]),
            "churned": int(row["sum"]),
            "churn_rate": round(float(row["mean"] * 100), 2),
        }
        for k, row in active_grp.iterrows()
    ]

    summary.update(
        {
            "geography_stats": geography_stats,
            "gender_stats": gender_stats,
            "age_stats": age_stats,
            "product_stats": product_stats,
            "activity_stats": activity_stats,
            "zero_balance_count": int((df["Balance"] == 0).sum()),
            "zero_balance_churn_rate": round(float(df.loc[df["Balance"] == 0, TARGET_COLUMN].mean() * 100), 2),
            "avg_age_churned": round(float(df.loc[df[TARGET_COLUMN] == 1, "Age"].mean()), 1),
            "avg_age_retained": round(float(df.loc[df[TARGET_COLUMN] == 0, "Age"].mean()), 1),
            "avg_balance_churned": round(float(df.loc[df[TARGET_COLUMN] == 1, "Balance"].mean()), 2),
            "avg_balance_retained": round(float(df.loc[df[TARGET_COLUMN] == 0, "Balance"].mean()), 2),
        }
    )
    return summary


def run_eda(dataset_path: str = DEFAULT_DATASET_PATH, output_dir: str = CHARTS_DIR) -> Dict[str, Any]:
    """Run full EDA, save all 7 charts, and persist eda_summary.json."""
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    _apply_theme()
    df = load_dataset(dataset_path)

    charts = [
        plot_churn_distribution(df, output_dir),
        plot_geography_churn(df, output_dir),
        plot_gender_churn(df, output_dir),
        plot_age_distribution(df, output_dir),
        plot_balance_analysis(df, output_dir),
        plot_correlation_heatmap(df, output_dir),
        plot_feature_relationships(df, output_dir),
    ]

    summary = build_eda_summary(df)
    summary["charts"] = [os.path.basename(c) for c in charts]

    summary_path = os.path.join(RESULTS_DIR, "eda_summary.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"[EDA] Generated {len(charts)} charts in '{output_dir}'.")
    print(f"[EDA] Saved summary to '{summary_path}'.")
    return summary


if __name__ == "__main__":
    run_eda()

