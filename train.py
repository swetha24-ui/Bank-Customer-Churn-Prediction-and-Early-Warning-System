"""
End-to-end training pipeline for the Bank Customer Churn Prediction and
Early Warning System.

Workflow:
1. Load & inspect dataset/Churn_Modelling.csv
2. Generate & save all EDA visualizations (outputs/charts/)
3. Split data 80:20 (stratified) and build leakage-free preprocessing pipeline
4. Train Random Forest and XGBoost classifiers with specified hyperparameters
5. Evaluate both models (test metrics + 5-Fold Stratified Cross-Validation)
6. Select the best model based on Recall, Precision, F1-score, and ROC-AUC
7. Generate evaluation charts and risk predictions across the portfolio
8. Save models/best_model.pkl, models/preprocessor.pkl, and outputs/results/*
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from eda import run_eda
from evaluation import (
    HIGH_RISK_THRESHOLD,
    MEDIUM_RISK_THRESHOLD,
    classify_risk,
    evaluate_classifier,
    generate_evaluation_charts,
    generate_retention_recommendations,
    select_best_model,
)
from preprocessing import (
    BASE_DIR,
    DEFAULT_DATASET_PATH,
    MODELS_DIR,
    PREPROCESSOR_PATH,
    TARGET_COLUMN,
    build_preprocessor,
    get_transformed_feature_names,
    inspect_dataset,
    load_dataset,
    normalize_features,
    prepare_train_test_split,
    save_preprocessor,
)

RESULTS_DIR = os.path.join(BASE_DIR, "outputs", "results")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
METRICS_PATH = os.path.join(RESULTS_DIR, "metrics.json")
COMPARISON_CSV_PATH = os.path.join(RESULTS_DIR, "model_comparison.csv")
RISK_PREDICTIONS_PATH = os.path.join(RESULTS_DIR, "customer_risk_predictions.csv")


def build_models() -> Dict[str, Any]:
    """Instantiate the two specified classification models."""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=2.0,
            eval_metric="logloss",
            random_state=42,
        ),
    }


def extract_feature_importances(
    fitted_model: Any,
    feature_names: List[str],
) -> List[Tuple[str, float]]:
    """Extract normalized feature importances sorted descending."""
    raw_imp = getattr(fitted_model, "feature_importances_", None)
    if raw_imp is None:
        return []
    total = float(np.sum(raw_imp)) or 1.0
    pairs = [(name, round(float(val / total), 4)) for name, val in zip(feature_names, raw_imp)]
    pairs.sort(key=lambda item: item[1], reverse=True)
    return pairs


def _build_benchmark_notes(evaluations: Dict[str, Dict[str, Any]], best_name: str) -> List[str]:
    """Generate honest, data-driven notes comparing actual metrics to target benchmarks."""
    notes: List[str] = []
    acc_target = 0.85
    auc_target = 0.85

    best = evaluations[best_name]
    if best["accuracy"] >= acc_target:
        notes.append(f"{best_name} met the Accuracy benchmark ({best['accuracy']*100:.2f}% >= 85.0%).")
    else:
        gap = (acc_target - best["accuracy"]) * 100
        notes.append(
            f"{best_name} Accuracy is {best['accuracy']*100:.2f}%, which is {gap:.2f} percentage points below "
            "the 85.0% target. This reflects class-imbalance weighting (class_weight='balanced' / "
            "scale_pos_weight=2.0), which intentionally trades some overall accuracy and precision to "
            f"capture more actual churners (Recall = {best['recall']*100:.2f}%)."
        )

    if best["roc_auc"] >= auc_target:
        notes.append(f"{best_name} met the ROC-AUC benchmark ({best['roc_auc']:.4f} >= 0.8500).")
    else:
        gap = auc_target - best["roc_auc"]
        notes.append(
            f"{best_name} ROC-AUC is {best['roc_auc']:.4f}, which is {gap:.4f} below the 0.8500 target "
            "using the specified hyperparameters on this hold-out split."
        )

    return notes


def run_training_pipeline(dataset_path: str = DEFAULT_DATASET_PATH) -> Dict[str, Any]:
    """Execute the complete EDA, training, evaluation, and artifact export pipeline."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 72)
    print("  Bank Customer Churn Prediction and Early Warning System - Training")
    print("=" * 72)

    # 1. Load & inspect dataset
    df = load_dataset(dataset_path)
    inspection = inspect_dataset(df)
    print(
        f"[DATA] Loaded {inspection['shape'][0]:,} rows x {inspection['shape'][1]} cols | "
        f"Missing: {inspection['total_missing']} | Duplicates: {inspection['duplicate_rows']} | "
        f"Churn rate: {inspection['churn_rate']*100:.2f}%"
    )

    # 2. Generate EDA visualizations
    run_eda(dataset_path)

    # 3. Stratified 80:20 split + fit preprocessor ONLY on training split
    X_train_raw, X_test_raw, y_train, y_test = prepare_train_test_split(df, test_size=0.2, random_state=42)
    print(
        f"[SPLIT] Train: {len(X_train_raw):,} rows (churn={y_train.mean()*100:.2f}%) | "
        f"Test: {len(X_test_raw):,} rows (churn={y_test.mean()*100:.2f}%)"
    )

    preprocessor = build_preprocessor()
    X_train_transformed = preprocessor.fit_transform(X_train_raw)
    X_test_transformed = preprocessor.transform(X_test_raw)
    feature_names = get_transformed_feature_names()

    # 4. Train and evaluate both models (with leakage-free CV pipelines)
    model_defs = build_models()
    fitted_models: Dict[str, Any] = {}
    evaluations: Dict[str, Dict[str, Any]] = {}
    feature_importances: Dict[str, List[Tuple[str, float]]] = {}

    for name, model in model_defs.items():
        print(f"\n[TRAIN] Fitting {name}...")
        model.fit(X_train_transformed, y_train)
        fitted_models[name] = model

        # Separate unfitted pipeline for 5-Fold CV so scaler/encoder are refit inside each fold
        cv_model = build_models()[name]
        cv_pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", cv_model),
            ]
        )

        metrics = evaluate_classifier(
            model_name=name,
            fitted_model=model,
            X_test_transformed=X_test_transformed,
            y_test=y_test,
            cv_pipeline=cv_pipeline,
            X_train_raw=X_train_raw,
            y_train=y_train,
            cv_splits=5,
            random_state=42,
        )
        evaluations[name] = metrics
        feature_importances[name] = extract_feature_importances(model, feature_names)

        print(
            f"[EVAL]  {name} | Acc: {metrics['accuracy']*100:.2f}% | Prec: {metrics['precision']*100:.2f}% | "
            f"Rec: {metrics['recall']*100:.2f}% | F1: {metrics['f1_score']*100:.2f}% | ROC-AUC: {metrics['roc_auc']:.4f}"
        )
        cv = metrics["cv_5fold"]
        print(
            f"[5-CV]  {name} | Acc: {cv['accuracy']['mean']*100:.2f}±{cv['accuracy']['std']*100:.2f}% | "
            f"F1: {cv['f1']['mean']*100:.2f}±{cv['f1']['std']*100:.2f}% | "
            f"AUC: {cv['roc_auc']['mean']:.4f}±{cv['roc_auc']['std']:.4f}"
        )

    # 5. Select best model
    best_model_name, selection_rationale = select_best_model(evaluations)
    best_model = fitted_models[best_model_name]
    print(f"\n[SELECT] Best Model: {best_model_name}")
    print(f"[SELECT] Reason: {selection_rationale}")

    # 6. Generate evaluation charts
    eval_charts = generate_evaluation_charts(evaluations, feature_importances)
    print(f"[CHARTS] Saved {len(eval_charts)} evaluation charts in outputs/charts/.")

    # 7. Save preprocessor and best model via Joblib
    save_preprocessor(preprocessor, PREPROCESSOR_PATH)
    joblib.dump(best_model, BEST_MODEL_PATH)
    print(f"[SAVE] Saved preprocessor to '{PREPROCESSOR_PATH}'.")
    print(f"[SAVE] Saved best model ({best_model_name}) to '{BEST_MODEL_PATH}'.")

    # 8. Score the entire customer portfolio for dashboard risk summary
    X_all_raw = normalize_features(df, require_all_columns=True)
    X_all_transformed = preprocessor.transform(X_all_raw)
    all_probas = best_model.predict_proba(X_all_transformed)[:, 1]
    all_preds = best_model.predict(X_all_transformed)
    all_risks = [classify_risk(float(p)) for p in all_probas]

    portfolio_df = df.copy()
    portfolio_df["Churn_Probability"] = np.round(all_probas * 100, 2)
    portfolio_df["Predicted_Churn"] = all_preds.astype(int)
    portfolio_df["Risk_Level"] = all_risks
    portfolio_df["Recommended_Action"] = [
        generate_retention_recommendations(row, float(prob), risk)["recommendations"][0]
        for row, prob, risk in zip(X_all_raw.to_dict(orient="records"), all_probas, all_risks)
    ]
    portfolio_df.to_csv(RISK_PREDICTIONS_PATH, index=False)

    high_risk = int(sum(1 for r in all_risks if r == "High Risk"))
    medium_risk = int(sum(1 for r in all_risks if r == "Medium Risk"))
    low_risk = int(sum(1 for r in all_risks if r == "Low Risk"))
    predicted_churn = int(np.sum(all_preds))

    # 9. Save model comparison CSV
    comp_rows = []
    for name, m in evaluations.items():
        comp_rows.append(
            {
                "Model": name,
                "Selected": "Yes" if name == best_model_name else "No",
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1_Score": m["f1_score"],
                "ROC_AUC": m["roc_auc"],
                "Composite_Score": m["composite_score"],
                "CV_Accuracy_Mean": m["cv_5fold"]["accuracy"]["mean"],
                "CV_F1_Mean": m["cv_5fold"]["f1"]["mean"],
                "CV_ROC_AUC_Mean": m["cv_5fold"]["roc_auc"]["mean"],
            }
        )
    pd.DataFrame(comp_rows).to_csv(COMPARISON_CSV_PATH, index=False)

    # 10. Save serializable metrics JSON (strip full numpy arrays)
    serializable_evals: Dict[str, Any] = {}
    for name, m in evaluations.items():
        copy_m = {k: v for k, v in m.items() if k != "roc_curve"}
        copy_m["roc_curve"] = {"fpr": m["roc_curve"]["fpr"], "tpr": m["roc_curve"]["tpr"]}
        copy_m["feature_importance"] = [
            {"feature": f, "importance": imp} for f, imp in feature_importances[name]
        ]
        serializable_evals[name] = copy_m

    benchmark_notes = _build_benchmark_notes(evaluations, best_model_name)
    for note in benchmark_notes:
        print(f"[BENCH] {note}")

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "dataset": {
            "total_customers": inspection["total_customers"],
            "actual_churned": inspection["churned_customers"],
            "actual_retained": inspection["retained_customers"],
            "actual_churn_rate": round(inspection["churn_rate"] * 100, 2),
            "train_size": len(X_train_raw),
            "test_size": len(X_test_raw),
        },
        "best_model": best_model_name,
        "selection_rationale": selection_rationale,
        "benchmark_notes": benchmark_notes,
        "risk_thresholds": {
            "high": int(HIGH_RISK_THRESHOLD * 100),
            "medium": int(MEDIUM_RISK_THRESHOLD * 100),
        },
        "portfolio_risk_summary": {
            "total_customers": len(portfolio_df),
            "predicted_churn": predicted_churn,
            "predicted_churn_rate": round(predicted_churn / len(portfolio_df) * 100, 2),
            "high_risk": high_risk,
            "medium_risk": medium_risk,
            "low_risk": low_risk,
        },
        "models": serializable_evals,
        "evaluation_charts": [os.path.basename(p) for p in eval_charts],
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print(f"[SAVE] Saved metrics report to '{METRICS_PATH}'.")
    print(f"[SAVE] Saved comparison CSV to '{COMPARISON_CSV_PATH}'.")
    print(f"[SAVE] Saved portfolio risk predictions to '{RISK_PREDICTIONS_PATH}'.")
    print("=" * 72)
    return payload


if __name__ == "__main__":
    run_training_pipeline()

