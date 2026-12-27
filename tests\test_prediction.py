"""Automated unit tests for ML inference, batch scoring, risk engine, and SQLite persistence."""

import os
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from database.db import init_db, log_individual_prediction, query_history, save_thresholds, get_thresholds
from src.prediction import load_model_metadata, predict_batch, predict_single
from src.risk_engine import classify_risk, validate_thresholds


class TestPredictionAndRisk(unittest.TestCase):
    def test_model_metadata_exists(self):
        meta = load_model_metadata()
        self.assertIn("model_name", meta)
        self.assertIn("metrics", meta)
        self.assertGreaterEqual(meta["metrics"]["roc_auc"], 0.85)

    def test_risk_thresholds(self):
        self.assertEqual(classify_risk(0.82), "High Risk")
        self.assertEqual(classify_risk(0.55), "Medium Risk")
        self.assertEqual(classify_risk(0.20), "Low Risk")
        self.assertEqual(classify_risk(0.65, high_threshold=0.60, medium_threshold=0.35), "High Risk")
        with self.assertRaises(ValueError):
            validate_thresholds(0.40, 0.70)

    def test_single_prediction_high_vs_low(self):
        high_profile = {
            "CreditScore": 540,
            "Geography": "Germany",
            "Gender": "Female",
            "Age": 52,
            "Tenure": 2,
            "Balance": 142000,
            "NumOfProducts": 3,
            "HasCrCard": 0,
            "IsActiveMember": 0,
            "EstimatedSalary": 135000,
        }
        low_profile = {
            "CreditScore": 760,
            "Geography": "France",
            "Gender": "Male",
            "Age": 31,
            "Tenure": 7,
            "Balance": 55000,
            "NumOfProducts": 2,
            "HasCrCard": 1,
            "IsActiveMember": 1,
            "EstimatedSalary": 88000,
        }
        high_res = predict_single(high_profile)
        low_res = predict_single(low_profile)
        self.assertGreater(high_res["churn_probability"], low_res["churn_probability"])
        self.assertEqual(high_res["risk_level"], "High Risk")
        self.assertEqual(low_res["risk_level"], "Low Risk")
        self.assertTrue(len(high_res["recommendations"]) > 0)
        self.assertIn("disclaimer", high_res)

    def test_batch_prediction_handles_missing_and_extra_cols(self):
        df = pd.read_csv(Config.DATASET_PATH).head(15).drop(columns=["Exited"])
        df.loc[0, "Balance"] = None
        df["NoiseCol"] = "ignored"
        results_df, summary = predict_batch(df)
        self.assertEqual(summary["total_customers"], 15)
        self.assertGreaterEqual(summary["missing_imputed"], 1)
        self.assertIn("Churn_Probability_%", results_df.columns)
        self.assertIn("Risk_Level", results_df.columns)

    def test_sqlite_history_and_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "test.db")
            init_db(db_path)
            save_thresholds(0.75, 0.35, db_path)
            h, m = get_thresholds(db_path)
            self.assertEqual((h, m), (0.75, 0.35))

            sample_customer = {"Geography": "France", "Gender": "Male", "Age": 35, "Balance": 50000, "NumOfProducts": 2, "Tenure": 5, "CreditScore": 700, "IsActiveMember": 1}
            sample_result = {"churn_probability": 12.5, "predicted_churn": 0, "risk_level": "Low Risk"}
            log_individual_prediction(sample_customer, sample_result, source="UnitTest", model_used="XGBoost", db_path=db_path)
            rows, total = query_history(db_path=db_path)
            self.assertEqual(total, 1)
            self.assertEqual(rows[0]["source"], "UnitTest")
            # Confirm no PII columns like surname stored
            self.assertNotIn("surname", rows[0])


if __name__ == "__main__":
    unittest.main()
