"""Automated Flask route, API, upload security, and error-handling tests."""

import io
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from database.db import init_db
import app as app_module


class TestFlaskRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls._orig_db = Config.DATABASE_PATH
        Config.DATABASE_PATH = os.path.join(cls._tmp.name, "test_routes.db")
        init_db(Config.DATABASE_PATH)
        app_module.app.config["TESTING"] = True
        cls.client = app_module.app.test_client()

    @classmethod
    def tearDownClass(cls):
        Config.DATABASE_PATH = cls._orig_db
        cls._tmp.cleanup()

    def test_all_page_routes_return_200(self):
        for route in ["/", "/dashboard", "/analytics", "/predict", "/batch", "/models", "/history", "/settings"]:
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200, f"Route failed: {route}")

    def test_health_and_json_apis(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertEqual(data["status"], "healthy")
        self.assertNotIn("best_model.pkl", str(data))

        r2 = self.client.get("/api/dashboard-data")
        self.assertEqual(r2.status_code, 200)
        self.assertIn("portfolio", r2.get_json())

        r3 = self.client.get("/api/customers?page=1&per_page=10")
        self.assertEqual(r3.status_code, 200)
        self.assertEqual(len(r3.get_json()["rows"]), 10)

    def test_api_predict_validation_and_history_logging(self):
        bad = self.client.post("/api/predict", json={"Age": 10})
        self.assertEqual(bad.status_code, 422)

        ok = self.client.post(
            "/api/predict",
            json={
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
            },
        )
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.get_json()["risk_level"], "High Risk")

        hist = self.client.get("/api/history").get_json()
        self.assertGreaterEqual(hist["total"], 1)

        csv_exp = self.client.get("/history/export")
        self.assertEqual(csv_exp.status_code, 200)
        self.assertIn(b"churn_probability", csv_exp.data)

    def test_batch_rejects_invalid_extension(self):
        resp = self.client.post(
            "/batch",
            data={"file": (io.BytesIO(b"hello"), "malware.exe")},
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Invalid file type", resp.data)

    def test_api_404_returns_json(self):
        resp = self.client.get("/api/does-not-exist")
        self.assertEqual(resp.status_code, 404)
        self.assertIn("error", resp.get_json())

    def test_all_10_eda_charts_servable(self):
        expected = [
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
        for fname in expected:
            r = self.client.get(f"/outputs/charts/{fname}")
            self.assertEqual(r.status_code, 200, f"Missing chart: {fname}")


if __name__ == "__main__":
    unittest.main()
