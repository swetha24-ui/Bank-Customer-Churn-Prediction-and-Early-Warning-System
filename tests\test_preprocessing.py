"""Automated unit tests for dataset loading, encoding, and leakage-free preprocessing."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from src.preprocessing import (
    FEATURE_COLUMNS,
    GENDER_MAP,
    GEOGRAPHY_MAP,
    build_preprocessor,
    load_dataset,
    normalize_features,
    prepare_train_test_split,
    validate_single_customer_input,
)


class TestPreprocessing(unittest.TestCase):
    def test_dataset_loading_and_shape(self):
        df = load_dataset(Config.DATASET_PATH)
        self.assertEqual(df.shape[0], 10000)
        self.assertEqual(df.shape[1], 14)
        self.assertIn("Exited", df.columns)

    def test_encoding_mappings(self):
        self.assertEqual(GEOGRAPHY_MAP, {"France": 0, "Germany": 1, "Spain": 2})
        self.assertEqual(GENDER_MAP, {"Female": 0, "Male": 1})

    def test_stratified_split_and_no_identifiers(self):
        df = load_dataset(Config.DATASET_PATH)
        X_train, X_test, y_train, y_test = prepare_train_test_split(df, test_size=0.2, random_state=42)
        self.assertEqual(len(X_train), 8000)
        self.assertEqual(len(X_test), 2000)
        self.assertEqual(list(X_train.columns), FEATURE_COLUMNS)
        for col in ("RowNumber", "CustomerId", "Surname", "Exited"):
            self.assertNotIn(col, X_train.columns)
        # Stratification preserves churn ratio closely
        self.assertAlmostEqual(y_train.mean(), y_test.mean(), places=3)

    def test_pipeline_transforms_cleanly(self):
        df = load_dataset(Config.DATASET_PATH).head(200)
        X_train, X_test, _, _ = prepare_train_test_split(df, test_size=0.2, random_state=42)
        prep = build_preprocessor()
        Xt_train = prep.fit_transform(X_train)
        Xt_test = prep.transform(X_test)
        self.assertEqual(Xt_train.shape[1], len(FEATURE_COLUMNS))
        self.assertEqual(Xt_test.shape[1], len(FEATURE_COLUMNS))

    def test_normalize_drops_extra_columns(self):
        df = load_dataset(Config.DATASET_PATH).head(5)
        df = df.assign(UnexpectedExtraCol="ignore_me")
        norm = normalize_features(df, require_all_columns=True)
        self.assertEqual(list(norm.columns), FEATURE_COLUMNS)

    def test_single_input_validation(self):
        valid = {
            "CreditScore": "650",
            "Geography": "Germany",
            "Gender": "Female",
            "Age": "45",
            "Tenure": "4",
            "Balance": "120000",
            "NumOfProducts": "2",
            "HasCrCard": "1",
            "IsActiveMember": "0",
            "EstimatedSalary": "80000",
        }
        parsed, errors = validate_single_customer_input(valid)
        self.assertEqual(errors, [])
        self.assertEqual(parsed["Geography"], "Germany")

        invalid = {**valid, "Age": "12", "Geography": "Mars"}
        _, bad_errors = validate_single_customer_input(invalid)
        self.assertGreaterEqual(len(bad_errors), 2)


if __name__ == "__main__":
    unittest.main()
