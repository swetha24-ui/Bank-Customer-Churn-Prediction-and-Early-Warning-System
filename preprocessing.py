"""
Data loading, inspection, cleaning, validation, and preprocessing pipeline
for the Bank Customer Churn Prediction and Early Warning System.

All preprocessing transformations are encapsulated in a Scikit-learn
Pipeline / ColumnTransformer so that training, cross-validation, individual
prediction, and batch prediction apply identical transformations without
data leakage.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Project Constants & Schema Definition
# ---------------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATASET_PATH = os.path.join(BASE_DIR, "dataset", "Churn_Modelling.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
PREPROCESSOR_PATH = os.path.join(MODELS_DIR, "preprocessor.pkl")

DROP_COLUMNS: List[str] = ["RowNumber", "CustomerId", "Surname"]
TARGET_COLUMN: str = "Exited"

# Explicit categorical encodings requested by the specification:
# Geography: France=0, Germany=1, Spain=2
# Gender:    Female=0, Male=1
GEOGRAPHY_CATEGORIES: List[str] = ["France", "Germany", "Spain"]
GENDER_CATEGORIES: List[str] = ["Female", "Male"]

GEOGRAPHY_MAP: Dict[str, int] = {name: idx for idx, name in enumerate(GEOGRAPHY_CATEGORIES)}
GENDER_MAP: Dict[str, int] = {name: idx for idx, name in enumerate(GENDER_CATEGORIES)}

NUMERIC_FEATURES: List[str] = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
CATEGORICAL_FEATURES: List[str] = ["Geography", "Gender"]
FEATURE_COLUMNS: List[str] = [
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]

# Validation bounds for individual & batch customer inputs
NUMERIC_BOUNDS: Dict[str, Tuple[float, float]] = {
    "CreditScore": (300, 900),
    "Age": (18, 100),
    "Tenure": (0, 15),
    "Balance": (0, 1_000_000),
    "NumOfProducts": (1, 10),
    "HasCrCard": (0, 1),
    "IsActiveMember": (0, 1),
    "EstimatedSalary": (0, 1_000_000),
}

# Lookup dictionaries for forgiving normalization (e.g. case-insensitive or numeric inputs)
_GEO_REVERSE = {str(v): k for k, v in GEOGRAPHY_MAP.items()}
_GEO_LOWER = {k.lower(): k for k in GEOGRAPHY_CATEGORIES}
_GENDER_REVERSE = {str(v): k for k, v in GENDER_MAP.items()}
_GENDER_LOWER = {k.lower(): k for k in GENDER_CATEGORIES}


# ---------------------------------------------------------------------------
# Dataset Loading & Inspection
# ---------------------------------------------------------------------------

def load_dataset(filepath: str = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load the Bank Customer Churn CSV dataset and verify required columns."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'. Please place Churn_Modelling.csv in dataset/."
        )
    df = pd.read_csv(filepath)
    if df.empty:
        raise ValueError("Loaded dataset is empty.")

    required = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    return df


def inspect_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Return a structured inspection summary of the raw dataset."""
    churn_counts = df[TARGET_COLUMN].value_counts().sort_index().to_dict() if TARGET_COLUMN in df.columns else {}
    total = len(df)
    churned = int(churn_counts.get(1, 0))
    retained = int(churn_counts.get(0, 0))

    summary = {
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {col: int(cnt) for col, cnt in df.isna().sum().items()},
        "total_missing": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "total_customers": total,
        "retained_customers": retained,
        "churned_customers": churned,
        "churn_rate": round(churned / total, 4) if total else 0.0,
        "numeric_summary": df[NUMERIC_FEATURES].describe().round(2).to_dict(),
    }
    return summary


# ---------------------------------------------------------------------------
# Input Normalization & Validation Helpers
# ---------------------------------------------------------------------------

def _normalize_category(series: pd.Series, lower_map: Dict[str, str], reverse_map: Dict[str, str]) -> pd.Series:
    """Normalize string or already-encoded categorical values to canonical labels."""
    def _convert(val: Any) -> Any:
        if pd.isna(val):
            return np.nan
        text = str(val).strip()
        if not text:
            return np.nan
        # Handle float-like numeric strings such as "0.0"
        if text in reverse_map:
            return reverse_map[text]
        try:
            as_float = float(text)
            if as_float.is_integer():
                key = str(int(as_float))
                if key in reverse_map:
                    return reverse_map[key]
        except ValueError:
            pass
        return lower_map.get(text.lower(), np.nan)

    return series.map(_convert)


def drop_identifier_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop non-predictive identifier columns if present."""
    cols_to_drop = [c for c in DROP_COLUMNS if c in df.columns]
    return df.drop(columns=cols_to_drop)


def normalize_features(df: pd.DataFrame, require_all_columns: bool = True) -> pd.DataFrame:
    """
    Prepare raw input rows for the Scikit-learn preprocessing pipeline.

    - Removes identifier columns (RowNumber, CustomerId, Surname) and target (Exited)
    - Ensures canonical column ordering matching FEATURE_COLUMNS
    - Normalizes Geography/Gender labels (accepts case-insensitive strings or 0/1/2 codes)
    - Coerces numeric columns cleanly (turning invalid strings into NaN for imputation)
    """
    cleaned = drop_identifier_columns(df.copy())
    if TARGET_COLUMN in cleaned.columns:
        cleaned = cleaned.drop(columns=[TARGET_COLUMN])

    # Strip whitespace from column headers
    cleaned.columns = [str(c).strip() for c in cleaned.columns]

    missing_cols = [c for c in FEATURE_COLUMNS if c not in cleaned.columns]
    if missing_cols and require_all_columns:
        raise ValueError(f"Missing required feature columns: {', '.join(missing_cols)}")

    for col in missing_cols:
        cleaned[col] = np.nan

    cleaned = cleaned[FEATURE_COLUMNS].copy()
    cleaned["Geography"] = _normalize_category(cleaned["Geography"], _GEO_LOWER, _GEO_REVERSE)
    cleaned["Gender"] = _normalize_category(cleaned["Gender"], _GENDER_LOWER, _GENDER_REVERSE)

    for col in NUMERIC_FEATURES:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    return cleaned


def validate_single_customer_input(form_data: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """
    Validate and parse a single customer input dictionary (from HTML form or JSON API).

    Returns (parsed_customer_dict, list_of_error_messages).
    """
    errors: List[str] = []
    parsed: Dict[str, Any] = {}

    # Geography validation
    raw_geo = str(form_data.get("Geography", "")).strip()
    geo_norm = _GEO_LOWER.get(raw_geo.lower()) or _GEO_REVERSE.get(raw_geo)
    if geo_norm is None:
        errors.append("Geography must be one of: France, Germany, or Spain.")
    else:
        parsed["Geography"] = geo_norm

    # Gender validation
    raw_gender = str(form_data.get("Gender", "")).strip()
    gender_norm = _GENDER_LOWER.get(raw_gender.lower()) or _GENDER_REVERSE.get(raw_gender)
    if gender_norm is None:
        errors.append("Gender must be either Female or Male.")
    else:
        parsed["Gender"] = gender_norm

    # Numeric field validation
    integer_fields = {"CreditScore", "Age", "Tenure", "NumOfProducts", "HasCrCard", "IsActiveMember"}
    for col in NUMERIC_FEATURES:
        raw_val = form_data.get(col)
        if raw_val is None or str(raw_val).strip() == "":
            errors.append(f"{col} is required.")
            continue
        try:
            val = float(raw_val)
            if not np.isfinite(val):
                raise ValueError("Non-finite number")
        except (ValueError, TypeError):
            errors.append(f"{col} must be a valid number.")
            continue

        low, high = NUMERIC_BOUNDS[col]
        if val < low or val > high:
            errors.append(f"{col} must be between {low:g} and {high:g}.")
            continue

        if col in integer_fields:
            parsed[col] = int(round(val))
        else:
            parsed[col] = round(val, 2)

    return parsed, errors


def encode_dataframe_for_eda(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a clean copy of the dataset with identifier columns removed and
    Geography (France=0, Germany=1, Spain=2) and Gender (Female=0, Male=1) encoded
    as integers — convenient for correlation analysis and EDA.
    """
    cleaned = drop_identifier_columns(df.copy())
    cleaned["Geography_Code"] = cleaned["Geography"].map(GEOGRAPHY_MAP)
    cleaned["Gender_Code"] = cleaned["Gender"].map(GENDER_MAP)
    return cleaned


# ---------------------------------------------------------------------------
# Scikit-learn Preprocessing Pipeline
# ---------------------------------------------------------------------------

def build_preprocessor() -> ColumnTransformer:
    """
    Build an unfitted Scikit-learn ColumnTransformer preprocessing pipeline.

    - Numerical features: median imputation + StandardScaler
    - Geography: most-frequent imputation + OrdinalEncoder (France=0, Germany=1, Spain=2)
    - Gender:    most-frequent imputation + OrdinalEncoder (Female=0, Male=1)
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[GEOGRAPHY_CATEGORIES, GENDER_CATEGORIES],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    dtype=np.float64,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def get_transformed_feature_names() -> List[str]:
    """Return output feature names in the exact order produced by build_preprocessor()."""
    return NUMERIC_FEATURES + CATEGORICAL_FEATURES


def prepare_train_test_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Separate features and target (dropping identifier columns) and perform
    an 80:20 stratified train-test split.
    """
    X = normalize_features(df, require_all_columns=True)
    y = df[TARGET_COLUMN].astype(int).copy()

    # Drop any rows where the target itself is missing
    valid_mask = y.notna()
    X = X.loc[valid_mask].reset_index(drop=True)
    y = y.loc[valid_mask].reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return X_train, X_test, y_train, y_test


def save_preprocessor(preprocessor: ColumnTransformer, filepath: str = PREPROCESSOR_PATH) -> str:
    """Persist a fitted preprocessing pipeline with Joblib."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(preprocessor, filepath)
    return filepath


def load_preprocessor(filepath: str = PREPROCESSOR_PATH) -> ColumnTransformer:
    """Load a persisted preprocessing pipeline from disk."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Preprocessor artifact not found at '{filepath}'. Run train.py first."
        )
    return joblib.load(filepath)

