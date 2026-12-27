"""Re-export training pipeline entry point under src/ package."""

from train import (  # noqa: F401
    BEST_MODEL_PATH,
    COMPARISON_CSV_PATH,
    METRICS_PATH,
    RISK_PREDICTIONS_PATH,
    build_models,
    extract_feature_importances,
    main,
)
