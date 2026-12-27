"""Re-export evaluation module under src/ package."""

from evaluation import (  # noqa: F401
    CHARTS_DIR,
    HIGH_RISK_THRESHOLD,
    MEDIUM_RISK_THRESHOLD,
    evaluate_classifier,
    generate_evaluation_charts,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_model_comparison,
    plot_roc_comparison,
    select_best_model,
)
from src.risk_engine import (  # noqa: F401
    DISCLAIMER,
    classify_risk,
    generate_retention_recommendations,
    get_risk_metadata,
    validate_thresholds,
)
