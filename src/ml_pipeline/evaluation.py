"""Model evaluation: metrics computation and comparison."""

import logging
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    name: str = "model",
) -> dict:
    """Evaluate a fitted pipeline and return regression metrics.

    Args:
        pipeline: Fitted sklearn Pipeline.
        X_test: Test feature DataFrame.
        y_test: True target values.
        name: Human-readable model name for logging.

    Returns:
        Dict with mae, rmse, r2, and mape.
    """
    y_pred = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mape = float(np.mean(np.abs((y_test - y_pred) / np.where(y_test == 0, 1, y_test))) * 100)

    metrics = {
        "name": name,
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "mape_pct": round(mape, 2),
    }

    logger.info(
        f"{name}: MAE=${mae:,.0f}  RMSE=${rmse:,.0f}  R²={r2:.4f}  MAPE={mape:.1f}%"
    )
    return metrics


def compare_models(results: list[dict]) -> pd.DataFrame:
    """Build a sorted comparison table from a list of evaluation result dicts.

    Args:
        results: List of dicts from evaluate_model.

    Returns:
        DataFrame sorted by R² descending.
    """
    df = pd.DataFrame(results).set_index("name")
    df = df.sort_values("r2", ascending=False)
    return df
