"""Model definitions: build full sklearn pipelines (preprocessor + estimator)."""

import logging
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

logger = logging.getLogger(__name__)


def build_models(preprocessor: ColumnTransformer, random_state: int = 42) -> dict[str, Pipeline]:
    """Build a dict of named sklearn Pipelines (preprocessor + estimator).

    Args:
        preprocessor: Fitted or unfitted ColumnTransformer.
        random_state: Random seed for reproducible model initialization.

    Returns:
        Dict mapping model name → sklearn Pipeline.
    """
    models = {
        "ridge": Pipeline([
            ("preprocessor", preprocessor),
            ("model", Ridge(alpha=1.0)),
        ]),
        "random_forest": Pipeline([
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=random_state,
                n_jobs=-1,
            )),
        ]),
        "gradient_boosting": Pipeline([
            ("preprocessor", preprocessor),
            ("model", GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=random_state,
            )),
        ]),
    }
    logger.info(f"Built {len(models)} model(s): {list(models.keys())}")
    return models
