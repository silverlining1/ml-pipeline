"""Preprocessing pipeline builder for numeric and categorical features."""

import logging
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Build a ColumnTransformer that handles numeric and categorical features.

    Numeric pipeline:
        - Impute missing values with median
        - Standard scale

    Categorical pipeline:
        - Impute missing values with 'missing' constant
        - One-hot encode (drop first to avoid multicollinearity)

    Args:
        X: Feature DataFrame used to detect column types.

    Returns:
        Configured ColumnTransformer (unfitted).
    """
    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "str"]).columns.tolist()

    logger.info(f"Numeric features ({len(numeric_cols)}): {numeric_cols}")
    logger.info(f"Categorical features ({len(categorical_cols)}): {categorical_cols}")

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])

    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_pipeline, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocessor
