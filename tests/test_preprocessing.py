"""Tests for the preprocessing module."""

import pandas as pd
import numpy as np
import pytest
from src.ml_pipeline.preprocessing import build_preprocessor


@pytest.fixture
def sample_X():
    return pd.DataFrame({
        "sqft": [1000, 1500, None, 2000],
        "bedrooms": [2, 3, 4, 5],
        "neighborhood": ["Midtown", "Buckhead", None, "Decatur"],
    })


def test_build_preprocessor_returns_column_transformer(sample_X):
    from sklearn.compose import ColumnTransformer
    pre = build_preprocessor(sample_X)
    assert isinstance(pre, ColumnTransformer)


def test_preprocessor_handles_nulls(sample_X):
    pre = build_preprocessor(sample_X)
    X_complete = pd.DataFrame({
        "sqft": [1000, 1500, 1750, 2000],
        "bedrooms": [2, 3, 4, 5],
        "neighborhood": ["Midtown", "Buckhead", "Midtown", "Decatur"],
    })
    pre.fit(X_complete)
    result = pre.transform(sample_X)
    assert result.shape[0] == 4
    assert not any(np.isnan(result.flatten()))


def test_preprocessor_scales_numerics(sample_X):
    pre = build_preprocessor(sample_X)
    X_clean = sample_X.fillna({"sqft": 1500, "neighborhood": "Midtown"})
    pre.fit(X_clean)
    result = pre.transform(X_clean)
    # After StandardScaler, numeric columns should have near-zero mean
    assert abs(result[:, 0].mean()) < 1.0
