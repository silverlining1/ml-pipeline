"""Tests for the evaluation module."""

import pandas as pd
import numpy as np
import pytest
from unittest.mock import MagicMock
from src.ml_pipeline.evaluation import evaluate_model, compare_models


def make_mock_pipeline(predictions):
    pipeline = MagicMock()
    pipeline.predict.return_value = np.array(predictions)
    return pipeline


def test_evaluate_model_returns_dict():
    pipeline = make_mock_pipeline([100, 200, 300])
    X_test = pd.DataFrame({"a": [1, 2, 3]})
    y_test = pd.Series([110, 195, 305])
    result = evaluate_model(pipeline, X_test, y_test, name="test_model")
    assert isinstance(result, dict)
    assert "mae" in result
    assert "rmse" in result
    assert "r2" in result
    assert result["name"] == "test_model"


def test_compare_models_sorted_by_r2():
    results = [
        {"name": "model_a", "mae": 10, "rmse": 15, "r2": 0.85, "mape_pct": 5.0},
        {"name": "model_b", "mae": 8, "rmse": 12, "r2": 0.92, "mape_pct": 4.0},
        {"name": "model_c", "mae": 12, "rmse": 18, "r2": 0.78, "mape_pct": 7.0},
    ]
    df = compare_models(results)
    assert df.index[0] == "model_b"
    assert df.index[-1] == "model_c"
