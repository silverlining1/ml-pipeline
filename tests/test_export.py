"""Tests for the model export module."""

import os
import pytest
from unittest.mock import MagicMock
from src.ml_pipeline.export import save_model, load_model


def test_save_and_load_model(tmp_path):
    """save_model and load_model are inverse operations."""
    import sklearn.pipeline
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    pipeline = Pipeline([("model", Ridge())])
    pipeline.fit([[1], [2], [3]], [1, 2, 3])

    path = save_model(pipeline, str(tmp_path), "test_ridge")
    assert os.path.exists(path)

    loaded = load_model(path)
    assert loaded.predict([[2]])[0] == pytest.approx(pipeline.predict([[2]])[0], rel=1e-5)


def test_load_missing_model():
    with pytest.raises(FileNotFoundError):
        load_model("nonexistent_model.joblib")
