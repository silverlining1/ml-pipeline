"""Tests for the data loading module."""

import os
import tempfile
import pandas as pd
import pytest
from src.ml_pipeline.data import load_dataset, split_data


@pytest.fixture
def sample_csv(tmp_path):
    csv = tmp_path / "sample.csv"
    csv.write_text("a,b,c,target\n1,2,cat1,100\n3,4,cat2,200\n5,6,cat1,300\n")
    return str(csv)


def test_load_dataset_success(sample_csv):
    X, y = load_dataset(sample_csv, "target")
    assert len(X) == 3
    assert "target" not in X.columns
    assert list(y) == [100, 200, 300]


def test_load_dataset_missing_target(sample_csv):
    with pytest.raises(ValueError, match="Target column"):
        load_dataset(sample_csv, "nonexistent")


def test_load_dataset_missing_file():
    with pytest.raises(FileNotFoundError):
        load_dataset("no_such_file.csv", "target")


def test_split_data(sample_csv):
    X, y = load_dataset(sample_csv, "target")
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.34, random_state=0)
    assert len(X_train) + len(X_test) == len(X)
    assert len(y_train) + len(y_test) == len(y)
