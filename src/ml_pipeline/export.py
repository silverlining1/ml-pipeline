"""Model serialization: save and load fitted sklearn pipelines."""

import logging
import os
import joblib
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


def save_model(pipeline: Pipeline, model_dir: str, name: str) -> str:
    """Serialize a fitted pipeline to disk using joblib.

    Args:
        pipeline: Fitted sklearn Pipeline.
        model_dir: Directory to save the model file.
        name: Model name (used as filename stem).

    Returns:
        Full path to the saved model file.
    """
    os.makedirs(model_dir, exist_ok=True)
    path = os.path.join(model_dir, f"{name}.joblib")
    joblib.dump(pipeline, path)
    logger.info(f"Model saved: {path}")
    return path


def load_model(path: str) -> Pipeline:
    """Load a serialized pipeline from disk.

    Args:
        path: Path to the .joblib model file.

    Returns:
        Loaded sklearn Pipeline.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: '{path}'")
    pipeline = joblib.load(path)
    logger.info(f"Model loaded: {path}")
    return pipeline
