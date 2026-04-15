"""Data loading and train/test splitting for the ML pipeline."""

import logging
import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def load_dataset(file_path: str, target_column: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load a CSV dataset and separate features from the target.

    Args:
        file_path: Path to the CSV file.
        target_column: Name of the target column.

    Returns:
        Tuple of (X, y) — features DataFrame and target Series.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the target column is not in the dataset.
    """
    logger.info(f"Loading dataset from '{file_path}'")
    df = pd.read_csv(file_path)
    logger.info(f"Loaded {len(df):,} rows × {len(df.columns)} columns")

    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found. Available: {df.columns.tolist()}")

    X = df.drop(columns=[target_column])
    y = df[target_column]
    logger.info(f"Features: {X.columns.tolist()}")
    logger.info(f"Target: '{target_column}' — range [{y.min():,.0f}, {y.max():,.0f}]")
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target into train and test sets.

    Args:
        X: Feature DataFrame.
        y: Target Series.
        test_size: Proportion for the test set.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    logger.info(f"Split: {len(X_train)} train / {len(X_test)} test (test_size={test_size})")
    return X_train, X_test, y_train, y_test
