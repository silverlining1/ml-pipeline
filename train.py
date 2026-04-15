"""Training CLI for the ML Pipeline.

Loads data, builds preprocessing + model pipelines, trains all models,
evaluates them, prints a comparison table, and saves the best model.

Usage:
    python train.py
    python train.py --data data/housing.csv --target price
    python train.py --data data/housing.csv --target price --model-dir models/
"""

import argparse
import logging
import sys

import config
from src.ml_pipeline.data import load_dataset, split_data
from src.ml_pipeline.preprocessing import build_preprocessor
from src.ml_pipeline.models import build_models
from src.ml_pipeline.evaluation import evaluate_model, compare_models
from src.ml_pipeline.export import save_model

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ml_pipeline.train")


def parse_args():
    parser = argparse.ArgumentParser(
        description="ML Pipeline Training — Code Alchemist Labs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", default=config.DATA_FILE, help="Path to CSV dataset")
    parser.add_argument("--target", default=config.TARGET_COLUMN, help="Target column name")
    parser.add_argument("--test-size", type=float, default=config.TEST_SIZE, help="Test split ratio")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED, help="Random seed")
    parser.add_argument("--model-dir", default=config.MODEL_DIR, help="Directory to save models")
    return parser.parse_args()


def main():
    args = parse_args()

    logger.info("=" * 55)
    logger.info(f"Dataset: {args.data}  |  Target: {args.target}")

    # 1. Load and split
    try:
        X, y = load_dataset(args.data, args.target)
    except (FileNotFoundError, ValueError) as e:
        logger.error(f"Data loading failed: {e}")
        sys.exit(1)

    X_train, X_test, y_train, y_test = split_data(X, y, args.test_size, args.seed)

    # 2. Build preprocessor
    preprocessor = build_preprocessor(X_train)

    # 3. Build all model pipelines
    model_pipelines = build_models(preprocessor, random_state=args.seed)

    # 4. Train and evaluate all models
    results = []
    fitted_pipelines = {}

    for name, pipeline in model_pipelines.items():
        logger.info(f"Training: {name}")
        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(pipeline, X_test, y_test, name=name)
        results.append(metrics)
        fitted_pipelines[name] = pipeline

    # 5. Compare and display results
    comparison = compare_models(results)
    print("\n" + "=" * 55)
    print("  Model Comparison (sorted by R²)")
    print("=" * 55)
    print(comparison.to_string())
    print("=" * 55 + "\n")

    # 6. Save best model (highest R²)
    best_name = comparison.index[0]
    best_pipeline = fitted_pipelines[best_name]
    path = save_model(best_pipeline, args.model_dir, f"best_{best_name}")
    print(f"✅ Best model: {best_name} — saved to {path}")


if __name__ == "__main__":
    main()
