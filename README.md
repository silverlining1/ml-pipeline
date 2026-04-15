# ML Pipeline

> A reusable machine learning training framework built on **scikit-learn Pipelines**. Trains, evaluates, and exports regression models on tabular datasets — with full preprocessing, model comparison, and serialized output. Built by [Code Alchemist Labs](https://codealchemistlabs.com).

**Days 11–20 of the Code Alchemist Labs 30-Day Python Portfolio.**

---

## What It Does

1. **Loads** a CSV dataset and separates features from the target variable
2. **Splits** into reproducible train/test sets
3. **Preprocesses** numeric features (median impute → standard scale) and categorical features (constant impute → one-hot encode) via a `ColumnTransformer`
4. **Trains** three models: Ridge Regression, Random Forest, and Gradient Boosting — each wrapped in a full `sklearn.pipeline.Pipeline`
5. **Evaluates** each model: MAE, RMSE, R², MAPE
6. **Compares** and ranks models in a summary table
7. **Exports** the best model as a `.joblib` file for use by downstream services (e.g., `prediction-api`)

---

## Project Structure

```
ml-pipeline/
├── src/
│   └── ml_pipeline/
│       ├── __init__.py
│       ├── data.py           # Dataset loading and train/test split
│       ├── preprocessing.py  # ColumnTransformer builder
│       ├── models.py         # Pipeline definitions for each model
│       ├── evaluation.py     # Metrics computation and comparison table
│       └── export.py         # joblib save/load utilities
├── data/
│   └── housing.csv           # Sample Atlanta housing price dataset
├── models/                   # Saved model artifacts (git-ignored)
├── tests/
│   ├── test_data.py
│   ├── test_preprocessing.py
│   ├── test_evaluation.py
│   └── test_export.py
├── train.py                  # CLI entrypoint
├── config.py                 # Config via environment variables
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quickstart

```bash
git clone https://github.com/silverlining1/ml-pipeline.git
cd ml-pipeline
pip install -r requirements.txt

# Copy and configure (optional — defaults work out of the box)
cp .env.example .env

# Train all models and save the best
python train.py
```

**Expected output:**

```
=======================================================
  Model Comparison (sorted by R²)
=======================================================
                       mae        rmse      r2  mape_pct
name
gradient_boosting  18432.10   24891.55  0.9412      5.12
random_forest      21055.22   27302.14  0.9280      5.87
ridge              35210.88   44203.71  0.8401      9.23
=======================================================

✅ Best model: gradient_boosting — saved to models/best_gradient_boosting.joblib
```

---

## Using Your Own Dataset

Point the CLI at any regression CSV:

```bash
python train.py --data data/your_data.csv --target your_target_column
```

Or via `.env`:

```env
DATA_FILE=data/your_data.csv
TARGET_COLUMN=your_target_column
```

---

## Running Tests

```bash
pytest tests/ -v
pytest tests/ --cov=src/ml_pipeline --cov-report=term-missing
```

---

## Configuration

```env
DATA_FILE=data/housing.csv
TARGET_COLUMN=price
TEST_SIZE=0.2
RANDOM_SEED=42
MODEL_DIR=models
LOG_LEVEL=INFO
```

---

## Tech Stack

- **scikit-learn** — pipelines, preprocessing, models, evaluation
- **pandas / numpy** — data handling
- **joblib** — model serialization
- **python-dotenv** — config management
- **pytest** — unit tests
- **logging** — structured runtime logs

---

## Part of the Code Alchemist Labs Python Portfolio

| # | Project | Focus |
|---|---|---|
| 1 | [EDA Toolkit](https://github.com/silverlining1/EDAexample) | Data cleaning + analysis |
| 2 | **ML Pipeline** (this) | scikit-learn model training + evaluation |
| 3 | [Automated Data Pipeline](https://github.com/silverlining1/automated-data-pipeline) | API ingestion + reporting |
| 4 | [Prediction API](https://github.com/silverlining1/prediction-api) | FastAPI ML serving |

---

*Built by Earnest M. Walker · [Code Alchemist Labs](https://codealchemistlabs.com)*
