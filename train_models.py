"""Train, evaluate and store the churn prediction models.

Data flow (two-way between PostgreSQL and the model):
    1. Training data is read from PostgreSQL with a SQL JOIN query
       (no CSV file is used here).
    2. The data is preprocessed (scaling + one-hot encoding).
    3. Logistic Regression and Random Forest are trained and tested.
    4. Metrics go into `model_runs` and every test-set prediction goes into
       `churn_predictions`, directly from this script.

Run:
    python train_models.py
Each run adds a new model run; the API always uses the latest run.
"""

import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import text

from db_config import get_engine


# 1. Project configuration
PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

DATASET_NAME = "IBM Telco Customer Churn"
RANDOM_STATE = 42


# 2. SQL query: join the three normalized tables into one training table.
#    The query text lives in sql/training_query.sql (also shown in the UI).
TRAINING_QUERY = text((PROJECT_DIR / "sql" / "training_query.sql").read_text(encoding="utf-8"))


# 3. Feature groups
NUMERIC_FEATURES = [
    "senior_citizen",
    "tenure_months",
    "monthly_charges",
    "total_charges",
]
CATEGORICAL_FEATURES = [
    "gender",
    "partner",
    "dependents",
    "contract_type",
    "paperless_billing",
    "payment_method",
    "phone_service",
    "multiple_lines",
    "internet_service",
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Scale numeric columns (optional) and one-hot encode text columns."""
    numeric_step = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_step, NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_models() -> dict[str, Pipeline]:
    """Logistic Regression needs scaled numbers; trees do not."""
    return {
        "Logistic Regression": Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("classifier", LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE,
            )),
        ]),
        "Random Forest": Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("classifier", RandomForestClassifier(
                n_estimators=300, class_weight="balanced",
                random_state=RANDOM_STATE, n_jobs=-1,
            )),
        ]),
    }


def fetch_training_data(engine) -> tuple[pd.DataFrame, float]:
    """Read the joined training table straight from PostgreSQL."""
    start = time.perf_counter()
    with engine.connect() as connection:
        df = pd.read_sql_query(TRAINING_QUERY, connection)
    elapsed = time.perf_counter() - start

    if df.empty:
        raise ValueError("No data retrieved from the database.")
    if df["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer IDs found.")
    if df.isnull().sum().sum() != 0:
        raise ValueError("Missing values found.")
    if set(df["churn"].unique()) != {"Yes", "No"}:
        raise ValueError("Unexpected target values found.")

    # PostgreSQL NUMERIC columns arrive as Decimal objects; convert to float.
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].astype(float)
    return df, elapsed


def save_run_to_database(connection, metrics: dict, predictions: pd.DataFrame) -> int:
    """Insert one model run and all of its test-set predictions."""
    model_run_id = connection.execute(
        text("""
            INSERT INTO model_runs (
                algorithm_name, dataset_name, training_rows, testing_rows,
                accuracy, precision_score, recall_score, f1_score,
                data_fetch_seconds, training_seconds
            ) VALUES (
                :algorithm_name, :dataset_name, :training_rows, :testing_rows,
                :accuracy, :precision_score, :recall_score, :f1_score,
                :data_fetch_seconds, :training_seconds
            )
            RETURNING model_run_id;
        """),
        {
            "algorithm_name": metrics["model_name"],
            "dataset_name": DATASET_NAME,
            "training_rows": metrics["training_rows"],
            "testing_rows": metrics["testing_rows"],
            "accuracy": metrics["accuracy"],
            "precision_score": metrics["precision"],
            "recall_score": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "data_fetch_seconds": metrics["data_fetch_seconds"],
            "training_seconds": metrics["training_seconds"],
        },
    ).scalar_one()

    records = [
        {
            "customer_id": str(row.customer_id),
            "model_run_id": model_run_id,
            "predicted_churn": row.predicted_churn,
            "churn_probability": float(row.churn_probability),
            "actual_churn": row.actual_churn,
        }
        for row in predictions.itertuples(index=False)
    ]
    connection.execute(
        text("""
            INSERT INTO churn_predictions (
                customer_id, model_run_id, predicted_churn,
                churn_probability, actual_churn
            ) VALUES (
                :customer_id, :model_run_id, :predicted_churn,
                :churn_probability, :actual_churn
            );
        """),
        records,
    )
    return model_run_id


def main() -> None:
    engine = get_engine()
    try:
        df, fetch_seconds = fetch_training_data(engine)
        print(f"Data retrieved from PostgreSQL: {len(df)} rows in {fetch_seconds:.3f} s")

        X = df[FEATURE_COLUMNS]
        y = df["churn"]
        customer_ids = df["customer_id"]

        # Stratified split keeps the same churn ratio in train and test sets.
        X_train, X_test, y_train, y_test, _, ids_test = train_test_split(
            X, y, customer_ids,
            test_size=0.20, random_state=RANDOM_STATE, stratify=y,
        )
        print(f"Training records: {len(X_train)} | Testing records: {len(X_test)}")

        all_metrics = []
        all_predictions = []

        # One transaction: either every result is saved or none is.
        with engine.begin() as connection:
            for model_name, model in build_models().items():
                print(f"\nTraining {model_name}...")
                start = time.perf_counter()
                model.fit(X_train, y_train)
                training_seconds = time.perf_counter() - start

                predicted = model.predict(X_test)
                yes_index = list(model.classes_).index("Yes")
                probabilities = model.predict_proba(X_test)[:, yes_index]
                tn, fp, fn, tp = confusion_matrix(
                    y_test, predicted, labels=["No", "Yes"]
                ).ravel()

                metrics = {
                    "model_name": model_name,
                    "training_rows": len(X_train),
                    "testing_rows": len(X_test),
                    "accuracy": accuracy_score(y_test, predicted),
                    "precision": precision_score(y_test, predicted, pos_label="Yes", zero_division=0),
                    "recall": recall_score(y_test, predicted, pos_label="Yes", zero_division=0),
                    "f1_score": f1_score(y_test, predicted, pos_label="Yes", zero_division=0),
                    "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
                    "data_fetch_seconds": round(fetch_seconds, 4),
                    "training_seconds": round(training_seconds, 4),
                }

                predictions = pd.DataFrame({
                    "customer_id": ids_test.to_numpy(),
                    "model_name": model_name,
                    "predicted_churn": predicted,
                    "churn_probability": probabilities,
                    "actual_churn": y_test.to_numpy(),
                })

                model_run_id = save_run_to_database(connection, metrics, predictions)
                metrics["model_run_id"] = int(model_run_id)

                joblib.dump(model, MODELS_DIR / (model_name.lower().replace(" ", "_") + ".joblib"))

                print(
                    f"  accuracy={metrics['accuracy']:.4f} precision={metrics['precision']:.4f} "
                    f"recall={metrics['recall']:.4f} f1={metrics['f1_score']:.4f} "
                    f"train_time={training_seconds:.2f}s"
                )
                print(f"  Confusion matrix [TN FP / FN TP]: {tn} {fp} / {fn} {tp}")
                print(f"  Saved to PostgreSQL as model_run_id={model_run_id} "
                      f"with {len(predictions)} predictions.")

                all_metrics.append(metrics)
                all_predictions.append(predictions)

        # Copies for the report (the database is the main store).
        with open(RESULTS_DIR / "model_metrics.json", "w", encoding="utf-8") as file:
            json.dump(all_metrics, file, indent=4)
        pd.concat(all_predictions, ignore_index=True).to_csv(
            RESULTS_DIR / "test_predictions.csv", index=False
        )

        print("\nTraining finished. Results saved to PostgreSQL and results/.")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
