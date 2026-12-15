import json
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# 1. Project paths
PROJECT_DIR = Path(__file__).resolve().parent

METRICS_PATH = PROJECT_DIR / "results" / "model_metrics.json"
PREDICTIONS_PATH = PROJECT_DIR / "results" / "test_predictions.csv"


# 2. Load database configuration
load_dotenv(PROJECT_DIR / ".env")

required_settings = [
    "DB_HOST",
    "DB_PORT",
    "DB_NAME",
    "DB_USER",
    "DB_PASSWORD",
]

missing_settings = [
    key for key in required_settings
    if not os.getenv(key)
]

if missing_settings:
    raise ValueError(
        f"Missing settings: {', '.join(missing_settings)}"
    )


# 3. Create database connection
database_url = URL.create(
    drivername="postgresql+psycopg2",
    username=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST"),
    port=int(os.getenv("DB_PORT")),
    database=os.getenv("DB_NAME"),
)

engine = create_engine(database_url)


def main():

    # 4. Check result files
    if not METRICS_PATH.exists():
        raise FileNotFoundError("Model metrics file not found.")

    if not PREDICTIONS_PATH.exists():
        raise FileNotFoundError("Predictions file not found.")

    # 5. Load training results
    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        metrics = json.load(file)

    predictions = pd.read_csv(
        PREDICTIONS_PATH,
        dtype={"customer_id": "string"}
    )

    print("Model results loaded successfully.")

    # 6. Validate model results
    if len(metrics) != 2:
        raise ValueError("Expected exactly two trained models.")

    required_prediction_columns = {
        "customer_id",
        "model_name",
        "predicted_churn",
        "churn_probability",
        "actual_churn",
    }

    if not required_prediction_columns.issubset(predictions.columns):
        raise ValueError("Prediction file has missing columns.")

    # 7. SQL statements
    insert_model = text("""
        INSERT INTO model_runs (
            algorithm_name,
            dataset_name,
            training_rows,
            testing_rows,
            accuracy,
            precision_score,
            recall_score,
            f1_score
        )
        VALUES (
            :algorithm_name,
            :dataset_name,
            :training_rows,
            :testing_rows,
            :accuracy,
            :precision_score,
            :recall_score,
            :f1_score
        )
        RETURNING model_run_id;
    """)

    insert_prediction = text("""
        INSERT INTO churn_predictions (
            customer_id,
            model_run_id,
            predicted_churn,
            churn_probability,
            actual_churn
        )
        VALUES (
            :customer_id,
            :model_run_id,
            :predicted_churn,
            :churn_probability,
            :actual_churn
        );
    """)

    # 8. Insert everything in one transaction
    with engine.begin() as connection:

        # Prevent accidental duplicate insertion
        model_count = connection.execute(
            text("SELECT COUNT(*) FROM model_runs")
        ).scalar_one()

        prediction_count = connection.execute(
            text("SELECT COUNT(*) FROM churn_predictions")
        ).scalar_one()

        if model_count != 0 or prediction_count != 0:
            raise RuntimeError(
                "Results already exist. Insertion cancelled."
            )

        expected_models = {
            item["model_name"] for item in metrics
        }

        available_models = set(
            predictions["model_name"].unique()
        )

        if expected_models != available_models:
            raise ValueError("Model names do not match.")

        # 9. Save each model and its predictions
        for metric in metrics:

            model_name = metric["model_name"]

            model_run_id = connection.execute(
                insert_model,
                {
                    "algorithm_name": model_name,
                    "dataset_name": "IBM Telco Customer Churn",
                    "training_rows": metric["training_rows"],
                    "testing_rows": metric["testing_rows"],
                    "accuracy": metric["accuracy"],
                    "precision_score": metric["precision"],
                    "recall_score": metric["recall"],
                    "f1_score": metric["f1_score"],
                }
            ).scalar_one()

            model_predictions = predictions[
                predictions["model_name"] == model_name
            ]

            if len(model_predictions) != metric["testing_rows"]:
                raise ValueError(
                    f"Unexpected prediction count for {model_name}."
                )

            if model_predictions["customer_id"].duplicated().any():
                raise ValueError(
                    f"Duplicate customer predictions for {model_name}."
                )

            records = []

            for _, row in model_predictions.iterrows():
                records.append({
                    "customer_id": str(row["customer_id"]),
                    "model_run_id": model_run_id,
                    "predicted_churn": row["predicted_churn"],
                    "churn_probability": float(
                        row["churn_probability"]
                    ),
                    "actual_churn": row["actual_churn"],
                })

            connection.execute(insert_prediction, records)

            print(
                f"{model_name}: {len(records)} predictions saved."
            )

    print("\nDatabase results saved successfully!")


if __name__ == "__main__":
    try:
        main()
    finally:
        engine.dispose()