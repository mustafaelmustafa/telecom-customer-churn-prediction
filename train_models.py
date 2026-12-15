import os
import json
from pathlib import Path

import joblib
import pandas as pd

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# 1. Project configuration
PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

MODELS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

load_dotenv(PROJECT_DIR / ".env")


# 2. Database connection
database_url = URL.create(
    drivername="postgresql+psycopg2",
    username=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST"),
    port=int(os.getenv("DB_PORT")),
    database=os.getenv("DB_NAME"),
)

engine = create_engine(database_url)


# 3. Retrieve training data directly from PostgreSQL
SQL_QUERY = """
SELECT
    c.customer_id,
    c.gender,
    c.senior_citizen,
    c.partner,
    c.dependents,
    s.tenure_months,
    s.contract_type,
    s.paperless_billing,
    s.payment_method,
    s.monthly_charges,
    s.total_charges,
    s.churn,
    d.phone_service,
    d.multiple_lines,
    d.internet_service,
    d.online_security,
    d.online_backup,
    d.device_protection,
    d.tech_support,
    d.streaming_tv,
    d.streaming_movies
FROM customers AS c
JOIN subscriptions AS s
    ON c.customer_id = s.customer_id
JOIN service_details AS d
    ON c.customer_id = d.customer_id
ORDER BY c.customer_id;
"""


# 4. Define numerical features
NUMERIC_FEATURES = [
    "senior_citizen",
    "tenure_months",
    "monthly_charges",
    "total_charges",
]


def build_preprocessor(scale_numeric=True):
    """Prepare numerical and categorical features."""

    numeric_transformer = (
        StandardScaler() if scale_numeric else "passthrough"
    )

    categorical_features = None

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


# 5. Train and evaluate the models
def main():

    with engine.connect() as connection:
        df = pd.read_sql_query(
            text(SQL_QUERY),
            connection
        )

    print("Data retrieved from PostgreSQL:", len(df))

    # Validate retrieved data
    if df.empty:
        raise ValueError("No data retrieved from database.")

    if df["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer IDs found.")

    if df.isnull().sum().sum() != 0:
        raise ValueError("Missing values found.")

    # Separate features, target, and customer IDs
    customer_ids = df["customer_id"]
    y = df["churn"]
    X = df.drop(columns=["customer_id", "churn"])

    if set(y.unique()) != {"Yes", "No"}:
        raise ValueError("Unexpected target values found.")

    global CATEGORICAL_FEATURES
    CATEGORICAL_FEATURES = [
        column
        for column in X.columns
        if column not in NUMERIC_FEATURES
    ]

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test, ids_train, ids_test = (
        train_test_split(
            X,
            y,
            customer_ids,
            test_size=0.20,
            random_state=42,
            stratify=y,
        )
    )

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    # Define machine learning models
    models = {
        "Logistic Regression": Pipeline([
            (
                "preprocessor",
                build_preprocessor(scale_numeric=True),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]),

        "Random Forest": Pipeline([
            (
                "preprocessor",
                build_preprocessor(scale_numeric=False),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]),
    }

    metrics_results = []
    prediction_results = []

    # Train and evaluate each model
    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        classes = list(model.classes_)
        yes_index = classes.index("Yes")

        probabilities = model.predict_proba(X_test)[:, yes_index]

        # Calculate evaluation metrics
        metrics = {
            "model_name": model_name,
            "training_rows": len(X_train),
            "testing_rows": len(X_test),
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test,
                predictions,
                pos_label="Yes",
                zero_division=0,
            ),
            "recall": recall_score(
                y_test,
                predictions,
                pos_label="Yes",
                zero_division=0,
            ),
            "f1_score": f1_score(
                y_test,
                predictions,
                pos_label="Yes",
                zero_division=0,
            ),
        }

        metrics_results.append(metrics)

        # Display evaluation results
        print("\nEvaluation results:")
        for metric, value in metrics.items():
            print(f"{metric}: {value}")

        print("\nConfusion Matrix:")
        print(
            confusion_matrix(
                y_test,
                predictions,
                labels=["No", "Yes"],
            )
        )

        # Save trained model
        model_file = (
            model_name.lower().replace(" ", "_") + ".joblib"
        )

        joblib.dump(model, MODELS_DIR / model_file)

        # Prepare predictions for database storage
        model_predictions = pd.DataFrame({
            "customer_id": ids_test.to_numpy(),
            "model_name": model_name,
            "predicted_churn": predictions,
            "churn_probability": probabilities,
            "actual_churn": y_test.to_numpy(),
        })

        prediction_results.append(model_predictions)

    # Save evaluation results
    with open(
        RESULTS_DIR / "model_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics_results, file, indent=4)

    # Save predictions for later insertion into PostgreSQL
    all_predictions = pd.concat(
        prediction_results,
        ignore_index=True,
    )

    all_predictions.to_csv(
        RESULTS_DIR / "test_predictions.csv",
        index=False,
    )

    print("\nMODEL COMPARISON COMPLETED!")
    print("Model files saved in:", MODELS_DIR)
    print("Evaluation results saved in:", RESULTS_DIR)


if __name__ == "__main__":
    try:
        main()
    finally:
        engine.dispose()
