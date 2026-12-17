from pathlib import Path

import pandas as pd
from sqlalchemy import text

from db_config import get_engine


# 1. Database connection (settings are read from .env in db_config.py)
PROJECT_DIR = Path(__file__).resolve().parent
engine = get_engine()


# 2. Load the cleaned dataset
DATA_PATH = (
    PROJECT_DIR / "data" / "Telco-Customer-Churn-cleaned.csv"
)


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(
        DATA_PATH,
        dtype={"customerID": "string"}
    )

    print(f"Loaded {len(df)} customer records.")

    # 3. Check dataset integrity
    if df["customerID"].duplicated().any():
        raise ValueError("Duplicate customer IDs found.")

    if df.isnull().sum().sum() != 0:
        raise ValueError("Missing values found in the dataset.")

    # 4. Prepare customer records
    customers = df[
        [
            "customerID",
            "gender",
            "SeniorCitizen",
            "Partner",
            "Dependents",
        ]
    ].rename(columns={
        "customerID": "customer_id",
        "SeniorCitizen": "senior_citizen",
        "Partner": "partner",
        "Dependents": "dependents",
    })

    # 5. Prepare subscription records
    subscriptions = df[
        [
            "customerID",
            "tenure",
            "Contract",
            "PaperlessBilling",
            "PaymentMethod",
            "MonthlyCharges",
            "TotalCharges",
            "Churn",
        ]
    ].rename(columns={
        "customerID": "customer_id",
        "tenure": "tenure_months",
        "Contract": "contract_type",
        "PaperlessBilling": "paperless_billing",
        "PaymentMethod": "payment_method",
        "MonthlyCharges": "monthly_charges",
        "TotalCharges": "total_charges",
        "Churn": "churn",
    })

    # 6. Prepare service records
    service_details = df[
        [
            "customerID",
            "PhoneService",
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
        ]
    ].rename(columns={
        "customerID": "customer_id",
        "PhoneService": "phone_service",
        "MultipleLines": "multiple_lines",
        "InternetService": "internet_service",
        "OnlineSecurity": "online_security",
        "OnlineBackup": "online_backup",
        "DeviceProtection": "device_protection",
        "TechSupport": "tech_support",
        "StreamingTV": "streaming_tv",
        "StreamingMovies": "streaming_movies",
    })

    # 7. Insert records into PostgreSQL
    with engine.begin() as connection:

        target_tables = [
            "customers",
            "subscriptions",
            "service_details",
        ]

        for table in target_tables:
            count = connection.execute(
                text(f"SELECT COUNT(*) FROM {table}")
            ).scalar_one()

            if count != 0:
                raise RuntimeError(
                    f"Table {table} is not empty. "
                    "Insertion cancelled to prevent duplicates."
                )

        customers.to_sql(
            "customers",
            con=connection,
            if_exists="append",
            index=False,
        )

        subscriptions.to_sql(
            "subscriptions",
            con=connection,
            if_exists="append",
            index=False,
        )

        service_details.to_sql(
            "service_details",
            con=connection,
            if_exists="append",
            index=False,
        )

        # 8. Verify inserted records
        print("\nDatabase insertion results:")

        for table in target_tables:
            count = connection.execute(
                text(f"SELECT COUNT(*) FROM {table}")
            ).scalar_one()

            print(f"{table}: {count} records")

    print("\nData loaded successfully!")


if __name__ == "__main__":
    try:
        main()
    finally:
        engine.dispose()