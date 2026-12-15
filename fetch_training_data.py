import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


# 1. Load database configuration
PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")

database_url = URL.create(
    drivername="postgresql+psycopg2",
    username=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST"),
    port=int(os.getenv("DB_PORT")),
    database=os.getenv("DB_NAME"),
)

engine = create_engine(database_url)


# 2. SQL query to retrieve customer data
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

INNER JOIN subscriptions AS s
    ON c.customer_id = s.customer_id

INNER JOIN service_details AS d
    ON c.customer_id = d.customer_id

ORDER BY c.customer_id;
"""


def main():

    # 3. Retrieve data directly from PostgreSQL
    with engine.connect() as connection:
        df = pd.read_sql_query(
            text(SQL_QUERY),
            connection
        )

    # 4. Validate retrieved data
    print("DATABASE DATA RETRIEVAL")
    print("-----------------------")

    print(f"Retrieved records: {len(df)}")
    print(f"Number of columns: {len(df.columns)}")

    if len(df) != 7043:
        raise ValueError(
            "Unexpected number of records retrieved."
        )

    if df["customer_id"].duplicated().any():
        raise ValueError("Duplicate customer records found.")

    if df.isnull().sum().sum() != 0:
        raise ValueError("Missing values found.")

    # 5. Display retrieved information
    print("\nFirst 5 customer records:")
    print(df.head())

    print("\nChurn distribution:")
    print(df["churn"].value_counts())

    print("\nDatabase retrieval completed successfully!")


if __name__ == "__main__":
    try:
        main()
    finally:
        engine.dispose()