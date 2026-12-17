from pathlib import Path

import pandas as pd
from sqlalchemy import text

from db_config import get_engine


# 1. Database connection (settings are read from .env in db_config.py)
PROJECT_DIR = Path(__file__).resolve().parent
engine = get_engine()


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