"""Measure how the table structure affects data retrieval time.

The project report must discuss how the data structure (relational tables)
affects model performance or processing time. This script compares three
ways of giving the same 7,043 rows to the model:

    A. Normalized:   JOIN of customers + subscriptions + service_details
    B. Denormalized: one flat table with all 21 columns (no JOIN)
    C. Materialized view of the JOIN (pre-computed, refreshed on demand)

It also checks that model accuracy is identical for A and B, because the
model sees the same values either way.

Run:
    python benchmark_data_structure.py
Results are printed and stored in results/benchmark.json.
"""

import json
import statistics
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sqlalchemy import text

from db_config import get_engine
from train_models import FEATURE_COLUMNS, NUMERIC_FEATURES, build_models

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)
REPEATS = 20

JOIN_SELECT = """
SELECT c.customer_id, c.gender, c.senior_citizen, c.partner, c.dependents,
       s.tenure_months, s.contract_type, s.paperless_billing, s.payment_method,
       s.monthly_charges, s.total_charges, s.churn,
       d.phone_service, d.multiple_lines, d.internet_service, d.online_security,
       d.online_backup, d.device_protection, d.tech_support,
       d.streaming_tv, d.streaming_movies
FROM customers c
JOIN subscriptions s ON c.customer_id = s.customer_id
JOIN service_details d ON c.customer_id = d.customer_id
"""

QUERIES = {
    "A. Normalized (3-table JOIN)": JOIN_SELECT + " ORDER BY c.customer_id",
    "B. Denormalized flat table": "SELECT * FROM bench_customers_flat ORDER BY customer_id",
    "C. Materialized view": "SELECT * FROM bench_customers_mv ORDER BY customer_id",
}


def prepare_objects(connection) -> None:
    """Create temporary benchmark objects next to the real tables."""
    connection.execute(text("DROP TABLE IF EXISTS bench_customers_flat"))
    connection.execute(text(f"CREATE TABLE bench_customers_flat AS {JOIN_SELECT}"))
    connection.execute(text("ALTER TABLE bench_customers_flat ADD PRIMARY KEY (customer_id)"))
    connection.execute(text("DROP MATERIALIZED VIEW IF EXISTS bench_customers_mv"))
    connection.execute(text(f"CREATE MATERIALIZED VIEW bench_customers_mv AS {JOIN_SELECT}"))
    connection.execute(text("ANALYZE"))


def drop_objects(connection) -> None:
    connection.execute(text("DROP TABLE IF EXISTS bench_customers_flat"))
    connection.execute(text("DROP MATERIALIZED VIEW IF EXISTS bench_customers_mv"))


def time_query(engine, sql: str) -> dict:
    """Run a query several times; report median client time and DB time."""
    client_times = []
    with engine.connect() as connection:
        pd.read_sql_query(text(sql), connection)  # warm-up (cache)
        for _ in range(REPEATS):
            start = time.perf_counter()
            pd.read_sql_query(text(sql), connection)
            client_times.append((time.perf_counter() - start) * 1000)
        plan = connection.execute(
            text(f"EXPLAIN (ANALYZE, FORMAT JSON) {sql}")
        ).scalar_one()
    root = plan[0]
    return {
        "median_fetch_ms": round(statistics.median(client_times), 2),
        "min_fetch_ms": round(min(client_times), 2),
        "db_execution_ms": round(root["Execution Time"], 2),
        "top_plan_node": root["Plan"]["Node Type"],
    }


def accuracy_for(engine, sql: str) -> dict:
    with engine.connect() as connection:
        df = pd.read_sql_query(text(sql), connection)
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURE_COLUMNS], df["churn"], test_size=0.2, random_state=42, stratify=df["churn"]
    )
    out = {}
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        out[name] = round(accuracy_score(y_test, model.predict(X_test)), 4)
    return out


def table_sizes(connection) -> dict:
    rows = connection.execute(text("""
        SELECT relname, pg_total_relation_size(oid) AS bytes
        FROM pg_class
        WHERE relname IN ('customers', 'subscriptions', 'service_details',
                          'bench_customers_flat', 'bench_customers_mv')
    """)).all()
    return {name: int(size) for name, size in rows}


def main() -> None:
    engine = get_engine()
    try:
        with engine.begin() as connection:
            prepare_objects(connection)

        results = {name: time_query(engine, sql) for name, sql in QUERIES.items()}
        accuracy = {
            "A. Normalized (3-table JOIN)": accuracy_for(engine, QUERIES["A. Normalized (3-table JOIN)"]),
            "B. Denormalized flat table": accuracy_for(engine, QUERIES["B. Denormalized flat table"]),
        }
        with engine.connect() as connection:
            sizes = table_sizes(connection)

        with engine.begin() as connection:
            drop_objects(connection)

        print(f"\nDATA STRUCTURE BENCHMARK ({REPEATS} runs each)")
        print(f"{'Structure':32} {'median ms':>10} {'DB exec ms':>11}  plan")
        for name, r in results.items():
            print(f"{name:32} {r['median_fetch_ms']:>10} {r['db_execution_ms']:>11}  {r['top_plan_node']}")
        print("\nAccuracy with each structure:", accuracy)
        normalized = sum(sizes.get(t, 0) for t in ("customers", "subscriptions", "service_details"))
        print(f"Storage: normalized tables {normalized / 1024:.0f} KB, "
              f"flat table {sizes.get('bench_customers_flat', 0) / 1024:.0f} KB")

        with open(RESULTS_DIR / "benchmark.json", "w", encoding="utf-8") as file:
            json.dump({
                "repeats": REPEATS,
                "timing": results,
                "accuracy": accuracy,
                "storage_bytes": sizes,
            }, file, indent=4)
        print("\nSaved to results/benchmark.json")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
