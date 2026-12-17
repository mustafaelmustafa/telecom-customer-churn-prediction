"""Create all tables and indexes from sql/schema.sql.

Run once before loading data:
    python setup_database.py
The script is safe to run again; existing tables are kept.
"""

from pathlib import Path

from sqlalchemy import text

from db_config import get_engine

SCHEMA_PATH = Path(__file__).resolve().parent / "sql" / "schema.sql"


def main() -> None:
    engine = get_engine()
    sql = SCHEMA_PATH.read_text(encoding="utf-8")
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql(sql)
            tables = connection.execute(text("""
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'public'
                ORDER BY table_name;
            """)).scalars().all()
        print("Schema created successfully. Tables:")
        for name in tables:
            print(f"  - {name}")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
