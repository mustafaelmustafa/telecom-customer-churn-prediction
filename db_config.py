"""Shared PostgreSQL connection settings for all project scripts.

Every script imports `get_engine()` from here, so the connection is defined
in one place. Values come from the `.env` file (never committed to GitHub).
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL, Engine

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")

REQUIRED_SETTINGS = ["DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD"]


def get_engine() -> Engine:
    """Create a SQLAlchemy engine for the telecom_churn database."""
    missing = [key for key in REQUIRED_SETTINGS if not os.getenv(key)]
    if missing:
        raise ValueError(f"Missing database settings in .env: {', '.join(missing)}")

    url = URL.create(
        drivername="postgresql+psycopg2",
        username=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT")),
        database=os.getenv("DB_NAME"),
    )
    return create_engine(url, pool_pre_ping=True)
