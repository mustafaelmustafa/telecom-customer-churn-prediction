"""Check that the PostgreSQL settings in .env work."""

from sqlalchemy import text

from db_config import get_engine


def main() -> None:
    engine = get_engine()
    try:
        with engine.connect() as connection:
            database, user = connection.execute(
                text("SELECT current_database(), current_user")
            ).fetchone()
        print("DATABASE CONNECTION SUCCESSFUL!")
        print(f"Database: {database}")
        print(f"User: {user}")
    except Exception as error:
        print("DATABASE CONNECTION FAILED!")
        print(f"Error: {error}")
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
