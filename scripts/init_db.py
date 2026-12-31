from sqlalchemy import text

# Import models so SQLAlchemy registers their tables.
from app.infrastructure.database import models  # noqa: F401
from app.infrastructure.database.connection import (
    Base,
    engine,
)


def main():
    with engine.begin() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

        connection.execute(text("CREATE EXTENSION IF NOT EXISTS btree_gist"))
        Base.metadata.create_all(bind=connection)

    print("Database initialized successfully.")


if __name__ == "__main__":
    main()
