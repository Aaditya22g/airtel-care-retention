
import sqlite3
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "care.db"
SCHEMA_PATH = BASE_DIR / "schema.sql"


def create_database():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("PRAGMA foreign_keys = ON")

        with open(SCHEMA_PATH, "r", encoding="utf-8") as file:
            schema = file.read()

        conn.executescript(schema)

        # Verify foreign-key enforcement
        fk_status = conn.execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0]

        if fk_status != 1:
            raise RuntimeError("Foreign-key enforcement is disabled.")

    print(f"Database created successfully: {DB_PATH}")


if __name__ == "__main__":
    create_database()
