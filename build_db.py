
import sqlite3
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "care.db"
CLEAN_DIR = BASE_DIR / "data" / "clean"
PLANS_PATH = BASE_DIR / "data" / "plans.csv"
AGENTS_PATH = BASE_DIR / "data" / "agents.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def load_database():
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Remove the old database so that loading starts cleanly.
    if DB_PATH.exists():
        DB_PATH.unlink()

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("PRAGMA foreign_keys = ON")

        if conn.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
            raise RuntimeError("Foreign-key enforcement is disabled.")

        schema = (BASE_DIR / "schema.sql").read_text(encoding="utf-8")
        conn.executescript(schema)

        plans = pd.read_csv(PLANS_PATH, dtype=str, keep_default_na=False)
        agents = pd.read_csv(AGENTS_PATH, dtype=str, keep_default_na=False)
        subscribers = pd.read_csv(
            CLEAN_DIR / "subscribers.csv",
            dtype=str,
            keep_default_na=False
        )
        tickets = pd.read_csv(
            CLEAN_DIR / "tickets.csv",
            dtype=str,
            keep_default_na=False
        )
        usage = pd.read_csv(
            CLEAN_DIR / "monthly_usage.csv",
            dtype=str,
            keep_default_na=False
        )

        # Convert autopay from Yes/No to 1/0.
        subscribers["autopay"] = (
            subscribers["autopay"].map({"Yes": 1, "No": 0})
        )

        # Insert parent tables first.
        plans.to_sql("plans", conn, if_exists="append", index=False)
        agents.to_sql("agents", conn, if_exists="append", index=False)

        # Exclude Part A bookkeeping columns.
        subscriber_columns = [
            "subscriber_id", "name", "phone", "city", "plan_id",
            "contract", "tenure_months", "monthly_charges_inr",
            "support_calls_30d", "autopay", "signup_date",
            "cancellation_reason", "retention_offer_declined", "churned"
        ]

        subscribers[subscriber_columns].to_sql(
            "subscribers", conn, if_exists="append", index=False
        )

        tickets.to_sql("tickets", conn, if_exists="append", index=False)
        usage.to_sql("monthly_usage", conn, if_exists="append", index=False)

        # Save row counts.
        tables = [
            "plans", "subscribers", "agents", "tickets", "monthly_usage"
        ]

        counts = []
        for table in tables:
            count = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]
            counts.append({"table": table, "rows": count})

        pd.DataFrame(counts).to_csv(
            OUTPUT_DIR / "db_counts.csv", index=False
        )

    print("Database loaded successfully.")
    print(pd.DataFrame(counts).to_string(index=False))


if __name__ == "__main__":
    load_database()
