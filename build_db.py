
import sqlite3
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "care.db"
CLEAN_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"

PLANS_PATH = BASE_DIR / "data" / "plans.csv"
AGENTS_PATH = BASE_DIR / "data" / "agents.csv"


def get_connection():
    """Open database connection with foreign-key enforcement enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")

    if conn.execute("PRAGMA foreign_keys").fetchone()[0] != 1:
        conn.close()
        raise RuntimeError("Foreign-key enforcement is disabled.")

    return conn


def load_database():
    """Create database and load all cleaned datasets."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = get_connection()

    try:
        # Create database tables.
        schema = (BASE_DIR / "schema.sql").read_text(encoding="utf-8")
        conn.executescript(schema)

        # Read source datasets.
        plans = pd.read_csv(
            PLANS_PATH, dtype=str, keep_default_na=False
        )
        agents = pd.read_csv(
            AGENTS_PATH, dtype=str, keep_default_na=False
        )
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

        # Convert autopay to integer representation.
        subscribers["autopay"] = subscribers["autopay"].map(
            {"Yes": 1, "No": 0}
        )

        if subscribers["autopay"].isna().any():
            raise ValueError("Unexpected autopay value found.")

        # Convert empty optional fields to SQL NULL.
        for column in ["signup_date", "cancellation_reason"]:
            subscribers[column] = subscribers[column].replace("", None)

        tickets["resolution_hours"] = tickets[
            "resolution_hours"
        ].replace("", None)

        # Insert data in foreign-key dependency order.
        plans.to_sql("plans", conn, if_exists="append", index=False)
        agents.to_sql("agents", conn, if_exists="append", index=False)

        subscriber_columns = [
            "subscriber_id",
            "name",
            "phone",
            "city",
            "plan_id",
            "contract",
            "tenure_months",
            "monthly_charges_inr",
            "support_calls_30d",
            "autopay",
            "signup_date",
            "cancellation_reason",
            "retention_offer_declined",
            "churned",
        ]

        subscribers[subscriber_columns].to_sql(
            "subscribers", conn, if_exists="append", index=False
        )

        tickets.to_sql(
            "tickets", conn, if_exists="append", index=False
        )

        usage.to_sql(
            "monthly_usage", conn, if_exists="append", index=False
        )

        # Generate database row counts.
        tables = [
            "plans",
            "subscribers",
            "agents",
            "tickets",
            "monthly_usage",
        ]

        counts = []

        for table in tables:
            count = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            counts.append({
                "table": table,
                "rows": count
            })

        pd.DataFrame(counts).to_csv(
            OUTPUT_DIR / "db_counts.csv", index=False
        )

        print("Database loaded successfully.")
        print(pd.DataFrame(counts).to_string(index=False))

    finally:
        conn.close()


def test_constraints():
    """Test five database constraints and two default values."""
    conn = get_connection()
    results = []

    try:
        # Fetch valid records to use as templates.
        subscriber = conn.execute("""
            SELECT
                subscriber_id, name, phone, city, plan_id,
                contract, tenure_months, monthly_charges_inr,
                support_calls_30d, autopay, signup_date,
                cancellation_reason, retention_offer_declined,
                churned
            FROM subscribers
            LIMIT 1
        """).fetchone()

        ticket = conn.execute("""
            SELECT
                ticket_id, subscriber_id, created_at, category,
                channel, priority, city, agent_id,
                resolution_hours, text
            FROM tickets
            LIMIT 1
        """).fetchone()

        if subscriber is None or ticket is None:
            raise RuntimeError("Database does not contain template records.")

        def test_insert(test_name, sql, values):
            """Run one insert test and roll back its changes."""
            conn.execute("SAVEPOINT constraint_test")

            try:
                conn.execute(sql, values)

                results.append({
                    "test": test_name,
                    "status": "FAIL",
                    "error": "Insert unexpectedly succeeded"
                })

            except sqlite3.IntegrityError as error:
                results.append({
                    "test": test_name,
                    "status": "PASS",
                    "error": str(error)
                })

            finally:
                conn.execute("ROLLBACK TO constraint_test")
                conn.execute("RELEASE constraint_test")

        subscriber_sql = """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id,
                contract, tenure_months, monthly_charges_inr,
                support_calls_30d, autopay, signup_date,
                cancellation_reason, retention_offer_declined,
                churned
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        # 1. Foreign-key constraint: unknown plan_id.
        values = list(subscriber)
        values[0] = "TEST_FK_PLAN"
        values[2] = "9000000001"
        values[4] = "P99"

        test_insert(
            "fk_unknown_plan",
            subscriber_sql,
            tuple(values)
        )

        # 2. Primary-key constraint: duplicate subscriber_id.
        values = list(subscriber)
        values[2] = "9000000002"

        test_insert(
            "pk_duplicate",
            subscriber_sql,
            tuple(values)
        )

        # 3. Unique constraint: duplicate phone.
        values = list(subscriber)
        values[0] = "TEST_UNIQUE_PHONE"

        test_insert(
            "unique_phone",
            subscriber_sql,
            tuple(values)
        )

        # 4. NOT NULL constraint: NULL subscriber name.
        values = list(subscriber)
        values[0] = "TEST_NOT_NULL"
        values[1] = None
        values[2] = "9000000003"

        test_insert(
            "not_null_name",
            subscriber_sql,
            tuple(values)
        )

        # 5. Foreign-key constraint: unknown subscriber_id in tickets.
        ticket_sql = """
            INSERT INTO tickets (
                ticket_id, subscriber_id, created_at, category,
                channel, priority, city, agent_id,
                resolution_hours, text
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        ticket_values = list(ticket)
        ticket_values[0] = "TEST_FK_SUBSCRIBER"
        ticket_values[1] = "UNKNOWN_SUBSCRIBER"

        test_insert(
            "fk_unknown_subscriber",
            ticket_sql,
            tuple(ticket_values)
        )

        # 6. Test default values for country and support_calls_30d.
        conn.execute("SAVEPOINT defaults_test")

        try:
            default_values = list(subscriber)
            default_values[0] = "TEST_DEFAULTS"
            default_values[2] = "9000000004"

            # Omit support_calls_30d so its DEFAULT is applied.
            # country is also omitted because it has a DEFAULT.
            conn.execute("""
                INSERT INTO subscribers (
                    subscriber_id, name, phone, city, plan_id,
                    contract, tenure_months, monthly_charges_inr,
                    autopay, signup_date, cancellation_reason,
                    retention_offer_declined, churned
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                default_values[0],
                default_values[1],
                default_values[2],
                default_values[3],
                default_values[4],
                default_values[5],
                default_values[6],
                default_values[7],
                default_values[9],
                default_values[10],
                default_values[11],
                default_values[12],
                default_values[13],
            ))

            defaults = conn.execute("""
                SELECT country, support_calls_30d
                FROM subscribers
                WHERE subscriber_id = 'TEST_DEFAULTS'
            """).fetchone()

            passed = defaults == ("India", 0)

            results.append({
                "test": "default_values",
                "status": "PASS" if passed else "FAIL",
                "error": (
                    f"country={defaults[0]}, "
                    f"support_calls_30d={defaults[1]}"
                )
            })

        finally:
            conn.execute("ROLLBACK TO defaults_test")
            conn.execute("RELEASE defaults_test")

        # Save constraint-test report.
        report = pd.DataFrame(results)
        report.to_csv(
            OUTPUT_DIR / "constraint_tests.csv",
            index=False
        )

        print("\nConstraint test results:")
        print(report.to_string(index=False))

    finally:
        conn.close()


if __name__ == "__main__":
    load_database()
    test_constraints()
