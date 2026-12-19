
import re
import sqlite3
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================

DB_PATH = Path("data/care.db")
SQL_PATH = Path("queries.sql")
OUTPUT_DIR = Path("outputs")

REPEATS = 30
TOLERANCE = 0.01


# =========================================================
# 1. LOAD NAMED SQL QUERIES
# =========================================================

def load_named_queries(path):
    text = path.read_text(encoding="utf-8")

    parts = re.split(
        r"^-- name: (\w+)\s*$",
        text,
        flags=re.M
    )

    queries = {
        name: sql.strip().rstrip(";")
        for name, sql in zip(parts[1::2], parts[2::2])
    }

    return queries


# =========================================================
# 2. LOAD DATABASE TABLES INTO PANDAS
# =========================================================

def load_tables(con):
    tables = {}

    table_names = [
        "plans",
        "subscribers",
        "agents",
        "tickets",
        "monthly_usage",
    ]

    for table in table_names:
        tables[table] = pd.read_sql_query(
            f"SELECT * FROM {table}",
            con
        )

    return tables


# =========================================================
# 3. PANDAS IMPLEMENTATION OF q02
# =========================================================

def pandas_q02(tables):
    subscribers = tables["subscribers"].copy()

    result = (
        subscribers.groupby("plan_id")
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churned=("churned", "sum"),
        )
        .reset_index()
    )

    result["churn_rate_pct"] = (
        result["churned"] * 100.0
        / result["subscribers"]
    )

    result = result[
        [
            "plan_id",
            "subscribers",
            "avg_charges_inr",
            "churn_rate_pct",
        ]
    ]

    return (
        result.sort_values("plan_id")
        .reset_index(drop=True)
    )


# =========================================================
# 4. PANDAS IMPLEMENTATION OF q03
# =========================================================

def pandas_q03(tables):
    plans = tables["plans"].copy()
    subscribers = tables["subscribers"].copy()

    subscriber_counts = (
        subscribers.groupby("plan_id")
        .size()
        .rename("subscribers")
        .reset_index()
    )

    result = plans.merge(
        subscriber_counts,
        on="plan_id",
        how="left",
    )

    result["subscribers"] = (
        result["subscribers"]
        .fillna(0)
        .astype(int)
    )

    result = result[
        [
            "plan_id",
            "plan_name",
            "subscribers",
        ]
    ]

    return (
        result.sort_values("plan_id")
        .reset_index(drop=True)
    )


# =========================================================
# 5. PANDAS IMPLEMENTATION OF q05
# =========================================================

def pandas_q05(tables):
    tickets = tables["tickets"].copy()

    billing = set(
        tickets.loc[
            tickets["category"] == "Billing",
            "subscriber_id",
        ].dropna().unique()
    )

    router = set(
        tickets.loc[
            tickets["category"] == "Router",
            "subscriber_id",
        ].dropna().unique()
    )

    result = pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])

    return result


# =========================================================
# 6. PANDAS IMPLEMENTATION OF q07
# =========================================================

def pandas_q07(tables):
    df = tables["subscribers"].copy()

    df = df.sort_values(
        [
            "city",
            "monthly_charges_inr",
            "subscriber_id",
        ],
        ascending=[
            True,
            False,
            True,
        ],
    ).reset_index(drop=True)

    # ROW_NUMBER()
    df["row_num"] = (
        df.groupby("city").cumcount() + 1
    )

    # RANK()
    df["rnk"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    # DENSE_RANK()
    df["dense_rnk"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(
            method="dense",
            ascending=False,
        )
        .astype(int)
    )

    # AVG() OVER (PARTITION BY city)
    df["city_avg_charges_inr"] = (
        df.groupby("city")["monthly_charges_inr"]
        .transform("mean")
    )

    # Select top three subscribers in each city.
    df = df[df["row_num"] <= 3].copy()

    result = df[
        [
            "city",
            "subscriber_id",
            "monthly_charges_inr",
            "row_num",
            "rnk",
            "dense_rnk",
            "city_avg_charges_inr",
        ]
    ]

    return (
        result.sort_values(
            ["city", "row_num"]
        )
        .reset_index(drop=True)
    )


# =========================================================
# 7. PANDAS IMPLEMENTATION OF q08
# =========================================================

def pandas_q08(tables):
    df = tables["monthly_usage"].copy()

    df["month"] = df["month"].astype(str)

    df = df.sort_values(
        [
            "subscriber_id",
            "month",
        ]
    ).reset_index(drop=True)

    grouped = df.groupby(
        "subscriber_id",
        sort=False,
    )

    # LAG(data_gb)
    df["usage_sep_gb"] = (
        grouped["data_gb"].shift(1)
    )

    # Percentage change from previous month.
    df["usage_change_pct"] = (
        100.0
        * (
            df["data_gb"]
            - df["usage_sep_gb"]
        )
        / df["usage_sep_gb"].replace(0, np.nan)
    )

    # Three-month moving average.
    df["usage_3m_avg_gb"] = (
        df.groupby(
            "subscriber_id",
            sort=False,
        )["data_gb"]
        .transform(
            lambda values: values.rolling(
                window=3,
                min_periods=1,
            ).mean()
        )
    )

    # Select October records.
    october = df[
        df["month"].str[5:7] == "10"
    ].copy()

    october = october.rename(
        columns={
            "data_gb": "usage_oct_gb",
        }
    )

    # Required SQL-equivalent rounding.
    october["usage_change_pct"] = (
        october["usage_change_pct"].round(2)
    )

    october["usage_3m_avg_gb"] = (
        october["usage_3m_avg_gb"].round(2)
    )

    result = october[
        [
            "subscriber_id",
            "usage_oct_gb",
            "usage_sep_gb",
            "usage_change_pct",
            "usage_3m_avg_gb",
        ]
    ]

    return (
        result.sort_values("subscriber_id")
        .reset_index(drop=True)
    )


# =========================================================
# 8. DATAFRAME RECONCILIATION FUNCTION
# =========================================================

def compare_dataframes(left, right, sort_columns):
    left = left.copy()
    right = right.copy()

    # Compare column names and their order.
    if list(left.columns) != list(right.columns):
        return False, False

    # Compare row counts and column counts.
    if left.shape != right.shape:
        return False, False

    left = (
        left.sort_values(sort_columns)
        .reset_index(drop=True)
    )

    right = (
        right.sort_values(sort_columns)
        .reset_index(drop=True)
    )

    values_match = True

    for column in left.columns:

        a = left[column]
        b = right[column]

        if (
            pd.api.types.is_numeric_dtype(a)
            and pd.api.types.is_numeric_dtype(b)
        ):
            a_values = pd.to_numeric(
                a,
                errors="coerce",
            ).to_numpy(dtype=float)

            b_values = pd.to_numeric(
                b,
                errors="coerce",
            ).to_numpy(dtype=float)

            if not np.allclose(
                a_values,
                b_values,
                atol=TOLERANCE,
                rtol=0,
                equal_nan=True,
            ):
                values_match = False

        else:
            a_values = (
                a.fillna("<NULL>")
                .astype(str)
                .to_numpy()
            )

            b_values = (
                b.fillna("<NULL>")
                .astype(str)
                .to_numpy()
            )

            if not np.array_equal(
                a_values,
                b_values,
            ):
                values_match = False

    return True, values_match


# =========================================================
# 9. EXECUTION TIME BENCHMARK FUNCTION
# =========================================================

def benchmark(function, repeats=REPEATS):

    # Warm-up execution.
    function()

    timings = []

    for _ in range(repeats):

        start = time.perf_counter()

        function()

        elapsed = time.perf_counter() - start

        timings.append(elapsed * 1000)

    return {
        "avg_time_ms": round(
            float(np.mean(timings)), 4
        ),
        "median_time_ms": round(
            float(np.median(timings)), 4
        ),
        "min_time_ms": round(
            float(np.min(timings)), 4
        ),
    }


# =========================================================
# 10. MAIN EXECUTION
# =========================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not DB_PATH.exists():
        raise FileNotFoundError(
            "Database not found. Run python build_db.py first."
        )

    if not SQL_PATH.exists():
        raise FileNotFoundError(
            "queries.sql not found."
        )

    queries = load_named_queries(SQL_PATH)

    required_queries = [
        "q02_plan_summary",
        "q03_plan_leftjoin",
        "q05_set_operations",
        "q07_top_per_city",
        "q08_usage_trend",
        "q09_features",
    ]

    for name in required_queries:
        if name not in queries:
            raise ValueError(
                f"Missing named query: {name}"
            )

    # -----------------------------------------------------
    # Connect to SQLite.
    # -----------------------------------------------------

    sqlite_con = sqlite3.connect(DB_PATH)

    sqlite_con.execute(
        "PRAGMA foreign_keys = ON"
    )

    tables = load_tables(sqlite_con)

    # -----------------------------------------------------
    # Connect to DuckDB and register the data.
    # -----------------------------------------------------

    duck_con = duckdb.connect(
        database=":memory:"
    )

    for table_name, dataframe in tables.items():
        duck_con.register(
            table_name,
            dataframe,
        )

    # -----------------------------------------------------
    # Calculate independent pandas results.
    # -----------------------------------------------------

    pandas_results = {
        "q02_plan_summary": pandas_q02(tables),
        "q03_plan_leftjoin": pandas_q03(tables),
        "q05_set_operations": pandas_q05(tables),
        "q07_top_per_city": pandas_q07(tables),
        "q08_usage_trend": pandas_q08(tables),
    }

    sort_columns = {
        "q02_plan_summary": ["plan_id"],
        "q03_plan_leftjoin": ["plan_id"],
        "q05_set_operations": ["n_union_all"],
        "q07_top_per_city": ["city", "row_num"],
        "q08_usage_trend": ["subscriber_id"],
    }

    # =====================================================
    # TASK 5: SQLITE VS PANDAS RECONCILIATION
    # =====================================================

    reconciliation_rows = []

    sqlite_results = {}

    for name in [
        "q02_plan_summary",
        "q03_plan_leftjoin",
        "q05_set_operations",
        "q07_top_per_city",
        "q08_usage_trend",
    ]:

        sqlite_df = pd.read_sql_query(
            queries[name],
            sqlite_con,
        )

        sqlite_results[name] = sqlite_df

        columns_match, values_match = (
            compare_dataframes(
                sqlite_df,
                pandas_results[name],
                sort_columns[name],
            )
        )

        reconciliation_rows.append({
            "comparison": (
                f"{name}_sqlite_vs_pandas"
            ),
            "sqlite_rows": len(sqlite_df),
            "pandas_rows": len(
                pandas_results[name]
            ),
            "columns_match": columns_match,
            "values_match": values_match,
            "passed": (
                columns_match and values_match
            ),
        })

    # =====================================================
    # TASK 6: SQLITE VS DUCKDB RECONCILIATION FOR q07
    # =====================================================

    duck_q07 = duck_con.execute(
        queries["q07_top_per_city"]
    ).df()

    columns_match, values_match = (
        compare_dataframes(
            sqlite_results["q07_top_per_city"],
            duck_q07,
            sort_columns["q07_top_per_city"],
        )
    )

    reconciliation_rows.append({
        "comparison": "q07_sqlite_vs_duckdb",
        "sqlite_rows": len(
            sqlite_results["q07_top_per_city"]
        ),
        "pandas_rows": len(duck_q07),
        "columns_match": columns_match,
        "values_match": values_match,
        "passed": (
            columns_match and values_match
        ),
    })

    reconciliation = pd.DataFrame(
        reconciliation_rows
    )

    reconciliation.to_csv(
        OUTPUT_DIR / "sql_pandas_reconciliation.csv",
        index=False,
    )

    # =====================================================
    # TASK 7: EXECUTION TIME COMPARISON
    # =====================================================

    engine_rows = []

    pandas_functions = {
        "q07_top_per_city": (
            lambda: pandas_q07(tables)
        ),
        "q08_usage_trend": (
            lambda: pandas_q08(tables)
        ),
    }

    for query_name in [
        "q07_top_per_city",
        "q08_usage_trend",
    ]:

        # -------------------------------
        # SQLite benchmark
        # -------------------------------

        sqlite_timing = benchmark(
            lambda: pd.read_sql_query(
                queries[query_name],
                sqlite_con,
            )
        )

        engine_rows.append({
            "query": query_name,
            "engine": "SQLite",
            **sqlite_timing,
            "repetitions": REPEATS,
        })

        # -------------------------------
        # Pandas benchmark
        # -------------------------------

        pandas_timing = benchmark(
            pandas_functions[query_name]
        )

        engine_rows.append({
            "query": query_name,
            "engine": "Pandas",
            **pandas_timing,
            "repetitions": REPEATS,
        })

        # -------------------------------
        # DuckDB benchmark
        # -------------------------------

        duck_timing = benchmark(
            lambda: duck_con.execute(
                queries[query_name]
            ).df()
        )

        engine_rows.append({
            "query": query_name,
            "engine": "DuckDB",
            **duck_timing,
            "repetitions": REPEATS,
        })

    engine_comparison = pd.DataFrame(
        engine_rows
    )

    engine_comparison.to_csv(
        OUTPUT_DIR / "engine_comparison.csv",
        index=False,
    )

    # =====================================================
    # TASK 8: GENERATE PART D FEATURE TABLE
    # =====================================================

    feature_columns = [
        "subscriber_id",
        "line",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "tickets_90d",
        "avg_resolution_hours",
        "high_priority_tickets",
        "usage_change_pct",
        "usage_3m_avg_gb",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
    ]

    features = pd.read_sql_query(
        queries["q09_features"],
        sqlite_con,
    )

    # Check exact column order.
    if list(features.columns) != feature_columns:
        raise ValueError(
            "q09_features does not contain the required "
            "15 columns in the required order."
        )

    # Sort by subscriber ID.
    features = (
        features.sort_values("subscriber_id")
        .reset_index(drop=True)
    )

    # Apply required two-decimal rounding.
    for column in [
        "avg_resolution_hours",
        "usage_change_pct",
        "usage_3m_avg_gb",
    ]:
        features[column] = (
            features[column].round(2)
        )

    # Check for duplicate subscriber IDs.
    if features["subscriber_id"].duplicated().any():
        raise ValueError(
            "Duplicate subscriber IDs found in feature table."
        )

    # Check expected row count.
    expected_subscribers = len(
        tables["subscribers"]
    )

    if len(features) != expected_subscribers:
        raise ValueError(
            f"Feature table contains {len(features)} rows; "
            f"expected {expected_subscribers}."
        )

    # Save Part D feature table.
    features.to_csv(
        OUTPUT_DIR / "subscriber_features.csv",
        index=False,
    )

    # =====================================================
    # 11. DISPLAY RESULTS
    # =====================================================

    print("\n========================================")
    print("SQL / PANDAS / DUCKDB RECONCILIATION")
    print("========================================")

    print(
        reconciliation.to_string(index=False)
    )

    print("\n========================================")
    print("EXECUTION TIME COMPARISON (ms)")
    print("========================================")

    print(
        engine_comparison.to_string(index=False)
    )

    print("\n========================================")
    print("PART D FEATURE TABLE")
    print("========================================")

    print(
        "Shape:",
        features.shape,
    )

    print(
        "First subscriber:",
        features.iloc[0]["subscriber_id"],
    )

    print(
        "Last subscriber:",
        features.iloc[-1]["subscriber_id"],
    )

    print(
        "Sorted by subscriber ID:",
        features["subscriber_id"].is_monotonic_increasing,
    )

    # Final reconciliation status.
    if reconciliation["passed"].all():
        print(
            "\nAll reconciliation checks passed."
        )
    else:
        print(
            "\nWARNING: Some reconciliation checks failed."
        )

    print("\nGenerated files:")
    print(
        "outputs/sql_pandas_reconciliation.csv"
    )
    print(
        "outputs/engine_comparison.csv"
    )
    print(
        "outputs/subscriber_features.csv"
    )

    sqlite_con.close()
    duck_con.close()


# =========================================================
# SCRIPT ENTRY POINT
# =========================================================

if __name__ == "__main__":
    main()
