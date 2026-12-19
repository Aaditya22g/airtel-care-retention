
import pandas as pd
from pathlib import Path


def is_missing(series):
    """Identify missing values while preserving raw data."""
    return (
        series.astype(str).str.strip()
        .isin(["", "NA", "null", "None"])
    )


def audit_subscribers():
    # Read raw files without automatically converting placeholders to NaN
    subscribers = pd.read_csv(
        "data/raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    plans = pd.read_csv(
        "data/plans.csv",
        dtype=str,
        keep_default_na=False
    )

    # Remove nothing from the original data; use copies for calculations
    df = subscribers.copy()

    # 1. Exact duplicate rows
    exact_duplicates = int(df.duplicated().sum())

    # 2. Duplicate subscriber IDs after removing exact duplicates
    df_without_exact = df.drop_duplicates()
    key_duplicates = int(
        df_without_exact["subscriber_id"].duplicated().sum()
    )

    # 3. Missing values
    missing_tenure = is_missing(df["tenure_months"])
    missing_charges = is_missing(df["monthly_charges_inr"])
    missing_support = is_missing(df["support_calls_30d"])
    missing_plan = is_missing(df["plan_id"])

    # 4. Numeric conversions for checks
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    charges = pd.to_numeric(
        df["monthly_charges_inr"], errors="coerce"
    )
    total_billed = pd.to_numeric(
        df["total_billed_inr"], errors="coerce"
    )

    # 5. Tenure outside the allowed range
    tenure_out_of_range = (
        (tenure < 1) | (tenure > 72)
    ).sum()

    # 6. Monthly charges that are zero or negative
    charges_not_positive = (charges <= 0).sum()

    # 7. Billing mismatch, only where tenure and charges are valid
    valid_for_billing = (
        (tenure >= 1) &
        (tenure <= 72) &
        (charges > 0)
    )

    billing_mismatch = (
        total_billed[valid_for_billing]
        != (
            tenure[valid_for_billing] *
            charges[valid_for_billing]
        )
    ).sum()

    # 8. Unparseable signup dates
    parsed_dates = pd.to_datetime(
        df["signup_date"],
        errors="coerce"
    )
    unparseable_dates = parsed_dates.isna().sum()

    # 9. Unknown plan IDs (excluding missing values)
    known_plans = set(plans["plan_id"].astype(str).str.strip())
    non_missing_plan = ~missing_plan

    unknown_plan = (
        non_missing_plan &
        ~df["plan_id"].isin(known_plans)
    ).sum()

    # 10. Preserve raw strings for distinct counts
    contract_distinct = df["contract"].nunique(dropna=False)
    city_distinct = df["city"].nunique(dropna=False)

    # Create report in the exact required order
    report = [
        ("rows", len(df)),
        ("exact_duplicate_rows", exact_duplicates),
        ("key_duplicate_rows_after_exact", key_duplicates),
        ("missing_tenure_months", int(missing_tenure.sum())),
        ("missing_monthly_charges_inr", int(missing_charges.sum())),
        ("missing_support_calls_30d", int(missing_support.sum())),
        ("missing_plan_id", int(missing_plan.sum())),
        ("contract_distinct_raw", int(contract_distinct)),
        ("city_distinct_raw", int(city_distinct)),
        ("tenure_out_of_range", int(tenure_out_of_range)),
        ("monthly_charges_not_positive", int(charges_not_positive)),
        ("billing_total_mismatch", int(billing_mismatch)),
        ("unparseable_signup_date", int(unparseable_dates)),
        ("unknown_plan_id", int(unknown_plan.sum()))
    ]

    report_df = pd.DataFrame(report, columns=["check", "value"])

    Path("outputs").mkdir(exist_ok=True)
    report_df.to_csv("outputs/audit_report.csv", index=False)

    print("Subscriber audit completed.")
    print(report_df.to_string(index=False))


if __name__ == "__main__":
    audit_subscribers()
