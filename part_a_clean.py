import hashlib
import json
import pandas as pd

from pathlib import Path

from part_a_ingest import fetch_all
from mock_api import MockTicketAPI

import random

DATA = Path("data")
CLEAN = DATA / "clean"
OUTPUTS = Path("outputs")


SUBSCRIBER_COLUMNS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract",
    "tenure_months", "monthly_charges_inr", "support_calls_30d",
    "autopay", "signup_date", "cancellation_reason",
    "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed",
    "support_calls_30d_imputed", "billing_mismatch",
    "signup_date_invalid"
]


# ============================================================
# TASK 3: AUDIT SUBSCRIBER DATA
# ============================================================

def is_missing(series):
    """Identify missing values while preserving raw data."""
    return (
        series.astype(str).str.strip()
        .isin(["", "NA", "null", "None"])
    )


def audit_subscribers():

    subscribers = pd.read_csv(
        DATA / "raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    plans = pd.read_csv(
        DATA / "plans.csv",
        dtype=str,
        keep_default_na=False
    )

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
    tenure = pd.to_numeric(
        df["tenure_months"], errors="coerce"
    )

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

    # 9. Unknown plan IDs, excluding missing values
    known_plans = set(
        plans["plan_id"].astype(str).str.strip()
    )

    non_missing_plan = ~missing_plan

    unknown_plan = (
        non_missing_plan &
        ~df["plan_id"].isin(known_plans)
    ).sum()

    # 10. Raw distinct counts
    contract_distinct = df["contract"].nunique(dropna=False)
    city_distinct = df["city"].nunique(dropna=False)

    # Report in the exact required order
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

    report_df = pd.DataFrame(
        report,
        columns=["check", "value"]
    )

    OUTPUTS.mkdir(parents=True, exist_ok=True)

    report_df.to_csv(
        OUTPUTS / "audit_report.csv",
        index=False
    )

    print("\nSubscriber audit completed.")
    print(report_df.to_string(index=False))


# ============================================================
# TASK 5: SUBSCRIBER DATA CLEANING
# ============================================================

def normalise_text(df):
    """Trim every field and collapse repeated inner spaces."""

    df = df.copy()

    for col in df.columns:
        df[col] = (
            df[col].astype("string")
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    return df


def replace_missing_values(df):
    """Replace missing placeholders except in cancellation_reason."""

    df = df.copy()

    placeholders = ["", "NA", "null", "None"]

    for col in df.columns:
        if col == "cancellation_reason":
            continue

        df[col] = df[col].mask(
            df[col].isin(placeholders),
            pd.NA
        )

    return df


def clean_subscribers():

    raw = pd.read_csv(
        DATA / "raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    df = normalise_text(raw)
    df = replace_missing_values(df)

    # 1. Normalise text fields
    df["name"] = df["name"].str.title()
    df["city"] = df["city"].str.title()

    df["phone"] = (
        df["phone"]
        .fillna("")
        .str.replace(r"\D", "", regex=True)
        .str[-10:]
    )

    df["contract"] = (
        df["contract"]
        .str.lower()
        .str.replace(r"\s+", "-", regex=True)
        .replace({
            "mnth-to-month": "month-to-month"
        })
    )

    # 2. Drop exact duplicate rows
    before = len(df)

    df = df.drop_duplicates(keep="first").copy()

    exact_duplicates_dropped = before - len(df)

    # 3. Remove stale duplicate subscriber IDs
    # Latest last_updated is retained.
    # If dates tie, the later row in the file is retained.

    df["_row_order"] = range(len(df))

    df["_updated_sort"] = pd.to_datetime(
        df["last_updated"],
        errors="coerce"
    )

    before = len(df)

    df = (
        df.sort_values(
            ["_updated_sort", "_row_order"],
            na_position="first",
            kind="stable"
        )
        .drop_duplicates(
            subset="subscriber_id",
            keep="last"
        )
        .copy()
    )

    stale_key_duplicates_dropped = before - len(df)

    df = df.drop(
        columns=["_row_order", "_updated_sort"]
    )

    # 4. Reject missing and unknown plan IDs

    plans = pd.read_csv(
        DATA / "plans.csv",
        dtype=str,
        keep_default_na=False
    )

    valid_plan_ids = set(
        plans["plan_id"].str.strip()
    )

    missing_plan = df["plan_id"].isna()

    unknown_plan = (
        df["plan_id"].notna() &
        ~df["plan_id"].isin(valid_plan_ids)
    )

    rejected = []

    for _, row in df[missing_plan].iterrows():
        rejected.append({
            "entity": "subscriber",
            "record_id": row["subscriber_id"],
            "reason": "missing_plan_id"
        })

    for _, row in df[unknown_plan].iterrows():
        rejected.append({
            "entity": "subscriber",
            "record_id": row["subscriber_id"],
            "reason": "unknown_plan_id"
        })

    rejected_subscribers = int(
        missing_plan.sum() + unknown_plan.sum()
    )

    df = df[
        ~(missing_plan | unknown_plan)
    ].copy()

    # 5. Convert numeric columns

    numeric_columns = [
        "tenure_months",
        "monthly_charges_inr",
        "total_billed_inr",
        "support_calls_30d",
        "retention_offer_declined",
        "churned"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # 6. Invalid values become missing

    df.loc[
        ~df["tenure_months"].between(1, 72),
        "tenure_months"
    ] = float("nan")

    df.loc[
        df["monthly_charges_inr"] <= 0,
        "monthly_charges_inr"
    ] = float("nan")

    # 7. Identify values requiring imputation

    df["tenure_months_imputed"] = (
        df["tenure_months"].isna()
    )

    df["monthly_charges_inr_imputed"] = (
        df["monthly_charges_inr"].isna()
    )

    df["support_calls_30d_imputed"] = (
        df["support_calls_30d"].isna()
    )

    # 8. Impute tenure using overall median

    tenure_median = df["tenure_months"].median()

    df["tenure_months"] = (
        df["tenure_months"].fillna(tenure_median)
    )

    # 9. Impute support calls using overall median

    support_median = df["support_calls_30d"].median()

    df["support_calls_30d"] = (
        df["support_calls_30d"].fillna(support_median)
    )

    # 10. Impute monthly charges using plan-wise median

    plan_medians = (
        df.groupby("plan_id")["monthly_charges_inr"]
        .transform("median")
    )

    df["monthly_charges_inr"] = (
        df["monthly_charges_inr"].fillna(plan_medians)
    )

    # 11. Parse signup dates

    parsed_dates = pd.to_datetime(
        df["signup_date"],
        errors="coerce"
    )

    df["signup_date_invalid"] = parsed_dates.isna()

    df["signup_date"] = (
        parsed_dates.dt.strftime("%Y-%m-%d")
    )

    df["signup_date"] = df["signup_date"].fillna("")

    # 12. Flag billing mismatches
    # Only check rows where tenure and charges were not imputed.

    billed = df["total_billed_inr"]

    expected_billed = (
        df["tenure_months"] *
        df["monthly_charges_inr"]
    )

    eligible_for_billing_check = (
        ~df["tenure_months_imputed"] &
        ~df["monthly_charges_inr_imputed"] &
        billed.notna()
    )

    df["billing_mismatch"] = False

    df.loc[
        eligible_for_billing_check,
        "billing_mismatch"
    ] = (
        billed[eligible_for_billing_check]
        != expected_billed[eligible_for_billing_check]
    )

    # 13. Select exact output columns and order

    df = df[SUBSCRIBER_COLUMNS].copy()

    integer_columns = [
        "tenure_months",
        "support_calls_30d",
        "retention_offer_declined",
        "churned"
    ]

    for col in integer_columns:
        df[col] = df[col].astype(int)

    df = (
        df.sort_values("subscriber_id")
        .reset_index(drop=True)
    )

    CLEAN.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        CLEAN / "subscribers.csv",
        index=False
    )

    stats = {
        "exact_duplicates_dropped": int(
            exact_duplicates_dropped
        ),
        "stale_key_duplicates_dropped": int(
            stale_key_duplicates_dropped
        ),
        "rejected_subscribers": int(
            rejected_subscribers
        ),
        "imputed_tenure_months": int(
            df["tenure_months_imputed"].sum()
        ),
        "imputed_monthly_charges_inr": int(
            df["monthly_charges_inr_imputed"].sum()
        ),
        "imputed_support_calls_30d": int(
            df["support_calls_30d_imputed"].sum()
        ),
        "billing_mismatch_flagged": int(
            df["billing_mismatch"].sum()
        ),
        "signup_date_invalid_flagged": int(
            df["signup_date_invalid"].sum()
        ),
        "subscribers_out": int(len(df))
    }

    return df, stats, rejected


# ============================================================
# TASK 5: TICKET DATA CLEANING
# ============================================================

def clean_tickets(valid_subscriber_ids):

    api = MockTicketAPI()

    rows, _ = fetch_all(
        api,
        sleep=lambda seconds: None
    )

    tickets = pd.DataFrame(rows)

    original_columns = list(tickets.columns)

    orphan_mask = (
        ~tickets["subscriber_id"].isin(
            valid_subscriber_ids
        )
    )

    rejected = []

    for _, row in tickets[orphan_mask].iterrows():
        rejected.append({
            "entity": "ticket",
            "record_id": row["ticket_id"],
            "reason": "orphan_subscriber"
        })

    tickets = tickets[~orphan_mask].copy()

    # Parse created_at
    parsed = pd.to_datetime(
        tickets["created_at"],
        errors="coerce",
        utc=True
    )

    tickets["created_at"] = (
        parsed.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    tickets["created_at"] = (
        tickets["created_at"].fillna("")
    )

    # Open tickets retain empty resolution_hours
    tickets["resolution_hours"] = (
        tickets["resolution_hours"].fillna("")
    )

    tickets = (
        tickets[original_columns]
        .sort_values("ticket_id")
        .reset_index(drop=True)
    )

    tickets.to_csv(
        CLEAN / "tickets.csv",
        index=False
    )

    return tickets, rejected


# ============================================================
# TASK 5: MONTHLY USAGE DATA CLEANING
# ============================================================

def clean_monthly_usage(valid_subscriber_ids):

    usage = pd.read_csv(
        DATA / "monthly_usage.csv",
        dtype=str,
        keep_default_na=False
    )

    orphan_mask = (
        ~usage["subscriber_id"].isin(
            valid_subscriber_ids
        )
    )

    rejected = []

    for _, row in usage[orphan_mask].iterrows():
        rejected.append({
            "entity": "monthly_usage",
            "record_id": (
                f"{row['subscriber_id']}|{row['month']}"
            ),
            "reason": "orphan_subscriber"
        })

    usage = usage[~orphan_mask].copy()

    usage = usage.reset_index(drop=True)

    usage.to_csv(
        CLEAN / "monthly_usage.csv",
        index=False
    )

    return usage, rejected


# ============================================================
# SHA-256 AND COMPLETE CLEANING RUN
# ============================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(65536),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def run_cleaning():

    CLEAN.mkdir(parents=True, exist_ok=True)
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    # Clean subscribers
    subscribers, stats, rejected = clean_subscribers()

    valid_ids = set(
        subscribers["subscriber_id"]
    )

    # Clean tickets
    tickets, rejected_tickets = clean_tickets(
        valid_ids
    )

    # Clean monthly usage
    usage, rejected_usage = clean_monthly_usage(
        valid_ids
    )

    rejected.extend(rejected_tickets)
    rejected.extend(rejected_usage)

    # Save rejected records
    rejected_df = pd.DataFrame(
        rejected,
        columns=["entity", "record_id", "reason"]
    )

    rejected_df.to_csv(
        OUTPUTS / "rejected_rows.csv",
        index=False
    )

    # Update cleaning statistics
    stats.update({
        "tickets_out": int(len(tickets)),
        "usage_rows_out": int(len(usage)),
        "rejected_tickets": int(len(rejected_tickets)),
        "rejected_usage_rows": int(len(rejected_usage))
    })

    digest = sha256_file(
        CLEAN / "subscribers.csv"
    )

    return stats, digest

def run_imputation_experiment():
    """Compare global mean, global median and plan-wise median imputation."""

    df = pd.read_csv(
        "data/clean/subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    # Use only subscribers whose original charges were valid.
    eligible = df[
        df["monthly_charges_inr_imputed"].str.lower() == "false"
    ].copy()

    eligible["monthly_charges_inr"] = pd.to_numeric(
        eligible["monthly_charges_inr"]
    )

    eligible = eligible.sort_values("subscriber_id").reset_index(drop=True)

    if len(eligible) < 200:
        raise ValueError("Fewer than 200 eligible subscribers.")

    # Select 200 records deterministically.
    rng = random.Random(7)
    hidden_indices = rng.sample(range(len(eligible)), 200)

    hidden = eligible.iloc[hidden_indices].copy()
    observed = eligible.drop(index=hidden_indices).copy()

    actual_values = hidden["monthly_charges_inr"]

    # Calculate imputation values using only observed records.
    global_mean = observed["monthly_charges_inr"].mean()
    global_median = observed["monthly_charges_inr"].median()

    plan_medians = observed.groupby("plan_id")[
        "monthly_charges_inr"
    ].median()

    # Strategy 1: Global mean
    mean_predictions = [global_mean] * len(hidden)

    # Strategy 2: Global median
    median_predictions = [global_median] * len(hidden)

    # Strategy 3: Plan-wise median
    plan_predictions = hidden["plan_id"].map(plan_medians)

    # Fallback if a plan has no observed records.
    plan_predictions = plan_predictions.fillna(global_median)

    results = [
        {
            "strategy": "global_mean",
            "mae_inr": (
                actual_values - mean_predictions
            ).abs().mean()
        },
        {
            "strategy": "global_median",
            "mae_inr": (
                actual_values - median_predictions
            ).abs().mean()
        },
        {
            "strategy": "plan_median",
            "mae_inr": (
                actual_values - plan_predictions
            ).abs().mean()
        }
    ]

    output = pd.DataFrame(results)
    Path("outputs").mkdir(exist_ok=True)
    output.to_csv(
        "outputs/imputation_experiment.csv",
        index=False,
        float_format="%.2f"
    )

    print("\nImputation experiment results:")
    print(output.to_string(index=False))
# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    CLEAN.mkdir(parents=True, exist_ok=True)

    # First run subscriber audit
    audit_subscribers()

    # First complete cleaning run
    stats_run1, hash_run1 = run_cleaning()

    # Second complete cleaning run
    stats_run2, hash_run2 = run_cleaning()

    # Check reproducibility
    if hash_run1 != hash_run2:
        raise RuntimeError(
            "Cleaning is not repeatable: "
            "SHA-256 hashes do not match."
        )

    # Generate final clean log
    clean_log = stats_run2.copy()

    clean_log["sha256_run1"] = hash_run1
    clean_log["sha256_run2"] = hash_run2

    with open(
        OUTPUTS / "clean_log.json",
        "w"
    ) as file:
        json.dump(
            clean_log,
            file,
            indent=4
        )

    print("\nCleaning completed successfully.")

    print(
        json.dumps(
            clean_log,
            indent=4
        )
    )

    #imputation experiment
    run_imputation_experiment()
