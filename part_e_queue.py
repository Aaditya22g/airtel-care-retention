
from pathlib import Path
import json

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CLEAN = DATA / "clean"
OUTPUTS = ROOT / "outputs"

EXTRACTIONS_FILE = OUTPUTS / "extraction_results.csv"
TICKETS_FILE = CLEAN / "tickets.csv"
SCORES_FILE = OUTPUTS / "churn_scores.csv"
FEATURES_FILE = OUTPUTS / "subscriber_features.csv"

QUEUE_SIZE = 25

URGENCY_ORDER = {
    "urgent": 0,
    "normal": 1,
    "low": 2,
}

RISK_ORDER = {
    "High": 0,
    "Medium": 1,
    "Low": 2,
}


def load_accepted_extractions():
    """Load the 293 accepted ticket extractions."""

    df = pd.read_csv(EXTRACTIONS_FILE)

    # Filter accepted extractions if a status column exists.
    if "accepted" in df.columns:
        accepted = df["accepted"].astype(str).str.lower().isin(
            ["true", "1", "yes", "accepted"]
        )
        df = df.loc[accepted].copy()

    elif "status" in df.columns:
        df = df.loc[
            df["status"].astype(str).str.lower() == "accepted"
        ].copy()

    elif "extraction_status" in df.columns:
        df = df.loc[
            df["extraction_status"].astype(str).str.lower()
            == "accepted"
        ].copy()

    required = {
        "ticket_id",
        "urgency",
        "issue_type",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing extraction columns: {sorted(missing)}"
        )

    if len(df) != 293:
        raise ValueError(
            f"Expected 293 accepted extractions, found {len(df)}. "
            "Check the extraction acceptance filter."
        )

    if df["ticket_id"].duplicated().any():
        raise ValueError("Duplicate ticket_id found in extractions.")

    return df


def queue_churn_rate(queue, churn_lookup):
    """Calculate churn rate using distinct subscribers."""

    subscriber_ids = queue["subscriber_id"].drop_duplicates()

    missing = set(subscriber_ids) - set(churn_lookup.index)

    if missing:
        raise ValueError(
            f"{len(missing)} queue subscribers are missing from "
            "subscriber_features.csv"
        )

    return float(churn_lookup.loc[subscriber_ids].mean())


def build_queues():

    OUTPUTS.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 1. Load input files
    # --------------------------------------------------

    extractions = load_accepted_extractions()

    tickets = pd.read_csv(TICKETS_FILE)
    scores = pd.read_csv(SCORES_FILE)
    features = pd.read_csv(FEATURES_FILE)

    # --------------------------------------------------
    # 2. Validate required columns
    # --------------------------------------------------

    required_tickets = {
        "ticket_id",
        "subscriber_id",
        "created_at",
    }

    required_scores = {
        "subscriber_id",
        "risk_band",
        "churn_probability",
    }

    required_features = {
        "subscriber_id",
        "churned",
    }

    for name, df, required in [
        ("clean tickets", tickets, required_tickets),
        ("churn scores", scores, required_scores),
        ("subscriber features", features, required_features),
    ]:

        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"{name} missing columns: {sorted(missing)}"
            )

    # --------------------------------------------------
    # 3. Attach subscriber ID and creation time
    # --------------------------------------------------

    # Use clean tickets as the authoritative source.
    ticket_info = tickets[
        ["ticket_id", "subscriber_id", "created_at"]
    ].copy()

    merged = extractions.merge(
        ticket_info,
        on="ticket_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = merged["_merge"] != "both"

    if unmatched.any():
        raise ValueError(
            f"{int(unmatched.sum())} extracted tickets "
            "could not be matched to clean tickets."
        )

    merged = merged.drop(columns=["_merge"])

    # --------------------------------------------------
    # 4. Attach churn scores
    # --------------------------------------------------

    score_info = scores[
        ["subscriber_id", "risk_band", "churn_probability"]
    ].copy()

    if score_info["subscriber_id"].duplicated().any():
        raise ValueError("Duplicate subscriber_id in churn_scores.csv.")

    merged = merged.merge(
        score_info,
        on="subscriber_id",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    unmatched = merged["_merge"] != "both"

    if unmatched.any():
        raise ValueError(
            f"{int(unmatched.sum())} tickets have no matching "
            "subscriber churn score."
        )

    merged = merged.drop(columns=["_merge"])

    # --------------------------------------------------
    # 5. Prepare sorting columns
    # --------------------------------------------------

    merged["urgency"] = (
        merged["urgency"].astype(str).str.strip().str.lower()
    )

    merged["risk_band"] = (
        merged["risk_band"].astype(str).str.strip().str.title()
    )

    merged["created_at"] = pd.to_datetime(
        merged["created_at"],
        errors="raise",
    )

    if not merged["urgency"].isin(URGENCY_ORDER).all():
        raise ValueError("Unexpected urgency values found.")

    if not merged["risk_band"].isin(RISK_ORDER).all():
        raise ValueError("Unexpected risk_band values found.")

    merged["_urgency_order"] = merged["urgency"].map(
        URGENCY_ORDER
    )

    merged["_risk_order"] = merged["risk_band"].map(
        RISK_ORDER
    )

    # --------------------------------------------------
    # 6. Build urgency-only queue
    # --------------------------------------------------

    urgency_only = (
        merged.sort_values(
            [
                "_urgency_order",
                "created_at",
                "ticket_id",
            ],
            kind="stable",
        )
        .head(QUEUE_SIZE)
        .copy()
    )

    # --------------------------------------------------
    # 7. Build risk-aware queue
    # --------------------------------------------------

    risk_aware = (
        merged.sort_values(
            [
                "_urgency_order",
                "_risk_order",
                "created_at",
                "ticket_id",
            ],
            kind="stable",
        )
        .head(QUEUE_SIZE)
        .copy()
    )

    # --------------------------------------------------
    # 8. Load subscriber churn outcomes
    # --------------------------------------------------

    subscriber_churn = features[
        ["subscriber_id", "churned"]
    ].copy()

    if subscriber_churn["subscriber_id"].duplicated().any():
        raise ValueError(
            "Duplicate subscriber_id in subscriber_features.csv."
        )

    subscriber_churn["churned"] = pd.to_numeric(
        subscriber_churn["churned"],
        errors="raise",
    )

    if not subscriber_churn["churned"].isin([0, 1]).all():
        raise ValueError("churned must contain only 0 or 1.")

    churn_lookup = subscriber_churn.set_index(
        "subscriber_id"
    )["churned"]

    # --------------------------------------------------
    # 9. Calculate evaluation metrics
    # --------------------------------------------------

    base_churn_rate = float(
        subscriber_churn["churned"].mean()
    )

    urgency_churn_rate = queue_churn_rate(
        urgency_only,
        churn_lookup,
    )

    risk_churn_rate = queue_churn_rate(
        risk_aware,
        churn_lookup,
    )

    if base_churn_rate == 0:
        raise ValueError(
            "Base churn rate is zero; cannot calculate lift."
        )

    urgency_distinct = int(
        urgency_only["subscriber_id"].nunique()
    )

    risk_distinct = int(
        risk_aware["subscriber_id"].nunique()
    )

    urgency_low_band = int(
        (urgency_only["risk_band"] == "Low").sum()
    )

    evaluation = {
        "base_churn_rate": round(base_churn_rate, 4),

        "urgency_only_distinct_subscribers":
            urgency_distinct,

        "urgency_only_churn_rate":
            round(urgency_churn_rate, 4),

        "risk_aware_distinct_subscribers":
            risk_distinct,

        "risk_aware_churn_rate":
            round(risk_churn_rate, 4),

        "risk_aware_lift":
            round(risk_churn_rate / base_churn_rate, 2),

        "urgency_only_low_band_tickets":
            urgency_low_band,
    }

    # --------------------------------------------------
    # 10. Acceptance checks
    # --------------------------------------------------

    assert len(urgency_only) == QUEUE_SIZE
    assert len(risk_aware) == QUEUE_SIZE

    assert risk_aware["ticket_id"].is_unique

    # The reference queue should contain only urgent tickets.
    assert risk_aware["urgency"].eq("urgent").all()

    assert risk_churn_rate >= 0.45, (
        f"Risk-aware churn rate too low: {risk_churn_rate}"
    )

    assert risk_churn_rate >= 3 * base_churn_rate, (
        "Risk-aware churn rate is less than 3 times base rate."
    )

    assert urgency_churn_rate <= 0.25, (
        f"Urgency-only churn rate too high: {urgency_churn_rate}"
    )

    # --------------------------------------------------
    # 11. Save risk-aware priority queue
    # --------------------------------------------------

    output_columns = [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability",
    ]

    risk_aware[output_columns].to_csv(
        OUTPUTS / "priority_queue.csv",
        index=False,
    )

    # --------------------------------------------------
    # 12. Save queue evaluation
    # --------------------------------------------------

    with open(
        OUTPUTS / "queue_evaluation.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            evaluation,
            file,
            indent=4,
        )

    # --------------------------------------------------
    # 13. Display results
    # --------------------------------------------------

    print("\nPriority queue generated successfully.")

    print("\nQueue evaluation:")
    print(json.dumps(evaluation, indent=4))

    print("\nFirst five risk-aware tickets:")
    print(
        risk_aware[output_columns]
        .head()
        .to_string(index=False)
    )

    print("\nGenerated files:")
    print(OUTPUTS / "priority_queue.csv")
    print(OUTPUTS / "queue_evaluation.json")


if __name__ == "__main__":
    build_queues()
