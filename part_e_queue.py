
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
    df = pd.read_csv(EXTRACTIONS_FILE)

    # Support common accepted-status column conventions.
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
            df["extraction_status"].astype(str).str.lower() == "accepted"
        ].copy()

    # If there is no status column, assume the file already contains
    # only accepted extractions.
    required = {"ticket_id", "subscriber_id", "urgency", "issue_type"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing extraction columns: {sorted(missing)}"
        )

    if len(df) != 293:
        raise ValueError(
            f"Expected 293 accepted extractions, found {len(df)}. "
            "Check the accepted-status filter."
        )

    return df


def build_queues():
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    extractions = load_accepted_extractions()

    tickets = pd.read_csv(TICKETS_FILE)
    scores = pd.read_csv(SCORES_FILE)
    features = pd.read_csv(FEATURES_FILE)

    # Validate required input columns.
    required_tickets = {"ticket_id", "created_at"}
    required_scores = {
        "subscriber_id",
        "risk_band",
        "churn_probability",
    }
    required_features = {"subscriber_id", "churned"}

    for name, df, required in [
        ("tickets", tickets, required_tickets),
        ("churn_scores", scores, required_scores),
        ("subscriber_features", features, required_features),
    ]:
        missing = required - set(df.columns)
        if missing:
            raise ValueError(
                f"{name} is missing columns: {sorted(missing)}"
            )

    # Attach ticket creation time.
    tickets = tickets[["ticket_id", "created_at"]].copy()

    # Attach subscriber risk and churn probability.
    scores = scores[
        ["subscriber_id", "risk_band", "churn_probability"]
    ].copy()

    merged = extractions.merge(
        tickets,
        on="ticket_id",
        how="left",
        validate="many_to_one",
    )

    merged = merged.merge(
        scores,
        on="subscriber_id",
        how="left",
        validate="many_to_one",
    )

    if merged["created_at"].isna().any():
        raise ValueError("Some tickets have no matching created_at.")

    if merged[["risk_band", "churn_probability"]].isna().any().any():
        raise ValueError("Some subscribers have no matching churn score.")

    # Normalize values used for ordering.
    merged["urgency"] = merged["urgency"].astype(str).str.lower()
    merged["risk_band"] = merged["risk_band"].astype(str).str.title()
    merged["created_at"] = pd.to_datetime(
        merged["created_at"], errors="raise"
    )

    if not merged["urgency"].isin(URGENCY_ORDER).all():
        raise ValueError("Unexpected urgency value found.")

    if not merged["risk_band"].isin(RISK_ORDER).all():
        raise ValueError("Unexpected risk_band value found.")

    merged["_urgency_order"] = merged["urgency"].map(URGENCY_ORDER)
    merged["_risk_order"] = merged["risk_band"].map(RISK_ORDER)

    # Queue 1: urgency, creation time, ticket ID.
    urgency_only = (
        merged.sort_values(
            ["_urgency_order", "created_at", "ticket_id"],
            kind="stable",
        )
        .head(QUEUE_SIZE)
        .copy()
    )

    # Queue 2: urgency, risk band, creation time, ticket ID.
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

    # Calculate churn rate using distinct subscribers.
    subscriber_churn = features[
        ["subscriber_id", "churned"]
    ].drop_duplicates("subscriber_id")

    if subscriber_churn["subscriber_id"].duplicated().any():
        raise ValueError("Duplicate subscriber records in feature table.")

    churn_lookup = subscriber_churn.set_index("subscriber_id")["churned"]

    def queue_churn_rate(queue):
        distinct_ids = queue["subscriber_id"].drop_duplicates()

        missing_ids = set(distinct_ids) - set(churn_lookup.index)
        if missing_ids:
            raise ValueError(
                f"{len(missing_ids)} queue subscribers missing from "
                "subscriber_features.csv"
            )

        return float(churn_lookup.loc[distinct_ids].mean())

    base_churn_rate = float(subscriber_churn["churned"].mean())

    urgency_rate = queue_churn_rate(urgency_only)
    risk_rate = queue_churn_rate(risk_aware)

    if base_churn_rate == 0:
        raise ValueError("Base churn rate is zero; lift cannot be calculated.")

    urgency_distinct = int(urgency_only["subscriber_id"].nunique())
    risk_distinct = int(risk_aware["subscriber_id"].nunique())

    low_band_count = int(
        (urgency_only["risk_band"] == "Low").sum()
    )

    evaluation = {
        "base_churn_rate": round(base_churn_rate, 4),
        "urgency_only_distinct_subscribers": urgency_distinct,
        "urgency_only_churn_rate": round(urgency_rate, 4),
        "risk_aware_distinct_subscribers": risk_distinct,
        "risk_aware_churn_rate": round(risk_rate, 4),
        "risk_aware_lift": round(risk_rate / base_churn_rate, 2),
        "urgency_only_low_band_tickets": low_band_count,
    }

    # Save the risk-aware queue in the required column order.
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

    with open(
        OUTPUTS / "queue_evaluation.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(evaluation, file, indent=4)

    # Basic acceptance checks.
    assert len(risk_aware) == QUEUE_SIZE
    assert risk_aware["ticket_id"].is_unique
    assert risk_aware["urgency"].eq("urgent").all()

    print("Priority queue and evaluation generated.")
    print("\nQueue evaluation:")
    print(json.dumps(evaluation, indent=4))
    print("\nFirst risk-aware queue row:")
    print(risk_aware[output_columns].head(1).to_string(index=False))


if __name__ == "__main__":
    build_queues()
