
import json
from pathlib import Path

import pandas as pd

from contract import clean_for_prompt, build_prompt, parse, check
from mock_llm import mock_extract


ROOT = Path(__file__).resolve().parent
TICKETS_FILE = ROOT / "data" / "clean" / "tickets.csv"
OUTPUT_DIR = ROOT / "outputs"

SAMPLE_SIZE = 300

CATEGORY_MAP = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id, text, max_attempts):
    """
    Extract one ticket with validation and feedback-based retries.

    Returns:
        result: accepted dictionary, or None if rejected
        status: accepted or rejected
        attempts: number of model calls
        failure_reason: None, parse or validation
        prompt_chars: total characters across all prompts
    """
    feedback = ""
    prompt_chars = 0
    last_failure_reason = None

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)

        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            result = parse(raw)
        except ValueError as exc:
            last_failure_reason = "parse"
            feedback = (
                "Your previous response was invalid: "
                f"it could not be parsed as a JSON object. Details: {exc}"
            )
            continue

        problems = check(result)

        if problems:
            last_failure_reason = "validation"
            feedback = (
                "Your previous response was invalid: "
                + " ".join(problems)
            )
            continue

        return {
            "result": result,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": None,
            "prompt_chars": prompt_chars,
        }

    return {
        "result": None,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure_reason,
        "prompt_chars": prompt_chars,
    }


def load_sample():
    """Load and prepare the first 300 tickets in ticket_id order."""
    if not TICKETS_FILE.exists():
        raise FileNotFoundError(
            f"Required input file not found: {TICKETS_FILE}"
        )

    df = pd.read_csv(TICKETS_FILE)

    required = {"ticket_id", "category", "text"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"tickets.csv is missing required columns: {sorted(missing)}"
        )

    df = (
        df.sort_values("ticket_id", kind="stable")
        .head(SAMPLE_SIZE)
        .copy()
    )

    if len(df) != SAMPLE_SIZE:
        raise ValueError(
            f"Expected {SAMPLE_SIZE} tickets, found {len(df)}."
        )

    df["original_text"] = df["text"].fillna("").astype(str)
    df["clean_text"] = df["original_text"].apply(clean_for_prompt)

    return df.reset_index(drop=True)


def run_experiment(sample, max_attempts):
    """Run extraction on the complete sample for one retry limit."""
    rows = []
    total_calls = 0
    total_prompt_chars = 0

    for _, ticket in sample.iterrows():
        outcome = extract(
            ticket_id=ticket["ticket_id"],
            text=ticket["clean_text"],
            max_attempts=max_attempts,
        )

        total_calls += outcome["attempts"]
        total_prompt_chars += outcome["prompt_chars"]

        result = outcome["result"]

        rows.append({
            "ticket_id": ticket["ticket_id"],
            "status": outcome["status"],
            "attempts": outcome["attempts"],
            "failure_reason": outcome["failure_reason"],
            "issue_type": result["issue_type"] if result else "",
            "urgency": result["urgency"] if result else "",
            "category": ticket["category"],
        })

    results = pd.DataFrame(rows)

    accepted = int((results["status"] == "accepted").sum())
    rejected = int((results["status"] == "rejected").sum())

    summary = {
        "max_attempts": max_attempts,
        "accepted": accepted,
        "rejected": rejected,
        "mean_attempts": total_calls / len(sample),
        "prompt_chars": total_prompt_chars,
    }

    return results, summary


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sample = load_sample()

    # ---------------------------------------------------------
    # Prompt-cleaning measurement
    # ---------------------------------------------------------
    chars_before = int(sample["original_text"].str.len().sum())
    chars_after = int(sample["clean_text"].str.len().sum())

    reduction_pct = (
        (chars_before - chars_after) / chars_before * 100
        if chars_before else 0.0
    )

    write_json(
        OUTPUT_DIR / "prompt_cleaning.json",
        {
            "chars_before": chars_before,
            "chars_after": chars_after,
            "reduction_pct": round(reduction_pct, 2),
        },
    )

    # ---------------------------------------------------------
    # Retry trade-off experiment: 1, 2 and 3 attempts
    # ---------------------------------------------------------
    tradeoff_rows = []
    results_at_two_attempts = None

    for max_attempts in (1, 2, 3):
        results, summary = run_experiment(sample, max_attempts)
        tradeoff_rows.append(summary)

        if max_attempts == 2:
            results_at_two_attempts = results.copy()

    tradeoff = pd.DataFrame(tradeoff_rows)

    tradeoff.to_csv(
        OUTPUT_DIR / "extraction_tradeoff.csv",
        index=False,
        float_format="%.4f",
    )

    # ---------------------------------------------------------
    # Detailed results for max_attempts = 2
    # ---------------------------------------------------------
    output_columns = [
        "ticket_id",
        "status",
        "attempts",
        "failure_reason",
        "issue_type",
        "urgency",
    ]

    results_at_two_attempts[output_columns].to_csv(
        OUTPUT_DIR / "extraction_results.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # Extraction quality against ticket category
    # ---------------------------------------------------------
    accepted_rows = results_at_two_attempts[
        results_at_two_attempts["status"] == "accepted"
    ].copy()

    accepted_rows["expected_issue_type"] = (
        accepted_rows["category"].map(CATEGORY_MAP)
    )

    if accepted_rows["expected_issue_type"].isna().any():
        unknown = sorted(
            accepted_rows.loc[
                accepted_rows["expected_issue_type"].isna(),
                "category",
            ].unique()
        )
        raise ValueError(f"Unmapped ticket categories: {unknown}")

    agreement = (
        accepted_rows["issue_type"]
        == accepted_rows["expected_issue_type"]
    ).mean()

    write_json(
        OUTPUT_DIR / "extraction_quality.json",
        {
            "accepted": int(len(accepted_rows)),
            "issue_type_agreement": round(float(agreement), 4),
        },
    )

    # ---------------------------------------------------------
    # Console summary
    # ---------------------------------------------------------
    print("\nE1 extraction completed.")
    print("\nTrade-off:")
    print(tradeoff.to_string(index=False))

    print("\nPrompt cleaning:")
    print(json.dumps({
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": round(reduction_pct, 2),
    }, indent=2))

    print("\nExtraction quality:")
    print(json.dumps({
        "accepted": int(len(accepted_rows)),
        "issue_type_agreement": round(float(agreement), 4),
    }, indent=2))

    print(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
