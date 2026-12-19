
from pathlib import Path

import numpy as np
import pandas as pd


DATA_FILE = Path("data/clean/tickets.csv")
OUTPUT_DIR = Path("outputs")


def describe_and_flag_outliers():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load closed tickets only
    tickets = pd.read_csv(DATA_FILE)

    closed = tickets[
        tickets["resolution_hours"].notna()
        & (tickets["resolution_hours"].astype(str).str.strip() != "")
    ].copy()

    values = pd.to_numeric(
        closed["resolution_hours"], errors="raise"
    ).astype(float)

    n = len(values)

    # Descriptive statistics
    descriptive_stats = {
        "n": n,
        "mean": values.mean(),
        "median": values.median(),
        "std_sample": values.std(ddof=1),
        "std_population": values.std(ddof=0),
        "skew": values.skew(),
        "q1": values.quantile(0.25),
        "q3": values.quantile(0.75),
    }

    descriptives = pd.DataFrame(
        list(descriptive_stats.items()),
        columns=["metric", "value"]
    )

    descriptives.to_csv(
        OUTPUT_DIR / "descriptives.csv", index=False
    )

    # Outlier detection
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    outlier_results = []

    # IQR method: count values above the upper fence
    for k in [1.0, 1.5, 3.0]:
        upper_fence = q3 + k * iqr
        count = int((values > upper_fence).sum())

        outlier_results.append({
            "method": "IQR",
            "parameter": k,
            "count": count
        })

    # Z-score method using population standard deviation
    population_std = values.std(ddof=0)
    z_scores = (values - values.mean()) / population_std

    z_count = int((z_scores.abs() > 3).sum())

    outlier_results.append({
        "method": "z-score",
        "parameter": 3,
        "count": z_count
    })

    outliers = pd.DataFrame(
        outlier_results,
        columns=["method", "parameter", "count"]
    )

    outliers.to_csv(
        OUTPUT_DIR / "outliers.csv", index=False
    )

    print(f"Closed tickets analysed: {n}")
    print("\nDescriptive statistics:")
    print(descriptives.to_string(index=False))

    print("\nOutlier counts:")
    print(outliers.to_string(index=False))


if __name__ == "__main__":
    describe_and_flag_outliers()
