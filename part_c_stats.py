
from pathlib import Path
import json

import numpy as np
import pandas as pd


DATA_FILE = Path("data/clean/tickets.csv")
OUTPUT_DIR = Path("outputs")


def load_closed_tickets():
    """Load closed tickets and retain their original row order."""
    tickets = pd.read_csv(DATA_FILE)

    closed = tickets[
        tickets["resolution_hours"].notna()
        & (tickets["resolution_hours"].astype(str).str.strip() != "")
    ].copy()

    closed["resolution_hours"] = pd.to_numeric(
        closed["resolution_hours"], errors="raise"
    ).astype(float)

    return closed


def describe_and_flag_outliers(df):
    """Generate descriptive statistics and outlier counts."""

    values = df["resolution_hours"]

    # Descriptive statistics
    descriptive_stats = {
        "n": len(values),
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

    # IQR outlier detection
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    outlier_results = []

    for k in [1.0, 1.5, 3.0]:
        upper_fence = q3 + k * iqr

        outlier_results.append({
            "method": "IQR",
            "parameter": k,
            "count": int((values > upper_fence).sum())
        })

    # Z-score using population standard deviation
    population_std = values.std(ddof=0)
    z_scores = (values - values.mean()) / population_std

    outlier_results.append({
        "method": "z-score",
        "parameter": 3,
        "count": int((z_scores.abs() > 3).sum())
    })

    outliers = pd.DataFrame(
        outlier_results,
        columns=["method", "parameter", "count"]
    )

    outliers.to_csv(
        OUTPUT_DIR / "outliers.csv", index=False
    )

    print("\nDescriptive statistics:")
    print(descriptives.to_string(index=False))

    print("\nOutlier counts:")
    print(outliers.to_string(index=False))


def sampling_and_clt(df):
    """Compare three sampling methods and demonstrate the CLT."""

    values = df["resolution_hours"].to_numpy()

    population_mean = values.mean()

    # Population city proportions
    population_city_shares = df["city"].value_counts(normalize=True)

    # Draw the three samples
    samples = {
        "srs": df.sample(400, random_state=7),

        "stratified": df.groupby(
            "city", group_keys=False
        ).sample(frac=400 / len(df), random_state=7),

        "convenience": df.sort_values(
            ["city", "ticket_id"]
        ).head(400)
    }

    # Calculate sampling errors and city TVD
    sampling_results = []

    for method, sample in samples.items():

        sample_mean = sample["resolution_hours"].mean()
        mean_error = abs(sample_mean - population_mean)

        sample_city_shares = sample["city"].value_counts(
            normalize=True
        )

        all_cities = population_city_shares.index.union(
            sample_city_shares.index
        )

        city_tvd = 0.5 * (
            population_city_shares.reindex(
                all_cities, fill_value=0
            )
            - sample_city_shares.reindex(
                all_cities, fill_value=0
            )
        ).abs().sum()

        sampling_results.append({
            "method": method,
            "n": len(sample),
            "mean_error": mean_error,
            "city_tvd": city_tvd
        })

    sampling_df = pd.DataFrame(
        sampling_results,
        columns=["method", "n", "mean_error", "city_tvd"]
    )

    sampling_df.to_csv(
        OUTPUT_DIR / "sampling.csv", index=False
    )

    # Central Limit Theorem simulation
    rng = np.random.default_rng(42)

    sample_means = [
        rng.choice(values, size=50, replace=True).mean()
        for _ in range(500)
    ]

    empirical_sd = float(np.std(sample_means, ddof=1))
    population_std = float(np.std(values, ddof=0))
    theoretical_se = population_std / np.sqrt(50)

    clt_results = {
        "empirical_sd_of_means": empirical_sd,
        "theoretical_se": float(theoretical_se),
        "ratio": float(empirical_sd / theoretical_se),
        "skew_of_means": float(pd.Series(sample_means).skew()),
        "skew_of_population": float(pd.Series(values).skew())
    }

    with open(
        OUTPUT_DIR / "clt.json", "w", encoding="utf-8"
    ) as f:
        json.dump(clt_results, f, indent=4)

    print("\nSampling results:")
    print(sampling_df.to_string(index=False))

    print("\nCentral Limit Theorem results:")
    print(json.dumps(clt_results, indent=4))


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load the closed-ticket dataset once
    df = load_closed_tickets()

    print(f"Closed tickets analysed: {len(df)}")

    # Task 1
    describe_and_flag_outliers(df)

    # Task 2
    sampling_and_clt(df)


if __name__ == "__main__":
    main()
