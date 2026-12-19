
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats


DATA_FILE = Path("data/clean/tickets.csv")
AGENTS_FILE = Path("data/agents.csv")
OUTPUT_DIR = Path("outputs")


# =========================================================
# COMMON DATA LOADING
# =========================================================

def load_closed_tickets():
    """Load tickets with valid resolution hours."""

    tickets = pd.read_csv(DATA_FILE)

    closed = tickets[
        tickets["resolution_hours"].notna()
        & (tickets["resolution_hours"].astype(str).str.strip() != "")
    ].copy()

    closed["resolution_hours"] = pd.to_numeric(
        closed["resolution_hours"],
        errors="raise"
    ).astype(float)

    return closed


# =========================================================
# TASK 1: DESCRIPTIVE STATISTICS AND OUTLIERS
# =========================================================

def describe_and_flag_outliers(df):

    values = df["resolution_hours"]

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
        OUTPUT_DIR / "descriptives.csv",
        index=False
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

    # Z-score outlier detection using population standard deviation
    population_std = values.std(ddof=0)

    z_scores = (
        values - values.mean()
    ) / population_std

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
        OUTPUT_DIR / "outliers.csv",
        index=False
    )

    print("\nDescriptive statistics:")
    print(descriptives.to_string(index=False))

    print("\nOutlier counts:")
    print(outliers.to_string(index=False))


# =========================================================
# TASK 2: SAMPLING AND CENTRAL LIMIT THEOREM
# =========================================================

def sampling_and_clt(df):

    values = df["resolution_hours"].to_numpy()

    population_mean = values.mean()

    population_city_shares = df["city"].value_counts(
        normalize=True
    )

    # Three sampling methods
    samples = {
        "srs": df.sample(
            400,
            random_state=7
        ),

        "stratified": df.groupby(
            "city",
            group_keys=False
        ).sample(
            frac=400 / len(df),
            random_state=7
        ),

        "convenience": df.sort_values(
            ["city", "ticket_id"]
        ).head(400)
    }

    sampling_results = []

    for method, sample in samples.items():

        sample_mean = sample["resolution_hours"].mean()

        mean_error = abs(
            sample_mean - population_mean
        )

        sample_city_shares = sample["city"].value_counts(
            normalize=True
        )

        all_cities = population_city_shares.index.union(
            sample_city_shares.index
        )

        city_tvd = 0.5 * (
            population_city_shares.reindex(
                all_cities,
                fill_value=0
            )
            - sample_city_shares.reindex(
                all_cities,
                fill_value=0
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
        OUTPUT_DIR / "sampling.csv",
        index=False
    )

    # CLT simulation: 500 samples of size 50
    rng = np.random.default_rng(42)

    sample_means = [
        rng.choice(
            values,
            size=50,
            replace=True
        ).mean()
        for _ in range(500)
    ]

    empirical_sd = float(
        np.std(sample_means, ddof=1)
    )

    population_std = float(
        np.std(values, ddof=0)
    )

    theoretical_se = population_std / np.sqrt(50)

    clt_results = {
        "empirical_sd_of_means": empirical_sd,
        "theoretical_se": float(theoretical_se),
        "ratio": float(empirical_sd / theoretical_se),
        "skew_of_means": float(
            pd.Series(sample_means).skew()
        ),
        "skew_of_population": float(
            pd.Series(values).skew()
        )
    }

    with open(
        OUTPUT_DIR / "clt.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(clt_results, f, indent=4)

    print("\nSampling results:")
    print(sampling_df.to_string(index=False))

    print("\nCentral Limit Theorem results:")
    print(json.dumps(clt_results, indent=4))


# =========================================================
# TASK 3: FIVE HYPOTHESIS TESTS
# =========================================================

def run_hypothesis_tests(df):

    alpha = 0.05

    results = []

    def add_result(
        test_id,
        description,
        statistic,
        degrees_of_freedom,
        p_value
    ):

        decision = (
            "reject_H0"
            if p_value < alpha
            else "fail_to_reject_H0"
        )

        results.append({
            "test_id": test_id,
            "description": description,
            "statistic": statistic,
            "df": degrees_of_freedom,
            "p_value": p_value,
            "decision": decision
        })

    # -----------------------------------------------------
    # T1: One-sample t-test
    # H0: Mean resolution time = 24 hours
    # H1: Mean resolution time != 24 hours
    # -----------------------------------------------------

    values = df["resolution_hours"].to_numpy(dtype=float)

    n = len(values)

    sample_mean = np.mean(values)
    sample_std = np.std(values, ddof=1)

    t_statistic = (
        (sample_mean - 24)
        / (sample_std / np.sqrt(n))
    )

    df_t1 = n - 1

    p_value = 2 * stats.t.sf(
        abs(t_statistic),
        df_t1
    )

    add_result(
        "T1",
        "One-sample t-test: mean resolution time equals 24 hours",
        float(t_statistic),
        int(df_t1),
        float(p_value)
    )

    # -----------------------------------------------------
    # T2: Independent two-sample t-test
    # Weekday versus weekend
    # H0: Weekday and weekend means are equal
    # -----------------------------------------------------

    tickets = df.copy()

    tickets["created_at"] = pd.to_datetime(
        tickets["created_at"],
        errors="raise"
    )

    weekday_mask = (
        tickets["created_at"].dt.dayofweek < 5
    )

    weekday = tickets.loc[
        weekday_mask,
        "resolution_hours"
    ].to_numpy(dtype=float)

    weekend = tickets.loc[
        ~weekday_mask,
        "resolution_hours"
    ].to_numpy(dtype=float)

    n1 = len(weekday)
    n2 = len(weekend)

    mean1 = np.mean(weekday)
    mean2 = np.mean(weekend)

    variance1 = np.var(weekday, ddof=1)
    variance2 = np.var(weekend, ddof=1)

    standard_error = np.sqrt(
        variance1 / n1 + variance2 / n2
    )

    t_statistic = (
        (mean1 - mean2) / standard_error
    )

    # Use the assignment-specified degrees of freedom
    df_t2 = n1 + n2 - 2

    p_value = 2 * stats.t.sf(
        abs(t_statistic),
        df_t2
    )

    add_result(
        "T2",
        "Two-sample t-test: weekday versus weekend mean resolution time",
        float(t_statistic),
        int(df_t2),
        float(p_value)
    )

    # -----------------------------------------------------
    # T3: Paired t-test
    # Difference = hours_before - hours_after
    # H0: Mean difference = 0
    # -----------------------------------------------------

    agents = pd.read_csv(AGENTS_FILE)

    hours_before = pd.to_numeric(
        agents["hours_before"],
        errors="raise"
    ).to_numpy(dtype=float)

    hours_after = pd.to_numeric(
        agents["hours_after"],
        errors="raise"
    ).to_numpy(dtype=float)

    differences = hours_before - hours_after

    n_pairs = len(differences)

    mean_difference = np.mean(differences)

    std_difference = np.std(
        differences,
        ddof=1
    )

    t_statistic = (
        mean_difference
        / (std_difference / np.sqrt(n_pairs))
    )

    df_t3 = n_pairs - 1

    p_value = 2 * stats.t.sf(
        abs(t_statistic),
        df_t3
    )

    add_result(
        "T3",
        "Paired t-test: agent resolution hours before versus after",
        float(t_statistic),
        int(df_t3),
        float(p_value)
    )

    # -----------------------------------------------------
    # T4: One-way ANOVA
    # H0: Four metro cities have equal mean resolution times
    # -----------------------------------------------------

    metro_cities = [
        "Bengaluru",
        "Delhi",
        "Hyderabad",
        "Mumbai"
    ]

    city_groups = [
        df.loc[
            df["city"] == city,
            "resolution_hours"
        ].to_numpy(dtype=float)
        for city in metro_cities
    ]

    f_statistic, p_value = stats.f_oneway(
        *city_groups
    )

    # Between-groups degrees of freedom
    df_t4 = len(metro_cities) - 1

    add_result(
        "T4",
        "One-way ANOVA: mean resolution time across four metro cities",
        float(f_statistic),
        int(df_t4),
        float(p_value)
    )

    # -----------------------------------------------------
    # T5: Chi-square test of independence
    # H0: Ticket channel mix is independent of city
    # -----------------------------------------------------

    metro_tickets = df[
        df["city"].isin(metro_cities)
    ]

    contingency_table = pd.crosstab(
        metro_tickets["city"],
        metro_tickets["channel"]
    )

    chi2_statistic, p_value, df_t5, expected = (
        stats.chi2_contingency(
            contingency_table,
            correction=False
        )
    )

    add_result(
        "T5",
        "Chi-square test: independence of ticket channel and metro city",
        float(chi2_statistic),
        int(df_t5),
        float(p_value)
    )

    # Save results
    hypothesis_tests = pd.DataFrame(
        results,
        columns=[
            "test_id",
            "description",
            "statistic",
            "df",
            "p_value",
            "decision"
        ]
    )

    hypothesis_tests.to_csv(
        OUTPUT_DIR / "hypothesis_tests.csv",
        index=False
    )

    print("\nHypothesis test results (alpha = 0.05):")
    print(hypothesis_tests.to_string(index=False))


# =========================================================
# TASK 4: CONFIDENCE INTERVALS
# =========================================================

def calculate_confidence_intervals(df):

    metro_cities = [
        "Bengaluru",
        "Delhi",
        "Hyderabad",
        "Mumbai"
    ]

    results = []

    for city in metro_cities:

        values = df.loc[
            df["city"] == city,
            "resolution_hours"
        ].to_numpy(dtype=float)

        n = len(values)

        mean = np.mean(values)

        sample_std = np.std(
            values,
            ddof=1
        )

        # Two-sided 95% t critical value
        critical_t = stats.t.ppf(
            0.975,
            df=n - 1
        )

        margin_of_error = (
            critical_t
            * sample_std
            / np.sqrt(n)
        )

        results.append({
            "city": city,
            "n": n,
            "mean": mean,
            "ci_low": mean - margin_of_error,
            "ci_high": mean + margin_of_error
        })

    confidence_intervals = pd.DataFrame(
        results,
        columns=[
            "city",
            "n",
            "mean",
            "ci_low",
            "ci_high"
        ]
    )

    confidence_intervals.to_csv(
        OUTPUT_DIR / "confidence_intervals.csv",
        index=False
    )

    print("\n95% Confidence Intervals:")
    print(confidence_intervals.to_string(index=False))


# =========================================================
# TASK 4: SIMULATED ERROR RATES
# =========================================================

def simulate_error_rates(df):

    # Preserve the original row order
    population = df["resolution_hours"].to_numpy(
        dtype=float
    )

    scenarios = [
        (24, 40),
        (28, 40),
        (24, 160),
        (28, 160)
    ]

    simulation_results = []

    for true_mean, sample_size in scenarios:

        # Shift population to the specified true mean
        shifted_population = (
            population
            + (true_mean - np.mean(population))
        )

        # A fresh generator for each scenario
        rng = np.random.default_rng(11)

        # Two-sided 5% critical t value
        critical_t = stats.t.ppf(
            0.975,
            df=sample_size - 1
        )

        rejected = 0

        for _ in range(2000):

            sample = rng.choice(
                shifted_population,
                size=sample_size,
                replace=True
            )

            sample_mean = np.mean(sample)

            sample_std = np.std(
                sample,
                ddof=1
            )

            standard_error = (
                sample_std / np.sqrt(sample_size)
            )

            t_statistic = (
                (sample_mean - 24)
                / standard_error
            )

            if abs(t_statistic) > critical_t:
                rejected += 1

        rejection_rate = rejected / 2000

        simulation_results.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": rejection_rate
        })

    error_rates = pd.DataFrame(
        simulation_results,
        columns=[
            "true_mean",
            "sample_size",
            "rejection_rate"
        ]
    )

    error_rates.to_csv(
        OUTPUT_DIR / "error_rates.csv",
        index=False
    )

    print("\nSimulated Error Rates:")
    print(error_rates.to_string(index=False))


# =========================================================
# MAIN
# =========================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_closed_tickets()

    print(f"Closed tickets analysed: {len(df)}")

    describe_and_flag_outliers(df)

    sampling_and_clt(df)

    run_hypothesis_tests(df)

    calculate_confidence_intervals(df)

    simulate_error_rates(df)


if __name__ == "__main__":
    main()
