
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRO_CITIES = [
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai"
]


def _closed_tickets(tickets):
    """Return tickets with valid resolution hours."""

    df = tickets.copy()

    df["resolution_hours"] = pd.to_numeric(
        df["resolution_hours"],
        errors="coerce"
    )

    return df[
        df["resolution_hours"].notna()
    ].copy()


def chart_city_bar(tickets):
    """
    Bar chart of mean resolution hours for four metro cities.
    Returns a Matplotlib Figure without saving it.
    """

    df = _closed_tickets(tickets)

    city_means = (
        df[df["city"].isin(METRO_CITIES)]
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(METRO_CITIES)
    )

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        city_means.index,
        city_means.values
    )

    ax.set_title(
        f"Mean resolution time by city: "
        f"{city_means.max():.1f} hours highest"
    )

    ax.set_xlabel("Metro city")
    ax.set_ylabel("Mean resolution time (hours)")
    ax.set_ylim(bottom=0)

    ax.bar_label(
        bars,
        fmt="%.1f",
        padding=3
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.4
    )

    fig.tight_layout()

    return fig


def chart_resolution_hist(tickets):
    """
    Histogram of closed-ticket resolution hours.
    Returns a Matplotlib Figure without saving it.
    """

    df = _closed_tickets(tickets)

    values = df["resolution_hours"]

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        values,
        bins=30,
        edgecolor="black"
    )

    ax.set_title(
        f"Resolution time distribution: "
        f"n={len(values):,}, median={values.median():.1f} hours"
    )

    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Number of tickets")

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.4
    )

    fig.tight_layout()

    return fig


def chart_corr_heatmap(features):
    """
    Correlation heatmap of numeric subscriber features.
    Returns a Matplotlib Figure without saving it.
    """

    numeric_features = features.select_dtypes(
        include=[np.number]
    )

    correlation = numeric_features.corr()

    if correlation.empty:
        raise ValueError(
            "No numeric columns available for correlation."
        )

    # Find the strongest off-diagonal correlation
    if correlation.shape[0] >= 2:
        upper_triangle = np.triu(
            np.ones(correlation.shape, dtype=bool),
            k=1
        )

        correlation_values = correlation.to_numpy()

        valid_values = np.abs(
            correlation_values[upper_triangle]
        )

        valid_values = valid_values[
            np.isfinite(valid_values)
        ]

        strongest_corr = (
            float(valid_values.max())
            if len(valid_values)
            else 0.0
        )
    else:
        strongest_corr = 0.0

    fig, ax = plt.subplots(
        figsize=(max(8, len(correlation.columns) * 0.8),
                 max(6, len(correlation.columns) * 0.7))
    )

    image = ax.imshow(
        correlation,
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(
        np.arange(len(correlation.columns))
    )

    ax.set_yticks(
        np.arange(len(correlation.index))
    )

    ax.set_xticklabels(
        correlation.columns,
        rotation=90
    )

    ax.set_yticklabels(
        correlation.index
    )

    ax.set_title(
        f"Subscriber feature correlations: "
        f"strongest absolute correlation={strongest_corr:.2f}"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Correlation coefficient"
    )

    fig.tight_layout()

    return fig
