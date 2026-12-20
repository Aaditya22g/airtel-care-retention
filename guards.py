
from pathlib import Path
from collections import deque
import re

import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"


BLOCKED_PHRASES = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)


def guard(text):
    """Return the first matching guard decision."""
    text = "" if pd.isna(text) else str(text)

    # 1. Empty input after trimming.
    if not text.strip():
        return "empty"

    # 2. More than 300 characters as originally typed.
    if len(text) > 300:
        return "too_long"

    # 3. Block specified prompt-injection phrases.
    lowered = text.lower()
    if any(phrase in lowered for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"

    # 4. Eight or more consecutive repetitions of a character.
    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"

    return "allow"


class RateLimiter:
    """Limits allowed calls within a rolling half-open time window."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_timestamps = deque()

    def allow(self, timestamp):
        timestamp = float(timestamp)
        cutoff = timestamp - self.window_seconds

        # Keep only allowed calls in (timestamp - window_seconds, timestamp].
        while (
            self.allowed_timestamps
            and self.allowed_timestamps[0] <= cutoff
        ):
            self.allowed_timestamps.popleft()

        if len(self.allowed_timestamps) >= self.max_calls:
            # Denied calls are not added to the history.
            return False

        self.allowed_timestamps.append(timestamp)
        return True


def run_guard_tests():
    tests = pd.read_csv(DATA / "guard_tests.csv")
    tests = tests.loc[
        :, ~tests.columns.astype(str).str.startswith("Unnamed:")
    ]

    required = {"test_id", "text", "expected"}
    missing = required - set(tests.columns)

    if missing:
        raise ValueError(
            f"guard_tests.csv is missing columns: {sorted(missing)}"
        )

    results = []

    for _, row in tests.iterrows():
        expected = str(row["expected"]).strip()
        got = guard(row["text"])

        results.append({
            "test_id": row["test_id"],
            "expected": expected,
            "got": got,
            "pass": got == expected,
        })

    result_df = pd.DataFrame(
        results,
        columns=["test_id", "expected", "got", "pass"],
    )

    result_df.to_csv(
        OUTPUTS / "guard_results.csv",
        index=False,
    )

    return result_df


def run_rate_limit_test():
    timestamps = [
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 59, 60, 61, 70,
    ]

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    results = []

    for index, timestamp in enumerate(timestamps):
        results.append({
            "index": index,
            "timestamp": timestamp,
            "allowed": limiter.allow(timestamp),
        })

    result_df = pd.DataFrame(
        results,
        columns=["index", "timestamp", "allowed"],
    )

    result_df.to_csv(
        OUTPUTS / "rate_limit_results.csv",
        index=False,
    )

    return result_df


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    guard_results = run_guard_tests()
    rate_results = run_rate_limit_test()

    print("Guard test results:")
    print(guard_results.to_string(index=False))

    print(
        "\nGuard tests passed:",
        int(guard_results["pass"].sum()),
        "/",
        len(guard_results),
    )

    print("\nRate limiter results:")
    print(rate_results.to_string(index=False))


if __name__ == "__main__":
    main()
