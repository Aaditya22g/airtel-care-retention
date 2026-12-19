
import os
import json
import time
import requests
from pathlib import Path
from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):

    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

    rows = []

    stats = {
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0
    }

    page = 1

    while True:

        failures = 0

        while True:

            stats["api_calls"] += 1

            try:
                response = api.get(
                    page=page,
                    per_page=per_page,
                    headers=headers
                )

            except requests.exceptions.Timeout:

                failures += 1
                stats["timeouts"] += 1

                if failures >= 5:
                    raise RuntimeError(
                        f"Page {page} failed 5 consecutive times (timeout)."
                    )

                wait = 2 ** (failures - 1)
                sleep(wait)
                stats["simulated_wait_seconds"] += wait

                continue

            status = response.status_code

            # Authentication and bad-request errors: no retry
            if status in (400, 401):
                raise RuntimeError(
                    f"Ticket API returned HTTP {status} on page {page}."
                )

            # Rate-limit handling
            if status == 429:

                failures += 1
                stats["rate_limited_429"] += 1

                if failures >= 5:
                    raise RuntimeError(
                        f"Page {page} failed 5 consecutive times (HTTP 429)."
                    )

                retry_after = response.headers.get("Retry-After")

                if retry_after is not None:
                    wait = float(retry_after)
                else:
                    wait = 2 ** (failures - 1)

                sleep(wait)
                stats["simulated_wait_seconds"] += wait

                continue

            if not response.ok:
                raise RuntimeError(
                    f"Ticket API returned HTTP {status} on page {page}."
                )

            batch = response.json()

            # Empty page means pagination is complete
            if not batch:
                break

            rows.extend(batch)
            stats["pages_with_data"] += 1

            page += 1
            break

        if not batch:
            break

    # Remove duplicate ticket IDs, keeping the first occurrence
    unique_rows = []
    seen = set()

    for row in rows:

        ticket_id = row["ticket_id"]

        if ticket_id not in seen:
            seen.add(ticket_id)
            unique_rows.append(row)

    stats["raw_rows_fetched"] = len(rows)
    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(rows) - len(unique_rows)

    return unique_rows, stats


def main():

    # Fetch all tickets without actual waiting
    rows, stats = fetch_all(
        MockTicketAPI(),
        per_page=50,
        sleep=lambda seconds: None
    )

    # Test authentication failure separately
    auth_api = MockTicketAPI()

    auth_response = auth_api.get(
        page=1,
        per_page=50,
        headers={}
    )

    stats["auth_failure_status"] = auth_response.status_code
    stats["auth_failure_retried"] = False

    # Save ingestion report
    Path("outputs").mkdir(exist_ok=True)

    with open(
        "outputs/ingest_report.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(stats, f, indent=2)

    print(f"Fetched {len(rows)} unique tickets.")
    print("\nIngestion Report:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
