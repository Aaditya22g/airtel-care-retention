
import pandas as pd
from pathlib import Path


# Schema copied from the project brief
SCHEMA = {
    "subscriber_id": {
        "type": "str",
        "required": True
    },
    "plan_id": {
        "type": "str",
        "required": True,
        "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]
    },
    "contract": {
        "type": "str",
        "required": True,
        "allowed": ["month-to-month", "one-year", "two-year"]
    },
    "tenure_months": {
        "type": "int",
        "required": True,
        "min": 1,
        "max": 72
    },
    "monthly_charges_inr": {
        "type": "float",
        "required": True,
        "min": 1,
        "max": 3000
    },
    "support_calls_30d": {
        "type": "int",
        "required": True,
        "min": 0,
        "max": 20
    },
    "autopay": {
        "type": "str",
        "required": True,
        "allowed": ["Yes", "No"]
    }
}


def safe_int(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def safe_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def validate_record(record, schema):
    """
    Return a list of (field, rule) violations for one record.
    Does not modify or normalise the record.
    """
    violations = []

    for field, rules in schema.items():

        value = str(record.get(field, "")).strip()

        # Missing values: stop further checks for this field
        if value in ("", "NA", "null", "None"):
            if rules.get("required", False):
                violations.append((field, "required"))
            continue

        data_type = rules["type"]

        # Type validation
        if data_type == "int":
            converted = safe_int(value)
        elif data_type == "float":
            converted = safe_float(value)
        else:
            converted = value

        if converted is None:
            violations.append((field, "type"))
            continue

        # Minimum validation
        if "min" in rules and converted < rules["min"]:
            violations.append((field, "min"))

        # Maximum validation
        if "max" in rules and converted > rules["max"]:
            violations.append((field, "max"))

        # Allowed-value validation
        if "allowed" in rules and value not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations


def validate_dataset(df, stage):
    """
    Validate all records and return report rows.
    """
    violation_counts = {}
    rows_with_violations = 0

    for _, record in df.iterrows():
        violations = validate_record(record, SCHEMA)

        if violations:
            rows_with_violations += 1

        for field, rule in violations:
            key = (field, rule)
            violation_counts[key] = violation_counts.get(key, 0) + 1

    report_rows = []

    # Field-rule violation counts
    for (field, rule), count in sorted(violation_counts.items()):
        report_rows.append({
            "stage": stage,
            "field": field,
            "rule": rule,
            "violations": count
        })

    # Total records with at least one violation
    report_rows.append({
        "stage": stage,
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": rows_with_violations
    })

    return report_rows


def main():

    # Read raw subscriber data, retaining missing-value placeholders
    raw_df = pd.read_csv(
        "data/raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    report_rows = validate_dataset(raw_df, "raw")

    # Include clean-stage validation when the cleaned file exists
    clean_path = Path("data/clean/subscribers.csv")

    if clean_path.exists():
        clean_df = pd.read_csv(
            clean_path,
            dtype=str,
            keep_default_na=False
        )

        report_rows.extend(validate_dataset(clean_df, "clean"))
    else:
        print(
            "Clean subscriber file not found. "
            "Clean-stage validation will be added after cleaning."
        )

    report_df = pd.DataFrame(
        report_rows,
        columns=["stage", "field", "rule", "violations"]
    )

    Path("outputs").mkdir(exist_ok=True)
    report_df.to_csv(
        "outputs/validation_report.csv",
        index=False
    )

    print("\nSchema Validation Report:")
    print(report_df.to_string(index=False))


if __name__ == "__main__":
    main()
