
import json
import re


# Single source of truth: used by both build_prompt() and check().
CONTRACT = {
    "reasoning": {
        "type": "string",
        "description": "One sentence explaining the classification."
    },
    "customer_name": {
        "type": ["string", "null"],
        "description": "Customer's full name, or null if not stated."
    },
    "product": {
        "type": ["string", "null"],
        "description": "Relevant product or service, or null if not stated."
    },
    "issue_type": {
        "type": "string",
        "allowed": ["billing", "technical", "cancellation", "other"]
    },
    "urgency": {
        "type": "string",
        "allowed": ["urgent", "normal", "low"]
    },
    "refund_requested": {
        "type": "boolean",
        "description": "Whether the customer explicitly requests a refund."
    },
    "amount_inr": {
        "type": ["number", "null"],
        "description": "Amount in INR as a number, or null if not stated."
    }
}


def clean_for_prompt(text):
    """Remove exclamation marks and normalise whitespace."""
    return " ".join(str(text).replace("!", "").split())


def build_prompt(text, feedback=""):
    """Build the extraction prompt using the shared contract."""
    contract_text = json.dumps(CONTRACT, indent=2)

    sections = [
        "Write only valid JSON following this contract.",
        "Do not include Markdown fences or explanatory text.",
        "CONTRACT:",
        contract_text
    ]

    if feedback:
        sections.append(feedback.strip())

    # Keep this as the final line: mock_extract reads everything after it.
    sections.append(f"MESSAGE: {text}")

    return "\n".join(sections)


def parse(raw):
    """
    Strictly parse a JSON object.
    Markdown fences, prose, arrays and other JSON values are rejected.
    No response repair is attempted.
    """
    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc

    if not isinstance(result, dict):
        raise ValueError("The response must be a JSON object.")

    return result


def check(result):
    """Return all contract violations found in a parsed dictionary."""
    problems = []

    # Required keys and unexpected keys.
    expected_keys = set(CONTRACT)
    actual_keys = set(result)

    for key in sorted(expected_keys - actual_keys):
        problems.append(f"Missing required key: {key}")

    for key in sorted(actual_keys - expected_keys):
        problems.append(f"Unexpected key: {key}")

    # Check the fields that are present.
    for key, rule in CONTRACT.items():
        if key not in result:
            continue

        value = result[key]
        allowed_types = rule["type"]
        if not isinstance(allowed_types, list):
            allowed_types = [allowed_types]

        valid_type = False

        for expected_type in allowed_types:
            if expected_type == "string" and isinstance(value, str):
                valid_type = True
            elif expected_type == "boolean" and type(value) is bool:
                valid_type = True
            elif expected_type == "number" and (
                isinstance(value, (int, float)) and type(value) is not bool
            ):
                valid_type = True
            elif expected_type == "null" and value is None:
                valid_type = True

        if not valid_type:
            problems.append(
                f"Wrong type for '{key}': expected {allowed_types}, "
                f"received {type(value).__name__}."
            )
            continue

        # Check permitted values for enumerated fields.
        if "allowed" in rule and value not in rule["allowed"]:
            problems.append(
                f"Invalid value for '{key}': {value!r}. "
                f"Allowed values: {rule['allowed']}."
            )

        # A reasoning field must contain one non-empty sentence.
        if key == "reasoning" and isinstance(value, str):
            if not value.strip():
                problems.append("'reasoning' must not be empty.")
            else:
                endings = re.findall(r"[.!?](?=\s|$)", value.strip())
                if len(endings) != 1:
                    problems.append(
                        "'reasoning' must contain exactly one sentence."
                    )

    return problems
