# Airtel Care and Retention Desk
## Build and Evaluate a Churn Model and a Grounded Care Assistant

**E&ICT Academy, IIT Roorkee – Data Science and Artificial Intelligence Program**  
**Capstone Project**

## Project Overview

This project focuses on building an Airtel-style customer care and retention system using data science, machine learning, and a grounded care assistant.

The project uses synthetic subscriber, plan, monthly usage, support ticket, agent, and knowledge-base data. The objective is to analyse customer churn, evaluate retention-related patterns, and develop a care assistant that provides responses grounded in the available knowledge base.

## Environment Setup

- Python 3.12 or newer
- Install the required Python packages:

```bash
pip install -r requirements.txt
```

## Part A – Ingest, Validate and Clean

Part A focuses on ingesting support tickets, auditing subscriber data, validating records against a defined schema, and preparing clean datasets for subsequent analysis and modelling.

### Files Generated

The following cleaned datasets are generated:

- `data/clean/subscribers.csv`
- `data/clean/tickets.csv`
- `data/clean/monthly_usage.csv`

The following reports are generated under `outputs/`:

- `ingest_report.json`
- `audit_report.csv`
- `validation_report.csv`
- `rejected_rows.csv`
- `clean_log.json`
- `imputation_experiment.csv`

### How to Run – Part A

Run the following commands from the repository root, in this order:

```bash
python generate_data.py
python part_a_ingest.py
python part_a_clean.py
python schema_check.py
```

The cleaning process also performs the repeatability check by running the cleaning operation twice and comparing the SHA-256 hashes of the generated subscriber dataset.

### A-1. Audit Findings

Three findings that could significantly affect churn-model reliability are missing subscriber information, billing inconsistencies, and duplicate subscriber records. The audit identified 90 missing `tenure_months` values and 60 missing `monthly_charges_inr` values, which can affect the model's ability to learn meaningful relationships between customer tenure, charges, and churn. It also identified 90 billing-total mismatches, which could introduce misleading financial information into the analysis. In addition, the dataset contains 30 exact duplicate rows and 20 additional duplicate subscriber records, which could lead to repeated representation of certain subscribers and bias the model.

### A-2. Imputation Trade-off

For `monthly_charges_inr`, the plan-wise median imputation method was selected because monthly charges are closely related to the subscriber's plan. In the imputation experiment, the reference MAE values were ₹50.25 for plan-wise median, ₹187.15 for global median, and ₹194.38 for global mean. Choosing global median instead of plan-wise median would increase the average imputation error by approximately ₹136.90 per subscriber, while choosing global mean would increase it by approximately ₹144.13 per subscriber. Global median could be preferable when individual plan groups have very few observations or unreliable distributions, whereas plan-wise median is more suitable when different plans have substantially different charge levels.


