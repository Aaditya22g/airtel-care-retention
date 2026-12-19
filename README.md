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

## Part B – Relational Layer and SQL Answers

### B-1. SQL Engine Comparison and UNION vs UNION ALL

The execution time comparison was performed for q07 and q08 using SQLite, pandas and DuckDB. Each query was executed 30 times, and the average, median and minimum execution times were recorded in `outputs/engine_comparison.csv`.

SQLite executes queries directly on the relational database and is suitable for structured queries and database operations. Pandas performs calculations in memory using DataFrames and is useful for data manipulation and independent validation. DuckDB is an analytical database engine designed for efficient analytical queries, including aggregations and window functions.

The execution times vary depending on the query, engine overhead and data-processing approach. The benchmark results provide a practical comparison of the three engines for the current dataset.

`UNION ALL` retains all rows, including duplicates, whereas `UNION` removes duplicate rows. Therefore, `UNION ALL` generally requires less processing because it does not perform duplicate elimination. In q05, a subscriber appearing in both the billing and router sets is counted twice by `UNION ALL`, but only once by `UNION`. `INTERSECT` identifies subscribers common to both sets, while `EXCEPT` identifies subscribers present in the billing set but absent from the router set.

### B-2. Database Constraint Tests

Five invalid insert operations were performed to verify that the database constraints were working correctly:

1. **Foreign key – Unknown plan:** An attempt was made to insert a subscriber with a `plan_id` that does not exist in the `plans` table. SQLite raised a foreign key constraint error, preventing subscribers from referencing non-existent plans.

2. **Primary key – Duplicate subscriber ID:** An attempt was made to insert a subscriber with an existing `subscriber_id`. SQLite raised a primary key constraint error, preventing duplicate subscriber records.

3. **Unique – Duplicate phone number:** An attempt was made to insert a subscriber with a phone number already assigned to another subscriber. SQLite raised a UNIQUE constraint error, preventing duplicate phone numbers.

4. **NOT NULL – Missing subscriber name:** An attempt was made to insert a subscriber without providing a name. SQLite raised a NOT NULL constraint error, preventing incomplete subscriber records.

5. **Foreign key – Unknown subscriber:** An attempt was made to insert a ticket associated with a `subscriber_id` that does not exist in the `subscribers` table. SQLite raised a foreign key constraint error, preventing tickets from referencing non-existent subscribers.

All five invalid insert operations were expected to raise `sqlite3.IntegrityError` exceptions. Each test was rolled back to ensure that the database remained unchanged.

A separate defaults test verified that when the corresponding values were omitted, SQLite automatically assigned `country = 'India'` and `support_calls_30d = 0`.

The results of the constraint tests and defaults verification are recorded in `outputs/constraint_tests.csv`.
