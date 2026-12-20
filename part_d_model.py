
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from imblearn.over_sampling import SMOTE


# ---------------------------------------------------------
# 1. Paths, constants and helper functions
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parent
INPUT_FILE = ROOT / "outputs" / "subscriber_features.csv"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]

CATEGORICAL_FEATURES = ["line", "contract"]
CANDIDATE_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "churned"

SCORING = {
    "f1": "f1",
    "roc_auc": "roc_auc",
    "accuracy": "accuracy",
}


def write_json(data, filename):
    """Write a JSON file with readable formatting."""
    path = OUTPUT_DIR / filename
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def make_pipeline(model):
    """Create the required imputation, scaling and model pipeline."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", model),
    ])


def sample_std(values):
    """Return sample standard deviation (ddof=1)."""
    return float(np.std(values, ddof=1))


def binary_numeric(series):
    """Convert a binary column to numeric values."""
    numeric = pd.to_numeric(series, errors="coerce")

    if numeric.notna().all():
        return numeric.astype(float)

    mapped = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({
            "yes": 1,
            "true": 1,
            "1": 1,
            "no": 0,
            "false": 0,
            "0": 0,
        })
    )

    return mapped.astype(float)


# ---------------------------------------------------------
# 2. Load data and prepare the clean feature set
# ---------------------------------------------------------

df = pd.read_csv(INPUT_FILE)

required_columns = CANDIDATE_FEATURES + [TARGET]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns in subscriber_features.csv: "
        f"{missing_columns}"
    )

# Empty ticket counts mean zero tickets.
df["tickets_90d"] = df["tickets_90d"].fillna(0)
df["high_priority_tickets"] = (
    df["high_priority_tickets"].fillna(0)
)

# Encode categorical columns before splitting.
X = pd.get_dummies(
    df[CANDIDATE_FEATURES],
    columns=CATEGORICAL_FEATURES,
    drop_first=True,
).astype(float)

y = df[TARGET].astype(int)

# Preserve original row order. Do not sort or shuffle the dataset.
subscriber_ids = df["subscriber_id"].copy()

# Fixed stratified train/test split.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y,
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)

print("Data preparation completed.")
print(f"Total rows: {len(df)}")
print(f"Training rows: {len(X_train)}")
print(f"Test rows: {len(X_test)}")


# ---------------------------------------------------------
# 3. Task 1 - Split and lazy baseline
# ---------------------------------------------------------

lazy_predictions = np.zeros(len(y_test), dtype=int)

baseline = {
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "train_churners": int(y_train.sum()),
    "test_churners": int(y_test.sum()),
    "lazy_accuracy": float(
        accuracy_score(y_test, lazy_predictions)
    ),
    "lazy_recall": float(
        recall_score(y_test, lazy_predictions, zero_division=0)
    ),
}

# SMOTE is applied only to the training rows after scaling.
baseline_imputer = SimpleImputer(strategy="median")
baseline_scaler = StandardScaler()

X_train_imputed = baseline_imputer.fit_transform(X_train)
X_test_imputed = baseline_imputer.transform(X_test)

X_train_scaled = baseline_scaler.fit_transform(X_train_imputed)
X_test_scaled = baseline_scaler.transform(X_test_imputed)

smote = SMOTE(random_state=RANDOM_STATE)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train_scaled,
    y_train,
)

baseline["smote_train_rows"] = int(len(y_train_smote))
baseline["smote_train_churners"] = int(y_train_smote.sum())

write_json(baseline, "split_and_baseline.json")


# ---------------------------------------------------------
# 4. Task 2 - Leakage scan
# ---------------------------------------------------------

leakage_features = NUMERIC_FEATURES.copy()

# Prepare the two leakage candidates.
leakage_data = df.copy()

leakage_data["retention_offer_declined"] = binary_numeric(
    leakage_data["retention_offer_declined"]
)

leakage_data["cancellation_reason_indicator"] = (
    leakage_data["cancellation_reason"]
    .fillna("")
    .astype(str)
    .str.strip()
    .ne("")
    .astype(int)
)

scan_features = NUMERIC_FEATURES + [
    "retention_offer_declined",
    "cancellation_reason_indicator",
]

leakage_rows = []

for feature in scan_features:
    values = pd.to_numeric(
        leakage_data[feature],
        errors="coerce",
    )

    # Fill missing values with the feature median.
    values = values.fillna(values.median())

    auc = roc_auc_score(y, values)
    direction_free_auc = max(auc, 1 - auc)

    leakage_rows.append({
        "feature": (
            "cancellation_reason"
            if feature == "cancellation_reason_indicator"
            else feature
        ),
        "single_feature_auc": float(direction_free_auc),
        "flagged": bool(direction_free_auc >= 0.90),
    })

leakage_scan = pd.DataFrame(leakage_rows)
leakage_scan.to_csv(
    OUTPUT_DIR / "leakage_scan.csv",
    index=False,
)


# Train logistic regression with clean features.
clean_lr = make_pipeline(
    LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    )
)

clean_lr.fit(X_train, y_train)
clean_probabilities = clean_lr.predict_proba(X_test)[:, 1]

clean_model_auc = roc_auc_score(
    y_test,
    clean_probabilities,
)

clean_coefficients = (
    clean_lr.named_steps["model"].coef_[0]
)

clean_abs_coefficients = np.abs(clean_coefficients)

clean_largest = float(clean_abs_coefficients.max())
clean_median_other = float(
    np.median(
        clean_abs_coefficients[
            clean_abs_coefficients != clean_largest
        ]
    )
) if np.any(clean_abs_coefficients != clean_largest) else 0.0


# Train logistic regression with the two leakage candidates.
X_with_leaks = X.copy()

X_with_leaks["retention_offer_declined"] = (
    leakage_data["retention_offer_declined"].values
)

X_with_leaks["cancellation_reason"] = (
    leakage_data["cancellation_reason_indicator"].values
)

X_leak_train, X_leak_test, y_leak_train, y_leak_test = (
    train_test_split(
        X_with_leaks,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )
)

leak_lr = make_pipeline(
    LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    )
)

leak_lr.fit(X_leak_train, y_leak_train)

leak_probabilities = leak_lr.predict_proba(
    X_leak_test
)[:, 1]

leak_model_auc = roc_auc_score(
    y_leak_test,
    leak_probabilities,
)

leak_coefficients = leak_lr.named_steps["model"].coef_[0]
leak_abs_coefficients = np.abs(leak_coefficients)

leak_largest = float(leak_abs_coefficients.max())

# Exclude the largest coefficient when calculating the median
# of the other coefficients.
largest_index = int(np.argmax(leak_abs_coefficients))
other_coefficients = np.delete(
    leak_abs_coefficients,
    largest_index,
)

leak_median_other = float(np.median(other_coefficients))

leakage_comparison = pd.DataFrame([
    {
        "variant": "clean",
        "test_auc": clean_model_auc,
        "largest_abs_coefficient": clean_largest,
        "median_abs_other_coefficients": clean_median_other,
    },
    {
        "variant": "with_leaks",
        "test_auc": leak_model_auc,
        "largest_abs_coefficient": leak_largest,
        "median_abs_other_coefficients": leak_median_other,
    },
])

leakage_comparison.to_csv(
    OUTPUT_DIR / "leakage_model_comparison.csv",
    index=False,
)


# ---------------------------------------------------------
# 5. Task 3 - Compare sixteen models using cross-validation
# ---------------------------------------------------------

models = {
    "lr": LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    ),

    "knn_k3": KNeighborsClassifier(n_neighbors=3),
    "knn_k5": KNeighborsClassifier(n_neighbors=5),
    "knn_k7": KNeighborsClassifier(n_neighbors=7),
    "knn_k9": KNeighborsClassifier(n_neighbors=9),
    "knn_k11": KNeighborsClassifier(n_neighbors=11),

    "knn_k7_manhattan": KNeighborsClassifier(
        n_neighbors=7,
        p=1,
    ),

    "dt_entropy": DecisionTreeClassifier(
        criterion="entropy",
        random_state=RANDOM_STATE,
    ),

    "dt_gini": DecisionTreeClassifier(
        criterion="gini",
        random_state=RANDOM_STATE,
    ),

    "dt_entropy_d4": DecisionTreeClassifier(
        criterion="entropy",
        max_depth=4,
        random_state=RANDOM_STATE,
    ),

    "rf_10": RandomForestClassifier(
        n_estimators=10,
        random_state=RANDOM_STATE,
    ),

    "rf_20": RandomForestClassifier(
        n_estimators=20,
        random_state=RANDOM_STATE,
    ),

    "rf_50": RandomForestClassifier(
        n_estimators=50,
        random_state=RANDOM_STATE,
    ),

    "rf_100": RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
    ),

    "gb_lr0.1": GradientBoostingClassifier(
        learning_rate=0.1,
        max_depth=3,
        n_estimators=100,
        random_state=RANDOM_STATE,
    ),

    "gb_lr0.5": GradientBoostingClassifier(
        learning_rate=0.5,
        max_depth=3,
        n_estimators=100,
        random_state=RANDOM_STATE,
    ),
}

model_results = []

for model_name, estimator in models.items():
    pipeline = make_pipeline(estimator)

    results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=SCORING,
        return_train_score=True,
        n_jobs=1,
    )

    auc_mean = float(np.mean(results["test_roc_auc"]))
    auc_std = sample_std(results["test_roc_auc"])

    model_results.append({
        "model": model_name,
        "cv_f1_mean": float(np.mean(results["test_f1"])),
        "cv_f1_std": sample_std(results["test_f1"]),
        "cv_auc_mean": auc_mean,
        "cv_auc_std": auc_std,
        "cv_auc_low": auc_mean - 2 * auc_std,
        "cv_auc_high": auc_mean + 2 * auc_std,
        "cv_accuracy_mean": float(
            np.mean(results["test_accuracy"])
        ),
        "train_accuracy_mean": float(
            np.mean(results["train_accuracy"])
        ),
        "fit_seconds_mean": float(
            np.mean(results["fit_time"])
        ),
    })

model_comparison = pd.DataFrame(model_results)

model_comparison.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False,
)


# ---------------------------------------------------------
# 6. Task 4 - Compare imbalance strategies
# ---------------------------------------------------------

imbalance_results = []

# Strategy A: No correction.
lr_none = make_pipeline(
    LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    )
)

lr_none.fit(X_train, y_train)

# Strategy B: Class-weighted logistic regression.
lr_balanced = make_pipeline(
    LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
)

lr_balanced.fit(X_train, y_train)


def evaluate_imbalance(strategy, predictions, probabilities):
    return {
        "strategy": strategy,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "f1": f1_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(
            y_test,
            probabilities,
        ),
    }


none_predictions = lr_none.predict(X_test)
none_probabilities = lr_none.predict_proba(X_test)[:, 1]

imbalance_results.append(
    evaluate_imbalance(
        "none",
        none_predictions,
        none_probabilities,
    )
)

balanced_predictions = lr_balanced.predict(X_test)
balanced_probabilities = lr_balanced.predict_proba(X_test)[:, 1]

imbalance_results.append(
    evaluate_imbalance(
        "class_weight_balanced",
        balanced_predictions,
        balanced_probabilities,
    )
)


# Strategy C: SMOTE on scaled training rows only.
smote_lr = LogisticRegression(
    max_iter=1000,
    random_state=RANDOM_STATE,
)

smote_lr.fit(X_train_smote, y_train_smote)

smote_predictions = smote_lr.predict(X_test_scaled)
smote_probabilities = smote_lr.predict_proba(X_test_scaled)[:, 1]

imbalance_results.append(
    evaluate_imbalance(
        "smote",
        smote_predictions,
        smote_probabilities,
    )
)

imbalance_comparison = pd.DataFrame(imbalance_results)

imbalance_comparison.to_csv(
    OUTPUT_DIR / "imbalance_comparison.csv",
    index=False,
)


# ---------------------------------------------------------
# 7. Task 5 - Threshold optimisation by net value
# ---------------------------------------------------------

# Use the plain logistic regression model.
threshold_probabilities = lr_none.predict_proba(X_test)[:, 1]

threshold_values = np.round(
    np.arange(0.10, 0.701, 0.05),
    2,
)

threshold_results = []

for threshold in threshold_values:
    predictions = (
        threshold_probabilities >= threshold
    ).astype(int)

    tp = int(((predictions == 1) & (y_test == 1)).sum())
    fp = int(((predictions == 1) & (y_test == 0)).sum())
    fn = int(((predictions == 0) & (y_test == 1)).sum())

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0,
    )

    net_value = (
        tp * 0.35 * 4800
        - (tp + fp) * 500
    )

    threshold_results.append({
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "net_value_inr": float(net_value),
    })

threshold_table = pd.DataFrame(threshold_results)

threshold_table.to_csv(
    OUTPUT_DIR / "threshold_table.csv",
    index=False,
)

# Threshold with the maximum net value.
net_best_index = threshold_table["net_value_inr"].idxmax()
net_best = threshold_table.loc[net_best_index]

# F1 maximum; choose the lower threshold in case of a tie.
f1_best = (
    threshold_table
    .sort_values(
        by=["f1", "threshold"],
        ascending=[False, True],
    )
    .iloc[0]
)

chosen_threshold = {
    "threshold": float(net_best["threshold"]),
    "net_value_inr": float(net_best["net_value_inr"]),
    "f1_optimal_threshold": float(f1_best["threshold"]),
    "net_value_at_f1_optimal_inr": float(
        f1_best["net_value_inr"]
    ),
}

write_json(chosen_threshold, "chosen_threshold.json")

# Recalculate the threshold economics with contact cost doubled.
threshold_table["net_value_cost_1000_inr"] = (
    threshold_table["tp"] * 0.35 * 4800
    - (threshold_table["tp"] + threshold_table["fp"]) * 1000
)

double_cost_best = threshold_table.loc[
    threshold_table["net_value_cost_1000_inr"].idxmax()
]

print("\nThreshold economics:")
print(
    f"Best threshold at INR 500 contact cost: "
    f"{net_best['threshold']:.2f}"
)
print(
    f"Best threshold at INR 1000 contact cost: "
    f"{double_cost_best['threshold']:.2f}"
)
print(
    f"Net value at doubled cost: "
    f"INR {double_cost_best['net_value_cost_1000_inr']:.2f}"
)


# ---------------------------------------------------------
# 8. Task 6 - Logistic regression coefficients
# ---------------------------------------------------------

lr_coefficients = pd.DataFrame({
    "feature": X.columns,
    "coefficient": (
        lr_none.named_steps["model"].coef_[0]
    ),
})

lr_coefficients.to_csv(
    OUTPUT_DIR / "lr_coefficients.csv",
    index=False,
)


# ---------------------------------------------------------
# 9. Task 7 - Out-of-fold churn scores for all subscribers
# ---------------------------------------------------------

oof_pipeline = make_pipeline(
    LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    )
)

oof_probabilities = cross_val_predict(
    oof_pipeline,
    X,
    y,
    cv=cv,
    method="predict_proba",
    n_jobs=1,
)[:, 1]

oof_auc = roc_auc_score(y, oof_probabilities)

T = float(chosen_threshold["threshold"])

risk_bands = np.where(
    oof_probabilities >= T,
    "High",
    np.where(
        oof_probabilities >= T / 2,
        "Medium",
        "Low",
    ),
)

churn_scores = pd.DataFrame({
    "subscriber_id": subscriber_ids.values,
    "churn_probability": np.round(
        oof_probabilities,
        4,
    ),
    "risk_band": risk_bands,
})

churn_scores.to_csv(
    OUTPUT_DIR / "churn_scores.csv",
    index=False,
)

rows_per_band = {}
churn_rate_per_band = {}

for band in ["High", "Medium", "Low"]:
    mask = risk_bands == band

    rows_per_band[band] = int(mask.sum())

    churn_rate_per_band[band] = (
        float(y.iloc[np.where(mask)[0]].mean())
        if mask.sum() > 0
        else 0.0
    )

summary = {
    "oof_roc_auc": float(oof_auc),
    "threshold": T,
    "rows_per_band": rows_per_band,
    "churn_rate_per_band": churn_rate_per_band,
}

write_json(summary, "churn_scores_summary.json")


# ---------------------------------------------------------
# 10. Final summary
# ---------------------------------------------------------

print("\nPART D COMPLETED")
print("------------------------------")
print("Split and baseline:")
print(json.dumps(baseline, indent=4))

print("\nLeakage scan:")
print(leakage_scan.to_string(index=False))

print("\nLeakage model comparison:")
print(leakage_comparison.to_string(index=False))

print("\nModel comparison:")
print(
    model_comparison[
        ["model", "cv_f1_mean", "cv_auc_mean", "train_accuracy_mean"]
    ].to_string(index=False)
)

print("\nImbalance comparison:")
print(imbalance_comparison.to_string(index=False))

print("\nChosen threshold:")
print(json.dumps(chosen_threshold, indent=4))

print("\nOut-of-fold churn score summary:")
print(json.dumps(summary, indent=4))

print("\nAll Part D output files have been generated.")
