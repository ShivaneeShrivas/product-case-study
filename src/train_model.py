"""
train_model.py
----------------
Trains a logistic regression model to predict post-earnings-call stock
direction (up/down over the following 5 trading days) from Loughran-McDonald
sentiment features engineered in the SQL feature-aggregation step.

Uses a time-aware train/test split (train on earlier calls, test on later
calls) rather than a random split, since random splits can leak
company-specific and market-regime information across the boundary and
inflate accuracy for financial time-series tasks.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report,
    confusion_matrix
)

INPUT_FILE = "data/earnings_calls_sql_features.csv"

FEATURES = [
    "lm_positive_ratio",
    "lm_negative_ratio",
    "lm_polarity",
    "lm_subjectivity",
    "word_count",
    "polarity_vs_company_avg",
    "prior_call_direction",
    "prior_lm_polarity",
]


def load_and_split():
    df = pd.read_csv(INPUT_FILE, parse_dates=["call_date"])

    # Drop rows without a prior-quarter reference (first call per company
    # has no LAG value) since those features are NaN by construction.
    df = df.dropna(subset=FEATURES + ["direction"]).reset_index(drop=True)

    # Time-aware split: earliest 75% of calls (by date) -> train,
    # most recent 25% -> test. This avoids look-ahead bias.
    df = df.sort_values("call_date").reset_index(drop=True)
    split_idx = int(len(df) * 0.75)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]

    print(f"Total usable calls (after dropping first-quarter-per-company): {len(df)}")
    print(f"Train: {len(train_df)}  |  Test: {len(test_df)}")
    print(f"Train date range: {train_df['call_date'].min().date()} -> "
          f"{train_df['call_date'].max().date()}")
    print(f"Test date range:  {test_df['call_date'].min().date()} -> "
          f"{test_df['call_date'].max().date()}")

    return train_df, test_df


def train_and_evaluate():
    train_df, test_df = load_and_split()

    X_train, y_train = train_df[FEATURES], train_df["direction"]
    X_test, y_test = test_df[FEATURES], test_df["direction"]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    # Baseline: always predict the majority class in the training set
    majority_class = y_train.mode()[0]
    baseline_acc = (y_test == majority_class).mean()

    print("\n--- Results (time-aware holdout test set) ---")
    print(f"Baseline accuracy (majority class): {baseline_acc:.3f}")
    print(f"Model accuracy:                     {acc:.3f}")
    print(f"Model AUC-ROC:                       {auc:.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=["Down/Flat", "Up"]))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nFeature coefficients (standardized):")
    for f, c in sorted(zip(FEATURES, model.coef_[0]), key=lambda x: -abs(x[1])):
        print(f"  {f:28s} {c:+.4f}")

    return {
        "accuracy": acc,
        "auc": auc,
        "baseline_accuracy": baseline_acc,
        "n_train": len(train_df),
        "n_test": len(test_df),
    }


if __name__ == "__main__":
    train_and_evaluate()
