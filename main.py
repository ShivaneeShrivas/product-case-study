"""
main.py
--------
Runs the full pipeline end-to-end:
  1. Build labeled dataset (transcripts + 5-day post-call price direction)
  2. Extract Loughran-McDonald financial sentiment features
  3. Engineer SQL-based features (joins, aggregations, window functions)
  4. Train logistic regression model + evaluate on a time-aware holdout
"""

from src.build_dataset import build_labeled_dataset
from src.extract_sentiment import build_features
from src.sql_features import build_sql_features
from src.train_model import train_and_evaluate

if __name__ == "__main__":
    print("=" * 60)
    print("STEP 1: Building labeled dataset (transcripts + price direction)")
    print("=" * 60)
    build_labeled_dataset()

    print("\n" + "=" * 60)
    print("STEP 2: Extracting Loughran-McDonald sentiment features")
    print("=" * 60)
    build_features()

    print("\n" + "=" * 60)
    print("STEP 3: SQL feature engineering (joins, aggregations, window fns)")
    print("=" * 60)
    build_sql_features()

    print("\n" + "=" * 60)
    print("STEP 4: Training + evaluating logistic regression model")
    print("=" * 60)
    results = train_and_evaluate()

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"Test accuracy: {results['accuracy']:.1%}")
    print(f"Test AUC-ROC:  {results['auc']:.3f}")
    print(f"Baseline (majority class) accuracy: {results['baseline_accuracy']:.1%}")
