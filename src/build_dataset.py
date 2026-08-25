"""
build_dataset.py
-----------------
Merges earnings-call transcripts (Seeking Alpha, S&P 100, 2020) with
daily adjusted-close stock prices to construct a post-call stock-direction
label for each earnings call.

Label definition:
    direction = 1  if Adj_Close on the (call_date + N trading days) >
                     Adj_Close on the trading day at/just before call_date
    direction = 0  otherwise

Data sources (both real, publicly available on GitHub):
    - Transcripts + partial price merge:
      cdubiel08/Earnings-Calls-NLP -> full_trans_sents_score_wstockprice.csv
    - Full daily OHLCV price history (S&P 100, 2015-2020):
      cdubiel08/Earnings-Calls-NLP -> combined_snp100_data2015to2020.csv
"""

import pandas as pd
import numpy as np

TRANSCRIPT_FILE = "data/transcripts_clean.csv"
PRICE_FILE = "data/prices_clean.csv"
OUTPUT_FILE = "data/earnings_calls_labeled.csv"

HORIZON_DAYS = 5  # trading days after the call to measure price direction


def load_data():
    transcripts = pd.read_csv(TRANSCRIPT_FILE, parse_dates=["call_date"])
    prices = pd.read_csv(PRICE_FILE, parse_dates=["Date"])
    return transcripts, prices


def get_price_on_or_before(prices_sym, target_date):
    """Return the most recent trading-day close at or before target_date."""
    valid = prices_sym[prices_sym["Date"] <= target_date]
    if valid.empty:
        return None
    return valid.sort_values("Date").iloc[-1]


def get_price_n_trading_days_after(prices_sym, target_date, n):
    """Return the close price N trading days after target_date."""
    valid = prices_sym[prices_sym["Date"] > target_date].sort_values("Date")
    if len(valid) < n:
        return None
    return valid.iloc[n - 1]


def build_labeled_dataset():
    transcripts, prices = load_data()
    rows = []

    for _, row in transcripts.iterrows():
        sym = row["Symbol"]
        call_date = row["call_date"]
        prices_sym = prices[prices["Symbol"] == sym]

        if prices_sym.empty:
            continue

        before = get_price_on_or_before(prices_sym, call_date)
        after = get_price_n_trading_days_after(prices_sym, call_date, HORIZON_DAYS)

        if before is None or after is None:
            continue

        pct_change = (after["Adj_Close"] - before["Adj_Close"]) / before["Adj_Close"]
        direction = int(pct_change > 0)

        rows.append({
            "Symbol": sym,
            "Name": row["Name"],
            "call_date": call_date,
            "transcript": row["transcript"],
            "transcript_prep_remarks": row.get("transcript_prep_remarks", np.nan),
            "price_before": before["Adj_Close"],
            "price_after": after["Adj_Close"],
            "pct_change_5d": pct_change,
            "direction": direction,
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Built labeled dataset: {df.shape[0]} calls with valid price labels")
    print(f"Class balance -> Up: {df['direction'].mean():.3f}  "
          f"Down/Flat: {1 - df['direction'].mean():.3f}")
    return df


if __name__ == "__main__":
    build_labeled_dataset()
