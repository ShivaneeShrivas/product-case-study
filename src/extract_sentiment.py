"""
extract_sentiment.py
---------------------
Extracts Loughran-McDonald financial-sentiment features from each
earnings-call transcript. LM is the standard finance-domain sentiment
dictionary (built for 10-K/10-Q filings and earnings calls), used here
via the pysentiment2 package's bundled word lists.
"""

import pandas as pd
import pysentiment2 as ps
import re

INPUT_FILE = "data/earnings_calls_labeled.csv"
OUTPUT_FILE = "data/earnings_calls_features.csv"

lm = ps.LM()


def clean_text(text):
    text = re.sub(r"\s+", " ", str(text))
    return text.strip()


def lm_sentiment_features(text):
    tokens = lm.tokenize(text)
    score = lm.get_score(tokens)
    # pysentiment2's get_score returns a dict with Positive, Negative,
    # Polarity, and Subjectivity counts/scores based on LM word lists.
    return {
        "lm_positive": score["Positive"],
        "lm_negative": score["Negative"],
        "lm_polarity": score["Polarity"],
        "lm_subjectivity": score["Subjectivity"],
    }


def build_features():
    df = pd.read_csv(INPUT_FILE, parse_dates=["call_date"])
    df["transcript"] = df["transcript"].apply(clean_text)
    df["word_count"] = df["transcript"].str.split().apply(len)

    feat_rows = df["transcript"].apply(lm_sentiment_features).apply(pd.Series)
    df = pd.concat([df, feat_rows], axis=1)

    # Normalize LM counts by transcript length (longer calls -> more raw hits)
    df["lm_positive_ratio"] = df["lm_positive"] / df["word_count"]
    df["lm_negative_ratio"] = df["lm_negative"] / df["word_count"]

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Extracted sentiment features for {df.shape[0]} transcripts")
    print(df[["Symbol", "call_date", "lm_positive", "lm_negative",
              "lm_polarity", "direction"]].head())
    return df


if __name__ == "__main__":
    build_features()
