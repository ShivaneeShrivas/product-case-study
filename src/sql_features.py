"""
sql_features.py
----------------
Loads the sentiment-scored transcripts into SQLite and builds additional
features using SQL joins, aggregations, and window functions:

  - company_avg_polarity : each company's historical average sentiment
                            polarity (join + aggregation)
  - polarity_vs_company_avg : how this call's polarity deviates from the
                               company's own baseline (signal: tone SURPRISE
                               often matters more than absolute tone)
  - prior_call_direction : the company's previous quarter's stock direction,
                            pulled via a SQL window function (LAG)

This mirrors the "SQL models with joins, aggregations, window functions"
step described in the project write-up.
"""

import sqlite3
import pandas as pd

INPUT_FILE = "data/earnings_calls_features.csv"
OUTPUT_FILE = "data/earnings_calls_sql_features.csv"
DB_FILE = "data/earnings_calls.db"

SQL_QUERY = """
WITH company_avg AS (
    SELECT
        Symbol,
        AVG(lm_polarity) AS company_avg_polarity
    FROM calls
    GROUP BY Symbol
),
windowed AS (
    SELECT
        Symbol,
        call_date,
        direction,
        LAG(direction) OVER (
            PARTITION BY Symbol ORDER BY call_date
        ) AS prior_call_direction,
        LAG(lm_polarity) OVER (
            PARTITION BY Symbol ORDER BY call_date
        ) AS prior_lm_polarity
    FROM calls
)
SELECT
    c.Symbol,
    c.Name,
    c.call_date,
    c.transcript,
    c.word_count,
    c.lm_positive,
    c.lm_negative,
    c.lm_polarity,
    c.lm_subjectivity,
    c.lm_positive_ratio,
    c.lm_negative_ratio,
    ca.company_avg_polarity,
    (c.lm_polarity - ca.company_avg_polarity) AS polarity_vs_company_avg,
    w.prior_call_direction,
    w.prior_lm_polarity,
    c.pct_change_5d,
    c.direction
FROM calls c
JOIN company_avg ca
    ON c.Symbol = ca.Symbol
JOIN windowed w
    ON c.Symbol = w.Symbol AND c.call_date = w.call_date
ORDER BY c.Symbol, c.call_date;
"""


def build_sql_features():
    df = pd.read_csv(INPUT_FILE, parse_dates=["call_date"])

    # Data-quality fix: source scrape contains one exact duplicate row
    # (LLY, 2020-10-27) which would double-count a single earnings call.
    before = df.shape[0]
    df = df.drop_duplicates(subset=["Symbol", "call_date"], keep="first")
    print(f"Deduplicated {before - df.shape[0]} duplicate call row(s)")

    conn = sqlite3.connect(DB_FILE)
    df.to_sql("calls", conn, if_exists="replace", index=False)

    result = pd.read_sql_query(SQL_QUERY, conn, parse_dates=["call_date"])
    conn.close()

    result.to_csv(OUTPUT_FILE, index=False)
    print(f"SQL feature engineering complete: {result.shape[0]} rows, "
          f"{result.shape[1]} columns")
    print(result[["Symbol", "call_date", "lm_polarity",
                   "polarity_vs_company_avg", "prior_call_direction",
                   "direction"]].head(8))
    return result


if __name__ == "__main__":
    build_sql_features()
