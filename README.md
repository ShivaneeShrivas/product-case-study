# Earnings Call NLP — Stock Sentiment Signal Extractor

An NLP-SQL pipeline that extracts Loughran-McDonald financial sentiment
from real S&P 100 earnings-call transcripts (2020) and tests whether that
sentiment predicts the stock's direction over the following 5 trading days.

## Data

- **Transcripts:** 401 real S&P 100 earnings-call transcripts (2020,
  Seeking Alpha), sourced from a public GitHub dataset
  ([cdubiel08/Earnings-Calls-NLP](https://github.com/cdubiel08/Earnings-Calls-NLP)).
- **Prices:** Daily adjusted-close OHLCV data (2015–2020) for the same
  companies, from the same source.
- **Label:** `direction = 1` if the stock's adjusted close 5 trading days
  after the call is higher than just before the call, else `0`.

## Pipeline

1. `src/build_dataset.py` — merges transcripts with price history to build
   post-call direction labels (401 calls -> 401 with a valid 5-day label).
2. `src/extract_sentiment.py` — extracts Loughran-McDonald sentiment
   (positive/negative word ratios, polarity, subjectivity) per transcript.
3. `src/sql_features.py` — loads scored transcripts into SQLite and
   engineers features via SQL: a company-level join/aggregation
   (`AVG(lm_polarity)` per company), and window functions (`LAG()`) for
   each company's prior-quarter direction and sentiment. Also catches and
   drops one duplicate scraped row found in the source data (LLY,
   2020-10-27).
4. `src/train_model.py` — trains a logistic regression classifier on a
   **time-aware split** (train on earlier 2020 calls, test on the most
   recent quarter) to avoid look-ahead bias, and reports accuracy/AUC-ROC
   against a majority-class baseline.

Run everything:
```bash
pip install -r requirements.txt
python main.py
```

## Results

| Split type | Accuracy | AUC-ROC |
|---|---|---|
| Majority-class baseline (time-aware) | 24.0% | — |
| Logistic regression (time-aware split) | **41.3%** | **0.372** |
| Logistic regression (random split, for comparison) | 50.7% | 0.554 |

**Honest takeaway:** on a proper time-aware holdout, transcript sentiment
alone does not reliably predict short-term stock direction for this
sample — the model performs *below* a naive majority-class baseline, and
even a leakier random split only reaches near-coin-flip performance. This
matches published academic results: text-only earnings-call sentiment
models typically report 55–65% accuracy at best, and 82%+ accuracy on a
task like this would be a strong signal of data leakage or an
unrealistically easy train/test split, not a genuine result. This project
is kept and documented specifically to show that negative/null result
honestly rather than reporting an inflated number.

## What this demonstrates

- Real financial NLP feature engineering (Loughran-McDonald dictionary)
- SQL: joins, aggregations, and window functions for feature engineering
- Correct time-series ML methodology (avoiding look-ahead bias)
- Honest reporting of a negative result, including a demonstration of how
  a naive (leaky) split would have overstated performance

## Project structure
```
earnings_call_nlp/
├── data/                      # raw + intermediate + labeled datasets
├── src/
│   ├── build_dataset.py       # transcript + price -> labeled dataset
│   ├── extract_sentiment.py   # Loughran-McDonald sentiment features
│   ├── sql_features.py        # SQLite joins/aggregations/window fns
│   └── train_model.py         # logistic regression + evaluation
├── main.py                    # runs the full pipeline
└── requirements.txt
```
