# Trader Performance vs Market Sentiment: Summary

## Methodology

1. Loaded and profiled both datasets (`bitcoin_sentiment.csv`, `hyperliquid_trades.csv`).
2. Verified data quality (rows/cols, missing values, duplicates).
3. Converted timestamps to daily dates and merged by date.
4. Built account-day metrics:
   - daily PnL
   - win rate
   - average trade size
   - trade frequency
   - long/short ratio
   - leverage proxy (from trade notional vs starting notional)
5. Compared performance and behavior across Fear vs Greed sentiment regimes.
6. Segmented traders by leverage, activity frequency, and consistency.

## Data Quality

From `outputs/tables/data_quality_summary.csv`:

- Bitcoin sentiment: 2,644 rows, 4 columns, 0 missing cells, 0 duplicates
- Hyperliquid trades: 211,224 rows, 16 columns, 0 missing cells, 0 duplicates

## Key Findings (Evidence-Backed)

### 1) Aggregate performance was stronger on Fear days in this sample

From `outputs/tables/sentiment_comparison.csv`:

- Avg daily PnL: Fear = 209,372.66 vs Greed = 90,988.70
- Median daily PnL: Fear = 81,389.68 vs Greed = 20,925.51
- Avg win rate: Fear = 0.4159 vs Greed = 0.3690

Interpretation: traders in this dataset achieved better profitability and hit rate during Fear days than Greed days.

### 2) Behavior changed materially by sentiment regime

From `outputs/tables/behavior_shift.csv`:

- Avg trade frequency: Fear = 4,183.47 vs Greed = 1,168.95
- Long/short ratio: Fear = 0.97 vs Greed = 1.22
- Leverage proxy: Fear = 0.1115 vs Greed = 0.2270

Interpretation: on Greed days, traders were more long-biased and used higher risk intensity, but traded less often.

### 3) Segment-level differences show concentration of returns

From `outputs/tables/segment_performance_summary.csv`:

- Top segment by average total PnL: High Leverage + Frequent + Inconsistent (avg total PnL = 832,091.83; 3 traders)
- Next strong segments:
  - Low Leverage + Frequent + Inconsistent (496,535.57; 5 traders)
  - Low Leverage + Frequent + Consistent Winners (423,137.03; 6 traders)

Interpretation: high activity is a dominant trait among top-return segments, while consistency alone does not guarantee highest aggregate PnL.

## Actionable Strategy Ideas

1. On Greed days, cap risk intensity and reduce long crowding.
   - Rule of thumb: apply tighter position-size/leverage limits when sentiment is Greed to mitigate downside from overextended long bias.

2. On Fear days, allow higher trade activity but enforce quality filters.
   - Rule of thumb: permit more frequent entries during Fear regimes, but only for accounts with above-median historical win rate to avoid noisy overtrading.

## Bonus (Optional)

A lightweight classifier predicting profitable account-days using sentiment + behavior features achieved:

- ROC-AUC: 0.9583
- Precision: 1.0000
- Recall: 0.9167
- F1: 0.9565

(From `outputs/tables/bonus_model_metrics.csv`; small-sample caveat applies.)
