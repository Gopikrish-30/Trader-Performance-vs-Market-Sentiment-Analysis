# Trader Performance vs Market Sentiment (Round-0 Assignment)

This project analyzes how Bitcoin market sentiment (Fear/Greed) relates to Hyperliquid trader behavior and performance.

## Project Structure

- `analysis/run_analysis.py`: End-to-end analysis pipeline
- `data/raw/`: Input datasets (downloaded from provided links)
- `data/processed/`: Cleaned and merged datasets
- `outputs/tables/`: Generated analytical tables
- `outputs/charts/`: Generated visualizations
- `report.md`: One-page summary with insights and strategy ideas

## Environment Setup

### 1) Create virtual environment

```bash
c:/python313/python.exe -m venv .venv
```

### 2) Install dependencies

```bash
./.venv/Scripts/python.exe -m pip install -r requirements.txt
```

### 3) Download datasets

```bash
mkdir -p data/raw
./.venv/Scripts/python.exe -m gdown 1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf -O data/raw/bitcoin_sentiment.csv
./.venv/Scripts/python.exe -m gdown 1IAfLZwu6rJzyWKgBToqwSmmVYU6VbjVs -O data/raw/hyperliquid_trades.csv
```

## Run Analysis

```bash
./.venv/Scripts/python.exe analysis/run_analysis.py
```

## What the Pipeline Produces

### Data preparation outputs

- `data/processed/daily_metrics.csv`
- `data/processed/daily_metrics_with_sentiment.csv`

### Required analysis tables

- `outputs/tables/data_quality_summary.csv`
- `outputs/tables/sentiment_comparison.csv`
- `outputs/tables/behavior_shift.csv`
- `outputs/tables/trader_segments.csv`
- `outputs/tables/segment_performance_summary.csv`

### Optional bonus table

- `outputs/tables/bonus_model_metrics.csv`

### Charts

- `outputs/charts/pnl_by_sentiment.png`
- `outputs/charts/winrate_by_sentiment.png`
- `outputs/charts/trader_segments.png`

## Notes on Methodology

- Sentiment was normalized into `Fear` vs `Greed` buckets (with `Extreme Fear` mapped to `Fear`).
- Timestamps were aligned at daily granularity using trade epoch timestamps.
- A leverage proxy was used because explicit leverage was not available in the trade export.
- Drawdown proxy was computed from cumulative daily PnL path by sentiment regime.

## Deliverable Checklist Coverage

- Data cleaning and alignment: completed
- Daily metrics creation: completed
- Fear vs Greed performance comparison: completed
- Behavior shift analysis: completed
- Trader segmentation (2-3 segments): completed
- At least 3 insights with charts/tables: completed (see `report.md`)
- 2 actionable strategy ideas: completed (see `report.md`)
- Bonus predictive model: completed
