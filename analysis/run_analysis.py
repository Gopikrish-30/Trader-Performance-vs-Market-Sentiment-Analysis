from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
TABLES_DIR = ROOT / "outputs" / "tables"
CHARTS_DIR = ROOT / "outputs" / "charts"


@dataclass
class DataQualityStats:
    rows: int
    columns: int
    missing_cells: int
    duplicate_rows: int


def ensure_dirs() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    sentiment = pd.read_csv(RAW_DIR / "bitcoin_sentiment.csv")
    trades = pd.read_csv(RAW_DIR / "hyperliquid_trades.csv")
    return sentiment, trades


def data_quality(df: pd.DataFrame) -> DataQualityStats:
    return DataQualityStats(
        rows=len(df),
        columns=df.shape[1],
        missing_cells=int(df.isna().sum().sum()),
        duplicate_rows=int(df.duplicated().sum()),
    )


def standardize_sentiment(sentiment: pd.DataFrame) -> pd.DataFrame:
    out = sentiment.copy()
    out.columns = [c.strip().lower().replace(" ", "_") for c in out.columns]
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.date
    out["classification"] = out["classification"].fillna("Unknown").str.strip()
    out["classification_simple"] = np.where(
        out["classification"].str.contains("Fear", case=False, na=False),
        "Fear",
        np.where(
            out["classification"].str.contains("Greed", case=False, na=False),
            "Greed",
            "Neutral",
        ),
    )
    out = out.dropna(subset=["date"])
    return out[["date", "value", "classification", "classification_simple"]]


def standardize_trades(trades: pd.DataFrame) -> pd.DataFrame:
    out = trades.copy()
    out.columns = [
        c.strip().lower().replace(" ", "_").replace("/", "_") for c in out.columns
    ]

    out["timestamp"] = pd.to_numeric(out["timestamp"], errors="coerce")
    out["timestamp_dt"] = pd.to_datetime(out["timestamp"], unit="ms", errors="coerce")
    out["date"] = out["timestamp_dt"].dt.date

    numeric_cols = [
        "execution_price",
        "size_tokens",
        "size_usd",
        "start_position",
        "closed_pnl",
        "fee",
    ]
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out["side"] = out["side"].str.upper().str.strip()
    out["is_long"] = (out["side"] == "BUY").astype(int)
    out["is_short"] = (out["side"] == "SELL").astype(int)

    # Leverage is not explicitly provided in this file. Use notional over starting
    # position notional as a conservative leverage proxy where possible.
    start_notional = out["start_position"].abs() * out["execution_price"].abs()
    safe_notional = start_notional.where(start_notional >= 100.0, np.nan)
    out["leverage_proxy"] = (out["size_usd"].abs() / safe_notional).replace([np.inf, -np.inf], np.nan)
    if out["leverage_proxy"].notna().any():
        upper = out["leverage_proxy"].quantile(0.99)
        out["leverage_proxy"] = out["leverage_proxy"].clip(upper=upper)

    out = out.dropna(subset=["account", "date", "size_usd"])
    return out


def build_daily_metrics(trades: pd.DataFrame) -> pd.DataFrame:
    grouped = trades.groupby(["date", "account"], as_index=False)

    daily = grouped.agg(
        daily_pnl=("closed_pnl", "sum"),
        trades_per_day=("trade_id", "count"),
        avg_trade_size_usd=("size_usd", "mean"),
        median_trade_size_usd=("size_usd", "median"),
        avg_fee=("fee", "mean"),
        long_trades=("is_long", "sum"),
        short_trades=("is_short", "sum"),
        avg_leverage_proxy=("leverage_proxy", "mean"),
    )

    win_rate = (
        trades.assign(win=(trades["closed_pnl"] > 0).astype(int))
        .groupby(["date", "account"], as_index=False)["win"]
        .mean()
        .rename(columns={"win": "win_rate"})
    )

    daily = daily.merge(win_rate, on=["date", "account"], how="left")
    daily["long_short_ratio"] = daily["long_trades"] / daily["short_trades"].replace(0, np.nan)

    return daily


def merge_with_sentiment(daily_metrics: pd.DataFrame, sentiment: pd.DataFrame) -> pd.DataFrame:
    merged = daily_metrics.merge(
        sentiment[["date", "classification", "classification_simple", "value"]],
        on="date",
        how="left",
    )
    merged["classification_simple"] = merged["classification_simple"].fillna("Unknown")
    return merged


def drawdown_proxy(series: pd.Series) -> float:
    cumulative = series.fillna(0).cumsum()
    rolling_peak = cumulative.cummax()
    dd = cumulative - rolling_peak
    return float(dd.min())


def sentiment_comparison(merged: pd.DataFrame) -> pd.DataFrame:
    base = merged[merged["classification_simple"].isin(["Fear", "Greed"])].copy()

    summary = (
        base.groupby("classification_simple", as_index=False)
        .agg(
            avg_daily_pnl=("daily_pnl", "mean"),
            median_daily_pnl=("daily_pnl", "median"),
            avg_win_rate=("win_rate", "mean"),
            avg_trades_per_day=("trades_per_day", "mean"),
            avg_trade_size_usd=("avg_trade_size_usd", "mean"),
            avg_leverage_proxy=("avg_leverage_proxy", "mean"),
        )
        .sort_values("classification_simple")
    )

    dd = (
        base.groupby("classification_simple")
        .apply(lambda x: drawdown_proxy(x.sort_values("date")["daily_pnl"]))
        .reset_index(name="drawdown_proxy")
    )

    return summary.merge(dd, on="classification_simple", how="left")


def segment_traders(merged: pd.DataFrame) -> pd.DataFrame:
    trader_summary = (
        merged.groupby("account", as_index=False)
        .agg(
            total_pnl=("daily_pnl", "sum"),
            avg_win_rate=("win_rate", "mean"),
            avg_trades_per_day=("trades_per_day", "mean"),
            avg_leverage_proxy=("avg_leverage_proxy", "mean"),
            avg_trade_size_usd=("avg_trade_size_usd", "mean"),
            active_days=("date", "nunique"),
        )
        .fillna(0)
    )

    trader_summary["leverage_segment"] = np.where(
        trader_summary["avg_leverage_proxy"] >= trader_summary["avg_leverage_proxy"].median(),
        "High Leverage",
        "Low Leverage",
    )

    trader_summary["frequency_segment"] = np.where(
        trader_summary["avg_trades_per_day"] >= trader_summary["avg_trades_per_day"].median(),
        "Frequent",
        "Infrequent",
    )

    trader_summary["consistency_segment"] = np.where(
        trader_summary["avg_win_rate"] >= trader_summary["avg_win_rate"].median(),
        "Consistent Winners",
        "Inconsistent",
    )

    return trader_summary


def behavior_shift_table(merged: pd.DataFrame) -> pd.DataFrame:
    base = merged[merged["classification_simple"].isin(["Fear", "Greed"])].copy()

    table = (
        base.groupby("classification_simple", as_index=False)
        .agg(
            trade_frequency=("trades_per_day", "mean"),
            leverage_proxy=("avg_leverage_proxy", "mean"),
            long_short_ratio=("long_short_ratio", "mean"),
            position_size_usd=("avg_trade_size_usd", "mean"),
        )
        .sort_values("classification_simple")
    )
    return table


def run_predictive_bonus(merged: pd.DataFrame) -> Dict[str, float]:
    df = merged.copy()
    df = df[df["classification_simple"].isin(["Fear", "Greed"])].copy()
    if df.empty:
        return {"status": "insufficient_data"}

    df["target_profitable"] = (df["daily_pnl"] > 0).astype(int)
    df["is_greed"] = (df["classification_simple"] == "Greed").astype(int)

    features = [
        "is_greed",
        "value",
        "trades_per_day",
        "avg_trade_size_usd",
        "avg_leverage_proxy",
        "long_short_ratio",
        "win_rate",
    ]
    model_df = df[features + ["target_profitable"]].replace([np.inf, -np.inf], np.nan)
    for col in features:
        model_df[col] = model_df[col].fillna(model_df[col].median())
    model_df = model_df.dropna(subset=["target_profitable"])

    if len(model_df) < 40:
        return {"status": "insufficient_rows", "rows": int(len(model_df))}

    X = model_df[features]
    y = model_df["target_profitable"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    probs = clf.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    auc = roc_auc_score(y_test, probs)
    report = classification_report(y_test, preds, output_dict=True)

    return {
        "status": "ok",
        "auc": float(auc),
        "precision": float(report["1"]["precision"]),
        "recall": float(report["1"]["recall"]),
        "f1": float(report["1"]["f1-score"]),
    }


def make_charts(merged: pd.DataFrame, sentiment_tbl: pd.DataFrame, segments: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=merged[merged["classification_simple"].isin(["Fear", "Greed"])], x="classification_simple", y="daily_pnl", ax=ax)
    ax.set_title("Daily PnL Distribution by Market Sentiment")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Daily PnL")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "pnl_by_sentiment.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=sentiment_tbl, x="classification_simple", y="avg_win_rate", ax=ax)
    ax.set_title("Average Win Rate on Fear vs Greed Days")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Average Win Rate")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "winrate_by_sentiment.png", dpi=150)
    plt.close(fig)

    segment_counts = (
        segments.groupby(["leverage_segment", "frequency_segment"], as_index=False)
        .size()
        .rename(columns={"size": "trader_count"})
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=segment_counts, x="leverage_segment", y="trader_count", hue="frequency_segment", ax=ax)
    ax.set_title("Trader Segments: Leverage vs Frequency")
    ax.set_xlabel("Leverage Segment")
    ax.set_ylabel("Number of Traders")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "trader_segments.png", dpi=150)
    plt.close(fig)


def write_key_outputs(
    sentiment_quality: DataQualityStats,
    trades_quality: DataQualityStats,
    sentiment_tbl: pd.DataFrame,
    behavior_tbl: pd.DataFrame,
    segments: pd.DataFrame,
    bonus_metrics: Dict[str, float],
) -> None:
    quality_df = pd.DataFrame(
        [
            {
                "dataset": "bitcoin_sentiment",
                "rows": sentiment_quality.rows,
                "columns": sentiment_quality.columns,
                "missing_cells": sentiment_quality.missing_cells,
                "duplicate_rows": sentiment_quality.duplicate_rows,
            },
            {
                "dataset": "hyperliquid_trades",
                "rows": trades_quality.rows,
                "columns": trades_quality.columns,
                "missing_cells": trades_quality.missing_cells,
                "duplicate_rows": trades_quality.duplicate_rows,
            },
        ]
    )

    quality_df.to_csv(TABLES_DIR / "data_quality_summary.csv", index=False)
    sentiment_tbl.to_csv(TABLES_DIR / "sentiment_comparison.csv", index=False)
    behavior_tbl.to_csv(TABLES_DIR / "behavior_shift.csv", index=False)
    segments.to_csv(TABLES_DIR / "trader_segments.csv", index=False)

    segment_performance = (
        segments.groupby(
            ["leverage_segment", "frequency_segment", "consistency_segment"], as_index=False
        )
        .agg(
            trader_count=("account", "count"),
            avg_total_pnl=("total_pnl", "mean"),
            avg_win_rate=("avg_win_rate", "mean"),
            avg_trade_size_usd=("avg_trade_size_usd", "mean"),
        )
        .sort_values("avg_total_pnl", ascending=False)
    )
    segment_performance.to_csv(TABLES_DIR / "segment_performance_summary.csv", index=False)

    pd.DataFrame([bonus_metrics]).to_csv(TABLES_DIR / "bonus_model_metrics.csv", index=False)


def main() -> None:
    ensure_dirs()

    sentiment_raw, trades_raw = load_data()

    sentiment_quality = data_quality(sentiment_raw)
    trades_quality = data_quality(trades_raw)

    sentiment = standardize_sentiment(sentiment_raw)
    trades = standardize_trades(trades_raw)

    daily_metrics = build_daily_metrics(trades)
    merged = merge_with_sentiment(daily_metrics, sentiment)

    sentiment_tbl = sentiment_comparison(merged)
    behavior_tbl = behavior_shift_table(merged)
    segments = segment_traders(merged)
    bonus_metrics = run_predictive_bonus(merged)

    daily_metrics.to_csv(PROCESSED_DIR / "daily_metrics.csv", index=False)
    merged.to_csv(PROCESSED_DIR / "daily_metrics_with_sentiment.csv", index=False)

    write_key_outputs(
        sentiment_quality=sentiment_quality,
        trades_quality=trades_quality,
        sentiment_tbl=sentiment_tbl,
        behavior_tbl=behavior_tbl,
        segments=segments,
        bonus_metrics=bonus_metrics,
    )

    make_charts(merged, sentiment_tbl, segments)

    print("Analysis completed.")
    print(f"Data quality table: {TABLES_DIR / 'data_quality_summary.csv'}")
    print(f"Sentiment comparison: {TABLES_DIR / 'sentiment_comparison.csv'}")
    print(f"Behavior shift table: {TABLES_DIR / 'behavior_shift.csv'}")
    print(f"Segment table: {TABLES_DIR / 'trader_segments.csv'}")
    print(f"Charts folder: {CHARTS_DIR}")


if __name__ == "__main__":
    main()
