"""
NVDA news-sentiment event-driven strategy — main pipeline.

Run this script to:
  1. Download intraday prices (1-minute and/or 1-hour) from yfinance
  2. Download Finnhub company-news for NVDA over the same window
  3. Score every news headline with three HuggingFace finance NLP models
  4. Pick the model with highest in-sample IC against the next-bar return
  5. Run an event-driven backtest with walk-forward calibration
  6. Compare against a buy-and-hold benchmark and write all charts + CSVs

Usage:
    python main.py
    python main.py --pipeline minute
    python main.py --pipeline hourly
    python main.py --models finbert,distilroberta
    python main.py --shuffle-news      # sanity check vs data snooping
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data_loader import (
    filter_news_to_regular_hours,
    load_hourly_prices,
    load_minute_prices,
    load_news,
)
from src.sentiment import (
    information_coefficient,
    score_news,
    select_best_model,
    MODEL_REGISTRY,
)
from src.alignment import align_news_to_bars
from src.strategy import StrategyConfig
from src.backtest import (
    WalkForwardConfig,
    buy_and_hold_returns,
    sensitivity_grid,
    walk_forward,
)
from src import metrics, visualization as viz


# ── Argument parsing ──────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NVDA News Sentiment Strategy")
    p.add_argument("--ticker",    default="NVDA")
    p.add_argument("--pipeline",  choices=["minute", "hourly", "both"], default="both")
    p.add_argument("--models",    default=",".join(MODEL_REGISTRY.keys()),
                   help="Comma-separated subset of: " + ", ".join(MODEL_REGISTRY.keys()))
    p.add_argument("--news-days",   type=int, default=365,
                   help="How many days of news history to download")
    p.add_argument("--minute-days", type=int, default=29,
                   help="Days of 1m price history (max ~30)")
    p.add_argument("--hourly-period", default="730d")
    p.add_argument("--cost-bps",  type=float, default=10.0)
    p.add_argument("--shuffle-news", action="store_true",
                   help="Permute news timestamps to test for data snooping")
    p.add_argument("--contrarian", action="store_true",
                   help="Invert sentiment scores (trade against the signal)")
    p.add_argument("--no-cache",  action="store_true")
    return p.parse_args()


# ── Pipeline runner ───────────────────────────────────────────────────

def run_pipeline(
    pipeline: str,
    ticker: str,
    prices: pd.DataFrame,
    news_scored: pd.DataFrame,
    score_cols: list[str],
    cost_bps: float,
    shuffle_news: bool,
    suffix: str | None = None,
) -> dict:
    """One full pipeline (minute or hourly). `suffix` controls chart filenames."""
    if suffix is None:
        suffix = pipeline
    print("\n" + "=" * 60)
    print(f"  Pipeline: {pipeline.upper()}  suffix={suffix}  bars={len(prices)}   "
          f"window={prices.index[0]} -> {prices.index[-1]}")
    print("=" * 60)

    if pipeline == "minute":
        ppy = metrics.PPY_MINUTE
        forward_horizon = 60          # 60 minutes ahead → IC over the holding window
        base_config = StrategyConfig(
            tau_entry=0.30,
            tau_reverse=0.60,
            tranche_size=0.10,
            max_tranches=3,
            z_take_partial=1.0,
            z_take_full=2.0,
            z_stop=2.0,
            holding_max_bars=120,     # 2 h
            sigma_window_bars=200,
            cost_bps=cost_bps,
        )
        wf = WalkForwardConfig(train_bars=5*390, test_bars=1*390, step_bars=1*390)
    else:
        ppy = metrics.PPY_HOURLY
        forward_horizon = 6           # ~end of day
        base_config = StrategyConfig(
            tau_entry=0.30,
            tau_reverse=0.60,
            tranche_size=0.10,
            max_tranches=3,
            z_take_partial=1.0,
            z_take_full=2.0,
            z_stop=2.0,
            holding_max_bars=7,       # to EOD
            sigma_window_bars=150,
            cost_bps=cost_bps,
        )
        wf = WalkForwardConfig(train_bars=6*21*7, test_bars=3*21*7, step_bars=3*21*7)

    if shuffle_news:
        rng = np.random.default_rng(42)
        for c in score_cols:
            news_scored[c] = rng.permutation(news_scored[c].values)
        print("  [!] News scores permuted (sanity check).")

    print("\n[Aligning news to price bars ...]")
    aligned_first = align_news_to_bars(
        news_scored, prices, forward_horizon_bars=forward_horizon
    )
    print(f"  Aligned: {len(aligned_first)} of {len(news_scored)} news rows")

    if aligned_first.empty:
        print("  No news could be aligned to the bar window. Skipping pipeline.")
        return {"pipeline": pipeline, "skipped": True}

    print("\n[Computing information coefficients ...]")
    ic_table = information_coefficient(
        aligned_first, forward_return_col="forward_return", score_cols=score_cols,
    )
    print(ic_table.to_string(index=False))
    best_model = select_best_model(ic_table)
    best_score_col = f"score_{best_model}"
    print(f"  Selected model: {best_model}")

    viz.plot_sentiment_distribution(aligned_first, score_cols, suffix=suffix)
    viz.plot_model_comparison(ic_table, suffix=suffix)
    viz.plot_sentiment_vs_returns(aligned_first, best_score_col, suffix=suffix)
    viz.plot_price_with_news(prices, aligned_first, best_score_col, suffix=suffix)

    print("\n[Walk-forward backtest ...]")
    wf_result = walk_forward(
        prices=prices,
        aligned_news=aligned_first,
        base_config=base_config,
        wf_config=wf,
        score_col=best_score_col,
        periods_per_year=ppy,
        verbose=True,
    )

    print("\n[Buy-and-hold benchmark ...]")
    bh_full = buy_and_hold_returns(prices)
    bh_oos  = bh_full.reindex(wf_result.oos_returns.index).fillna(0.0)

    print("\n[Sensitivity grid (in-sample) ...]")
    sens = sensitivity_grid(
        prices=prices,
        aligned_news=aligned_first,
        base_config=base_config,
        score_col=best_score_col,
        periods_per_year=ppy,
    )

    viz.plot_equity_curves(
        wf_result.oos_returns, bh_oos, suffix=suffix,
        title=f"{suffix.replace('_', ' ').title()} pipeline — strategy vs buy-and-hold (OOS)",
    )
    viz.plot_drawdown(wf_result.oos_returns, bh_oos, suffix=suffix)
    viz.plot_walkforward_params(wf_result.params_history, suffix=suffix)
    viz.plot_sensitivity_heatmap(sens, suffix=suffix)

    s_strat = metrics.summary(
        wf_result.oos_returns, ppy,
        trade_pnl=(wf_result.trades["pnl"] if not wf_result.trades.empty else None),
        label=f"strategy_{pipeline}_OOS",
    )
    s_bench = metrics.summary(bh_oos, ppy, label=f"buy_and_hold_{pipeline}")

    metrics.print_summary(s_strat)
    metrics.print_summary(s_bench)

    return {
        "pipeline":         pipeline,
        "skipped":          False,
        "best_model":       best_model,
        "ic_table":         ic_table,
        "wf_result":        wf_result,
        "buy_and_hold":     bh_oos,
        "sensitivity":      sens,
        "summary_strategy": s_strat,
        "summary_benchmark": s_bench,
        "aligned_news":     aligned_first,
        "score_col":        best_score_col,
        "ppy":              ppy,
    }


# ── Main ──────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    cache = not args.no_cache
    model_names = [m.strip() for m in args.models.split(",") if m.strip()]

    mode = "CONTRARIAN" if args.contrarian else "DIRECTIONAL"
    print("\n" + "=" * 60)
    print(f"  NVDA News-Sentiment Event-Driven Strategy  [{mode}]")
    print(f"  Ticker={args.ticker}  Pipeline={args.pipeline}  Models={model_names}")
    print("=" * 60)

    # ── 1. Prices ─────────────────────────────────────────────────────
    print("\n[Downloading prices ...]")
    prices_min = prices_hr = None
    if args.pipeline in ("minute", "both"):
        prices_min = load_minute_prices(args.ticker, days_back=args.minute_days, cache=cache)
        print(f"  Minute bars: {len(prices_min)}  "
              f"({prices_min.index[0]} -> {prices_min.index[-1]})")
    if args.pipeline in ("hourly", "both"):
        prices_hr  = load_hourly_prices(args.ticker, period=args.hourly_period, cache=cache)
        print(f"  Hourly bars: {len(prices_hr)}  "
              f"({prices_hr.index[0]} -> {prices_hr.index[-1]})")

    # ── 2. News ───────────────────────────────────────────────────────
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=args.news_days)
    print(f"\n[Downloading news from Finnhub  ({start_dt.date()} -> {end_dt.date()}) ...]")
    news_raw = load_news(args.ticker, start=start_dt, end=end_dt, cache=cache)
    print(f"  Raw news rows: {len(news_raw)}")
    news_rh = filter_news_to_regular_hours(news_raw)
    print(f"  Regular-hours rows: {len(news_rh)}")

    if news_rh.empty:
        print("\n  No news available - cannot run the strategy.")
        sys.exit(1)

    # ── 3. Sentiment ──────────────────────────────────────────────────
    print(f"\n[Scoring news with {len(model_names)} model(s) ...]")
    cache_tag = f"{args.ticker}_{start_dt.date()}_{end_dt.date()}_{'_'.join(model_names)}"
    news_scored = score_news(
        news_rh, model_names=model_names, cache_tag=cache_tag, cache=cache,
    )
    score_cols = [f"score_{m}" for m in model_names]
    print(f"  Scored {len(news_scored)} headlines.")

    # ── 3b. Contrarian: invert all scores ─────────────────────────────
    if args.contrarian:
        print("\n[Contrarian mode: inverting sentiment scores ...]")
        for c in score_cols:
            news_scored[c] = -news_scored[c]
        print("  Scores negated. Strategy will trade against the NLP signal.")

    # ── 4. Pipelines ──────────────────────────────────────────────────
    if args.contrarian:
        suffix_tag = "_contrarian"
    elif args.shuffle_news:
        suffix_tag = "_shuffle"
    else:
        suffix_tag = ""
    pipelines: dict[str, dict] = {}
    if prices_min is not None:
        pipelines["minute"] = run_pipeline(
            "minute", args.ticker, prices_min, news_scored.copy(),
            score_cols, args.cost_bps, args.shuffle_news,
            suffix=f"minute{suffix_tag}",
        )
    if prices_hr is not None:
        pipelines["hourly"] = run_pipeline(
            "hourly", args.ticker, prices_hr, news_scored.copy(),
            score_cols, args.cost_bps, args.shuffle_news,
            suffix=f"hourly{suffix_tag}",
        )

    # ── 5. Persist combined outputs ───────────────────────────────────
    print("\n[Saving CSV outputs ...]")
    summaries: list[dict] = []
    all_trades: list[pd.DataFrame] = []
    all_params: list[pd.DataFrame] = []

    for name, p in pipelines.items():
        if p.get("skipped"):
            continue
        summaries.append(p["summary_strategy"])
        summaries.append(p["summary_benchmark"])
        if not p["wf_result"].trades.empty:
            tr = p["wf_result"].trades.copy()
            tr["pipeline"] = name
            all_trades.append(tr)
        ph = p["wf_result"].params_history.copy()
        ph["pipeline"] = name
        all_params.append(ph)

    run_label = suffix_tag.lstrip("_") or "directional"
    if summaries:
        pd.DataFrame(summaries).to_csv(
            viz.RESULTS_DIR / f"metrics_summary_{run_label}.csv", index=False
        )
        viz.plot_metrics_table(summaries, suffix=run_label)
    if all_trades:
        pd.concat(all_trades, ignore_index=True).to_csv(
            viz.RESULTS_DIR / f"trades_log_{run_label}.csv", index=False
        )
    if all_params:
        pd.concat(all_params, ignore_index=True).to_csv(
            viz.RESULTS_DIR / f"walkforward_params_{run_label}.csv", index=False
        )

    print(f"  All outputs saved to: {viz.RESULTS_DIR}")
    print("\n" + "=" * 60)
    print("  Done!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
