"""
Walk-forward backtesting engine.

For each rolling (train, test) split:
  1. Coarse grid search on (tau_entry, z_stop) maximizing in-sample Sharpe.
  2. Apply the winning parameters to the test window.
  3. Concatenate test-window returns into a continuous OOS equity curve.

Two presets are exposed:
  - minute pipeline : 5-day train / 1-day test
  - hourly pipeline : 6-month train / 3-month test
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

import numpy as np
import pandas as pd

from . import metrics
from .strategy import BacktestResult, StrategyConfig, run_strategy


@dataclass
class WalkForwardConfig:
    train_bars: int
    test_bars: int
    step_bars: int                    # how far the window advances each iteration
    tau_entry_grid: tuple[float, ...] = (0.20, 0.30, 0.40, 0.50)
    z_stop_grid: tuple[float, ...]    = (1.5, 2.0, 2.5, 3.0)


@dataclass
class WalkForwardResult:
    oos_returns: pd.Series
    oos_exposure: pd.Series
    trades: pd.DataFrame
    params_history: pd.DataFrame      # one row per fold
    full_in_sample: BacktestResult    # baseline run with default params on the whole series


def _slice_news_by_bar(aligned_news: pd.DataFrame, lo: int, hi: int) -> pd.DataFrame:
    if aligned_news.empty:
        return aligned_news
    mask = (aligned_news["entry_bar_idx"] >= lo) & (aligned_news["entry_bar_idx"] < hi)
    sub = aligned_news.loc[mask].copy()
    sub["entry_bar_idx"] = sub["entry_bar_idx"] - lo
    return sub.reset_index(drop=True)


def _grid_search(
    prices: pd.DataFrame,
    aligned_news: pd.DataFrame,
    base_config: StrategyConfig,
    score_col: str,
    tau_grid: Iterable[float],
    z_grid: Iterable[float],
    periods_per_year: int,
) -> tuple[StrategyConfig, float]:
    best = (base_config, -np.inf)
    for tau in tau_grid:
        for z in z_grid:
            cfg = replace(base_config, tau_entry=tau, z_stop=z, z_take_full=z)
            res = run_strategy(prices, aligned_news, cfg, score_col=score_col)
            sh = metrics.sharpe(res.bar_returns, periods_per_year)
            if np.isfinite(sh) and sh > best[1]:
                best = (cfg, sh)
    return best


def walk_forward(
    prices: pd.DataFrame,
    aligned_news: pd.DataFrame,
    base_config: StrategyConfig,
    wf_config: WalkForwardConfig,
    score_col: str,
    periods_per_year: int,
    verbose: bool = True,
) -> WalkForwardResult:
    n = len(prices)
    train_bars, test_bars, step = wf_config.train_bars, wf_config.test_bars, wf_config.step_bars

    if n < train_bars + test_bars:
        raise RuntimeError(
            f"Not enough bars ({n}) for a single walk-forward fold "
            f"(need {train_bars + test_bars})."
        )

    oos_chunks: list[pd.Series] = []
    oos_exposure_chunks: list[pd.Series] = []
    all_trades: list[pd.DataFrame] = []
    params_rows: list[dict] = []

    fold = 0
    start = 0
    while start + train_bars + test_bars <= n:
        train_lo, train_hi = start, start + train_bars
        test_lo, test_hi   = train_hi, min(train_hi + test_bars, n)

        train_prices = prices.iloc[train_lo:train_hi].copy()
        test_prices  = prices.iloc[test_lo:test_hi].copy()

        train_news = _slice_news_by_bar(aligned_news, train_lo, train_hi)
        test_news  = _slice_news_by_bar(aligned_news, test_lo,  test_hi)

        best_cfg, best_sharpe = _grid_search(
            train_prices, train_news, base_config, score_col,
            wf_config.tau_entry_grid, wf_config.z_stop_grid, periods_per_year,
        )

        test_res = run_strategy(test_prices, test_news, best_cfg, score_col=score_col)

        oos_chunks.append(test_res.bar_returns)
        oos_exposure_chunks.append(test_res.exposure)
        if not test_res.trades.empty:
            tr = test_res.trades.copy()
            tr["fold"] = fold
            tr["entry_bar"] = tr["entry_bar"] + test_lo
            tr["exit_bar"]  = tr["exit_bar"]  + test_lo
            all_trades.append(tr)

        params_rows.append({
            "fold":           fold,
            "train_start":    prices.index[train_lo],
            "train_end":      prices.index[train_hi - 1],
            "test_start":     prices.index[test_lo],
            "test_end":       prices.index[test_hi - 1],
            "tau_entry":      best_cfg.tau_entry,
            "z_stop":         best_cfg.z_stop,
            "train_sharpe":   best_sharpe,
            "test_sharpe":    metrics.sharpe(test_res.bar_returns, periods_per_year),
            "test_n_trades":  int(len(test_res.trades)) if not test_res.trades.empty else 0,
        })

        if verbose:
            print(
                f"    fold {fold:>2d}  tau={best_cfg.tau_entry:.2f}  "
                f"z={best_cfg.z_stop:.1f}  train_Sh={best_sharpe:+.2f}  "
                f"test_Sh={params_rows[-1]['test_sharpe']:+.2f}  "
                f"trades={params_rows[-1]['test_n_trades']}"
            )

        fold += 1
        start += step

    oos_returns = (
        pd.concat(oos_chunks).sort_index() if oos_chunks
        else pd.Series(dtype=float, name="strategy_return")
    )
    oos_exposure = (
        pd.concat(oos_exposure_chunks).sort_index() if oos_exposure_chunks
        else pd.Series(dtype=float, name="exposure")
    )
    trades_df = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    params_df = pd.DataFrame(params_rows)

    full_is = run_strategy(prices, aligned_news, base_config, score_col=score_col)

    return WalkForwardResult(
        oos_returns=oos_returns,
        oos_exposure=oos_exposure,
        trades=trades_df,
        params_history=params_df,
        full_in_sample=full_is,
    )


def buy_and_hold_returns(prices: pd.DataFrame) -> pd.Series:
    """Bar-by-bar simple returns of holding the asset for the whole period."""
    return prices["close"].pct_change().fillna(0.0).rename("buy_and_hold")


def sensitivity_grid(
    prices: pd.DataFrame,
    aligned_news: pd.DataFrame,
    base_config: StrategyConfig,
    score_col: str,
    periods_per_year: int,
    tau_grid: Iterable[float] = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60),
    z_grid: Iterable[float]   = (1.0, 1.5, 2.0, 2.5, 3.0),
) -> pd.DataFrame:
    """Full-sample sensitivity for the heatmap (chart 08). NOT the OOS evaluator."""
    rows = []
    for tau in tau_grid:
        for z in z_grid:
            cfg = replace(base_config, tau_entry=tau, z_stop=z, z_take_full=z)
            res = run_strategy(prices, aligned_news, cfg, score_col=score_col)
            rows.append({
                "tau_entry": tau,
                "z_stop":    z,
                "sharpe":    metrics.sharpe(res.bar_returns, periods_per_year),
                "n_trades":  int(len(res.trades)) if not res.trades.empty else 0,
            })
    return pd.DataFrame(rows)
