"""
Event-driven trading strategy.

State machine, in order, at each bar t:
  1. Mark-to-market open tranches against bar return  (PnL)
  2. Apply unwind rules per tranche based on z-score of return-since-entry
  3. Apply time-stop forced close (bar age >= holding_max_bars)
  4. Process news arriving at bar t (open new tranche, pyramid, or reverse)
  5. Charge transaction costs on any change in net exposure

Signals are scored in [-1, +1]. A tranche has a fixed notional fraction
of capital (`tranche_size`) and may be unwound in two halves:
  - close 50%  when |z| >= z_take_partial
  - close 100% when |z| >= z_take_full   (also when |z| <= -z_stop, i.e.,
                                          adverse move that exceeds z_stop)
  - close 100% when bar_age >= holding_max_bars

Pyramiding adds another tranche when same-direction news arrives, capped
by `max_tranches`. A strong opposite-direction news (|score| > tau_reverse)
forces all current tranches to close at the next bar.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd


@dataclass
class StrategyConfig:
    tau_entry: float = 0.30           # |score| threshold to open a position
    tau_reverse: float = 0.60         # |score| threshold to force-close opposite trades
    tranche_size: float = 0.10        # fraction of capital per tranche (signed by direction)
    max_tranches: int = 3             # cap pyramiding (per direction)
    z_take_partial: float = 1.0       # close 50% at |z| >= this
    z_take_full: float = 2.0          # close 100% at |z| >= this
    z_stop: float = 2.0               # close 100% on adverse move >= this z
    holding_max_bars: int = 30        # time-stop in number of bars
    sigma_window_bars: int = 200      # rolling window for bar-return std
    cost_bps: float = 10.0            # per side, in basis points of notional


@dataclass
class Tranche:
    direction: int                    # +1 long, -1 short
    entry_bar: int
    entry_price: float
    units: float                      # remaining size in [0, 1] of one tranche unit
    sigma_at_entry: float
    partial_done: bool = False


@dataclass
class BacktestResult:
    bar_returns: pd.Series            # period returns of the strategy
    exposure: pd.Series               # net signed exposure entering each bar
    trades: pd.DataFrame              # one row per closed tranche
    config: StrategyConfig = field(default_factory=StrategyConfig)


def _compute_sigma(prices: pd.DataFrame, window: int) -> pd.Series:
    """Rolling std of *prior* bar log-returns (no look-ahead)."""
    log_ret = np.log(prices["close"] / prices["close"].shift(1))
    sigma = log_ret.rolling(window=window, min_periods=max(20, window // 4)).std()
    return sigma.shift(1)             # ensure value at t uses returns up to t-1


def run_strategy(
    prices: pd.DataFrame,
    aligned_news: pd.DataFrame,
    config: StrategyConfig,
    score_col: str,
) -> BacktestResult:
    """
    `aligned_news` must contain columns: entry_bar_idx, score_<model>, datetime.
    Bars and entry_bar_idx are 0-based positions in `prices`.
    """
    n = len(prices)
    bar_close = prices["close"].values.astype(float)
    bar_open = prices["open"].values.astype(float)
    sigma = _compute_sigma(prices, config.sigma_window_bars).values

    bar_ret = np.zeros(n)
    bar_ret[1:] = bar_close[1:] / bar_close[:-1] - 1.0

    news_by_bar: dict[int, list[tuple[float, pd.Timestamp]]] = {}
    if not aligned_news.empty:
        for _, row in aligned_news.iterrows():
            idx = int(row["entry_bar_idx"])
            news_by_bar.setdefault(idx, []).append(
                (float(row[score_col]), pd.Timestamp(row["datetime"]))
            )

    open_tranches: list[Tranche] = []
    closed_trades: list[dict] = []

    exposure_series = np.zeros(n)
    strat_ret = np.zeros(n)

    cost_per_side = config.cost_bps / 10_000.0

    prev_exposure = 0.0

    for t in range(n):
        cur_exposure = sum(tr.direction * tr.units * config.tranche_size
                           for tr in open_tranches)

        if t > 0:
            strat_ret[t] = cur_exposure * bar_ret[t]

        new_open: list[Tranche] = []
        for tr in open_tranches:
            r_since_entry = (bar_close[t] - tr.entry_price) / tr.entry_price
            r_signed = tr.direction * r_since_entry
            z = r_signed / tr.sigma_at_entry if tr.sigma_at_entry and tr.sigma_at_entry > 0 else 0.0

            age = t - tr.entry_bar
            close_full = False
            close_partial = False

            if r_signed < 0 and abs(z) >= config.z_stop:
                close_full = True
                exit_reason = "stop"
            elif z >= config.z_take_full:
                close_full = True
                exit_reason = "take_full"
            elif (not tr.partial_done) and z >= config.z_take_partial:
                close_partial = True
                exit_reason = "take_partial"
            elif age >= config.holding_max_bars:
                close_full = True
                exit_reason = "time_stop"

            if close_full:
                closed_trades.append({
                    "entry_bar":   tr.entry_bar,
                    "exit_bar":    t,
                    "direction":   tr.direction,
                    "entry_price": tr.entry_price,
                    "exit_price":  bar_close[t],
                    "units":       tr.units,
                    "pnl":         tr.direction * tr.units * config.tranche_size *
                                   (bar_close[t] / tr.entry_price - 1.0),
                    "reason":      exit_reason,
                })
            elif close_partial:
                half = tr.units * 0.5
                closed_trades.append({
                    "entry_bar":   tr.entry_bar,
                    "exit_bar":    t,
                    "direction":   tr.direction,
                    "entry_price": tr.entry_price,
                    "exit_price":  bar_close[t],
                    "units":       half,
                    "pnl":         tr.direction * half * config.tranche_size *
                                   (bar_close[t] / tr.entry_price - 1.0),
                    "reason":      exit_reason,
                })
                tr.units -= half
                tr.partial_done = True
                new_open.append(tr)
            else:
                new_open.append(tr)
        open_tranches = new_open

        events = news_by_bar.get(t, [])
        if events:
            # Aggregate by sign for cleaner pyramiding/reversal logic
            scores = [s for s, _ in events]

            for s in scores:
                if abs(s) < config.tau_entry:
                    continue
                desired_dir = 1 if s > 0 else -1

                opposite = [tr for tr in open_tranches if tr.direction == -desired_dir]
                if opposite and abs(s) >= config.tau_reverse:
                    for tr in opposite:
                        closed_trades.append({
                            "entry_bar":   tr.entry_bar,
                            "exit_bar":    t,
                            "direction":   tr.direction,
                            "entry_price": tr.entry_price,
                            "exit_price":  bar_close[t],
                            "units":       tr.units,
                            "pnl":         tr.direction * tr.units * config.tranche_size *
                                           (bar_close[t] / tr.entry_price - 1.0),
                            "reason":      "reverse",
                        })
                    open_tranches = [tr for tr in open_tranches if tr.direction != -desired_dir]

                same_dir = [tr for tr in open_tranches if tr.direction == desired_dir]
                if len(same_dir) >= config.max_tranches:
                    continue

                sig = sigma[t] if not np.isnan(sigma[t]) else np.nanmean(sigma[max(0, t-50):t+1])
                if not (sig and sig > 0):
                    continue

                open_tranches.append(Tranche(
                    direction=desired_dir,
                    entry_bar=t,
                    entry_price=bar_open[t],
                    units=1.0,
                    sigma_at_entry=float(sig),
                    partial_done=False,
                ))

        new_exposure = sum(tr.direction * tr.units * config.tranche_size
                           for tr in open_tranches)
        exposure_series[t] = new_exposure

        cost_t = cost_per_side * abs(new_exposure - prev_exposure)
        strat_ret[t] -= cost_t
        prev_exposure = new_exposure

    if open_tranches:
        last_t = n - 1
        for tr in open_tranches:
            closed_trades.append({
                "entry_bar":   tr.entry_bar,
                "exit_bar":    last_t,
                "direction":   tr.direction,
                "entry_price": tr.entry_price,
                "exit_price":  bar_close[last_t],
                "units":       tr.units,
                "pnl":         tr.direction * tr.units * config.tranche_size *
                               (bar_close[last_t] / tr.entry_price - 1.0),
                "reason":      "eod_close",
            })

    bar_ret_series = pd.Series(strat_ret, index=prices.index, name="strategy_return")
    exposure_ser = pd.Series(exposure_series, index=prices.index, name="exposure")
    trades_df = pd.DataFrame(closed_trades)

    return BacktestResult(
        bar_returns=bar_ret_series,
        exposure=exposure_ser,
        trades=trades_df,
        config=config,
    )
