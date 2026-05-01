"""
Map news timestamps onto the next available price bar.

Execution model: a news arriving at t_news cannot be acted upon at t_news;
the trade is filled at the open of the FIRST bar whose open time is >= t_news.
This eliminates look-ahead and embeds a realistic execution lag.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def align_news_to_bars(
    news: pd.DataFrame,
    prices: pd.DataFrame,
    forward_horizon_bars: int = 0,
) -> pd.DataFrame:
    """
    For each news row, attach:
      - entry_bar_idx     position in `prices` of the bar to enter at
      - entry_time        timestamp of that bar
      - entry_price       open price of that bar
      - forward_return    optional: log-return between entry bar and
                          entry_bar_idx + forward_horizon_bars (close-to-close)

    News whose next bar would fall outside `prices` are dropped.
    Both inputs must be tz-aware (UTC). `prices` must be sorted ascending.
    """
    if news.empty or prices.empty:
        out = news.copy()
        for col in ("entry_bar_idx", "entry_time", "entry_price", "forward_return"):
            out[col] = pd.Series(dtype="float64")
        return out

    bar_times = prices.index.values        # numpy datetime64[ns, UTC]
    bar_open = prices["open"].values
    bar_close = prices["close"].values
    n_bars = len(prices)

    news_times = news["datetime"].values

    insert_pos = np.searchsorted(bar_times, news_times, side="right")

    valid = insert_pos < n_bars
    out_rows = []
    for i, ok in enumerate(valid):
        if not ok:
            continue
        idx = int(insert_pos[i])
        entry_p = float(bar_open[idx])
        if forward_horizon_bars > 0:
            j = min(idx + forward_horizon_bars, n_bars - 1)
            fwd = float(np.log(bar_close[j] / entry_p))
        else:
            fwd = np.nan
        out_rows.append({
            "news_idx":     i,
            "entry_bar_idx": idx,
            "entry_time":   pd.Timestamp(bar_times[idx]).tz_localize("UTC")
                            if pd.Timestamp(bar_times[idx]).tz is None
                            else pd.Timestamp(bar_times[idx]),
            "entry_price":  entry_p,
            "forward_return": fwd,
        })

    aligned = pd.DataFrame(out_rows)
    if aligned.empty:
        merged = news.head(0).copy()
        for col in ("entry_bar_idx", "entry_time", "entry_price", "forward_return"):
            merged[col] = pd.Series(dtype="float64")
        return merged

    merged = news.iloc[aligned["news_idx"].values].reset_index(drop=True)
    merged = pd.concat([merged, aligned.drop(columns="news_idx").reset_index(drop=True)], axis=1)
    return merged
