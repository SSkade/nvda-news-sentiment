"""
Performance metrics on a series of arithmetic period returns.

`periods_per_year` constants:
  - minute regular hours: 252 * 390 = 98_280
  - hourly regular hours: 252 * 7   = 1_764     (NYSE has 6.5 trading hours; 7 buckets)
  - daily               : 252
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PPY_MINUTE = 252 * 390
PPY_HOURLY = 252 * 7
PPY_DAILY  = 252


def annualized_return(returns: pd.Series, periods_per_year: int) -> float:
    r = returns.dropna()
    if r.empty:
        return float("nan")
    total = float((1.0 + r).prod())
    n = len(r)
    if total <= 0:
        return -1.0
    return total ** (periods_per_year / n) - 1.0


def annualized_vol(returns: pd.Series, periods_per_year: int) -> float:
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    return float(r.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe(returns: pd.Series, periods_per_year: int) -> float:
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    mu = float(r.mean())
    sd = float(r.std(ddof=1))
    if sd == 0:
        return float("nan")
    return (mu / sd) * np.sqrt(periods_per_year)


def sortino(returns: pd.Series, periods_per_year: int) -> float:
    r = returns.dropna()
    if len(r) < 2:
        return float("nan")
    downside = r[r < 0]
    if len(downside) < 2:
        return float("nan")
    dd = float(downside.std(ddof=1))
    if dd == 0:
        return float("nan")
    mu = float(r.mean())
    return (mu / dd) * np.sqrt(periods_per_year)


def equity_curve(returns: pd.Series, initial: float = 1.0) -> pd.Series:
    return initial * (1.0 + returns.fillna(0.0)).cumprod()


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return float("nan")
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min())


def calmar(returns: pd.Series, equity: pd.Series, periods_per_year: int) -> float:
    mdd = max_drawdown(equity)
    if mdd is None or np.isnan(mdd) or mdd == 0:
        return float("nan")
    return annualized_return(returns, periods_per_year) / abs(mdd)


def hit_rate(trade_pnl: pd.Series) -> float:
    p = trade_pnl.dropna()
    if p.empty:
        return float("nan")
    return float((p > 0).mean())


def profit_factor(trade_pnl: pd.Series) -> float:
    p = trade_pnl.dropna()
    gain = float(p[p > 0].sum())
    loss = float(-p[p < 0].sum())
    if loss == 0:
        return float("inf") if gain > 0 else float("nan")
    return gain / loss


def summary(
    returns: pd.Series,
    periods_per_year: int,
    trade_pnl: pd.Series | None = None,
    label: str = "",
) -> dict:
    eq = equity_curve(returns)
    out = {
        "label":             label,
        "n_periods":         int(len(returns.dropna())),
        "annual_return":     annualized_return(returns, periods_per_year),
        "annual_vol":        annualized_vol(returns, periods_per_year),
        "sharpe":            sharpe(returns, periods_per_year),
        "sortino":           sortino(returns, periods_per_year),
        "max_drawdown":      max_drawdown(eq),
        "calmar":            calmar(returns, eq, periods_per_year),
        "final_equity":      float(eq.iloc[-1]) if len(eq) else float("nan"),
    }
    if trade_pnl is not None:
        out["n_trades"]     = int(len(trade_pnl.dropna()))
        out["hit_rate"]     = hit_rate(trade_pnl)
        out["profit_factor"] = profit_factor(trade_pnl)
    return out


def print_summary(s: dict) -> None:
    name = s.get("label", "")
    print(f"\n  -- {name} --")
    print(f"    Annual return    : {_fmt_pct(s['annual_return'])}")
    print(f"    Annual vol       : {_fmt_pct(s['annual_vol'])}")
    print(f"    Sharpe           : {s['sharpe']:>7.3f}")
    print(f"    Sortino          : {s['sortino']:>7.3f}")
    print(f"    Max drawdown     : {_fmt_pct(s['max_drawdown'])}")
    print(f"    Calmar           : {s['calmar']:>7.3f}")
    print(f"    Final equity     : {s['final_equity']:>7.3f}")
    if "n_trades" in s:
        print(f"    Trades           : {s['n_trades']}")
        print(f"    Hit rate         : {_fmt_pct(s['hit_rate'])}")
        pf = s['profit_factor']
        print(f"    Profit factor    : {pf:>7.3f}" if np.isfinite(pf) else f"    Profit factor    : {pf}")


def _fmt_pct(x: float) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "    nan"
    return f"{x*100:>6.2f}%"
