"""
Charts written to results/. Naming convention 01_…png, 02_…png, …
follows the pattern of pairs-trading-ipsa.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import metrics

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 140,
    "axes.grid":   True,
    "grid.alpha":  0.3,
    "font.size":   10,
})


def _save(fig, name: str, suffix: str = "") -> Path:
    full = name if not suffix else name.replace(".png", f"_{suffix}.png")
    out = RESULTS_DIR / full
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_price_with_news(
    prices: pd.DataFrame,
    aligned_news: pd.DataFrame,
    score_col: str,
    suffix: str = "",
) -> Path:
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(prices.index, prices["close"], lw=0.9, color="black", label="NVDA close")

    if not aligned_news.empty and score_col in aligned_news.columns:
        pos = aligned_news[aligned_news[score_col] > 0.2]
        neg = aligned_news[aligned_news[score_col] < -0.2]
        if not pos.empty:
            ax.scatter(pos["entry_time"], pos["entry_price"],
                       c="tab:green", s=18, alpha=0.7, label="Positive news")
        if not neg.empty:
            ax.scatter(neg["entry_time"], neg["entry_price"],
                       c="tab:red",   s=18, alpha=0.7, label="Negative news")

    ax.set_title(f"NVDA price with news markers ({score_col})")
    ax.set_ylabel("Price (USD)")
    ax.legend(loc="best")
    return _save(fig, "01_price_with_news.png", suffix)


def plot_sentiment_distribution(
    scored_news: pd.DataFrame, score_cols: list[str], suffix: str = ""
) -> Path:
    fig, axes = plt.subplots(1, len(score_cols), figsize=(4 * len(score_cols), 3.5),
                             sharey=True)
    if len(score_cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, score_cols):
        ax.hist(scored_news[col].dropna(), bins=40, color="steelblue", alpha=0.85)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_title(col.replace("score_", ""))
        ax.set_xlim(-1, 1)
    fig.suptitle("Sentiment score distributions")
    return _save(fig, "02_sentiment_distribution.png", suffix)


def plot_sentiment_vs_returns(
    aligned_news: pd.DataFrame, score_col: str, suffix: str = "",
) -> Path:
    fig, ax = plt.subplots(figsize=(7, 5))
    sub = aligned_news[[score_col, "forward_return"]].dropna()
    if not sub.empty:
        ax.scatter(sub[score_col], sub["forward_return"], s=10, alpha=0.5, color="tab:blue")
        if len(sub) >= 2:
            slope, intercept = np.polyfit(sub[score_col], sub["forward_return"], 1)
            xs = np.linspace(-1, 1, 100)
            ax.plot(xs, slope * xs + intercept, color="tab:red",
                    label=f"slope={slope:.4f}")
            ax.legend()
    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel(f"{score_col}")
    ax.set_ylabel("Forward log-return")
    ax.set_title("Sentiment score vs forward return")
    return _save(fig, "03_sentiment_vs_returns.png", suffix)


def plot_model_comparison(ic_table: pd.DataFrame, suffix: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(7, 4))
    if not ic_table.empty:
        colors = ["tab:green" if v >= 0 else "tab:red" for v in ic_table["ic"]]
        ax.bar(ic_table["model"], ic_table["ic"], color=colors)
        for i, (v, n) in enumerate(zip(ic_table["ic"], ic_table["n"])):
            ax.text(i, v, f"  n={n}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=9)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_ylabel("Information Coefficient (Pearson)")
    ax.set_title("Sentiment model comparison")
    return _save(fig, "04_model_comparison.png", suffix)


def plot_equity_curves(
    strategy_ret: pd.Series,
    benchmark_ret: pd.Series,
    suffix: str = "",
    title: str = "Strategy vs Buy-and-Hold (out-of-sample)",
) -> Path:
    fig, ax = plt.subplots(figsize=(13, 5))
    eq_s = metrics.equity_curve(strategy_ret)
    eq_b = metrics.equity_curve(benchmark_ret.reindex(strategy_ret.index).fillna(0.0))
    ax.plot(eq_s.index, eq_s.values, label="Strategy", lw=1.4, color="tab:blue")
    ax.plot(eq_b.index, eq_b.values, label="Buy & Hold NVDA", lw=1.4, color="black")
    ax.set_title(title)
    ax.set_ylabel("Equity (start = 1.0)")
    ax.legend(loc="best")
    return _save(fig, "05_equity_curves.png", suffix)


def plot_drawdown(
    strategy_ret: pd.Series,
    benchmark_ret: pd.Series,
    suffix: str = "",
) -> Path:
    fig, ax = plt.subplots(figsize=(13, 4))
    eq_s = metrics.equity_curve(strategy_ret)
    eq_b = metrics.equity_curve(benchmark_ret.reindex(strategy_ret.index).fillna(0.0))
    dd_s = eq_s / eq_s.cummax() - 1.0
    dd_b = eq_b / eq_b.cummax() - 1.0
    ax.fill_between(dd_s.index, dd_s.values, 0, color="tab:blue", alpha=0.4, label="Strategy")
    ax.fill_between(dd_b.index, dd_b.values, 0, color="black",    alpha=0.2, label="Buy & Hold")
    ax.set_ylabel("Drawdown")
    ax.set_title("Drawdown comparison")
    ax.legend(loc="best")
    return _save(fig, "06_drawdown.png", suffix)


def plot_walkforward_params(params: pd.DataFrame, suffix: str = "") -> Path:
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    if not params.empty:
        axes[0].plot(params["fold"], params["tau_entry"], marker="o", color="tab:blue",
                     label="τ_entry")
        axes[0].plot(params["fold"], params["z_stop"],    marker="s", color="tab:orange",
                     label="z_stop")
        axes[0].set_ylabel("Hyperparameter value")
        axes[0].legend(loc="best")
        axes[0].set_title("Walk-forward selected hyperparameters by fold")

        axes[1].plot(params["fold"], params["train_sharpe"], marker="o",
                     label="In-sample Sharpe")
        axes[1].plot(params["fold"], params["test_sharpe"],  marker="s",
                     label="Out-of-sample Sharpe")
        axes[1].axhline(0, color="black", lw=0.6)
        axes[1].set_ylabel("Sharpe")
        axes[1].set_xlabel("Fold")
        axes[1].legend(loc="best")
    return _save(fig, "07_walkforward_params.png", suffix)


def plot_sensitivity_heatmap(grid: pd.DataFrame, suffix: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(7, 5))
    pivot = grid.pivot(index="z_stop", columns="tau_entry", values="sharpe")
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn",
                   origin="lower",
                   extent=[pivot.columns.min(), pivot.columns.max(),
                           pivot.index.min(),    pivot.index.max()])
    ax.set_xticks(pivot.columns)
    ax.set_yticks(pivot.index)
    ax.set_xlabel("τ_entry")
    ax.set_ylabel("z_stop")
    ax.set_title("Sharpe sensitivity (in-sample)")
    fig.colorbar(im, ax=ax, label="Sharpe")
    for i, z in enumerate(pivot.index):
        for j, t in enumerate(pivot.columns):
            v = pivot.values[i, j]
            if np.isfinite(v):
                ax.text(t, z, f"{v:.2f}", ha="center", va="center", fontsize=8)
    return _save(fig, "08_sensitivity_heatmap.png", suffix)


def plot_metrics_table(summaries: list[dict], suffix: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(10, 0.55 * (len(summaries) + 2)))
    ax.axis("off")
    cols = ["label", "annual_return", "annual_vol", "sharpe", "sortino",
            "max_drawdown", "calmar", "n_trades", "hit_rate"]
    rows = []
    for s in summaries:
        row = []
        for c in cols:
            v = s.get(c, "N/A")
            if isinstance(v, float):
                if c in ("annual_return", "annual_vol", "max_drawdown", "hit_rate"):
                    row.append(f"{v*100:.2f}%" if np.isfinite(v) else "nan")
                else:
                    row.append(f"{v:.3f}" if np.isfinite(v) else "nan")
            else:
                row.append(str(v))
        rows.append(row)
    tbl = ax.table(cellText=rows, colLabels=cols, cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.4)
    ax.set_title("Performance summary")
    return _save(fig, "09_metrics_summary.png", suffix)
