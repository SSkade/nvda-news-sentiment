# NVDA News-Sentiment Event-Driven Strategy

Intraday event-driven trading strategy on **NVDA**, where each entry is triggered by a financial news headline classified by a HuggingFace finance NLP model. The strategy is run on two parallel granularities (1-minute and 1-hour bars) so the trade-off between reactivity and statistical robustness can be discussed explicitly.

> Final project — *Estrategia de Inversión*, MSc Quantitative Finance, UAI Santiago.

---

## Hypothesis and economic rationale

Firm-specific news generate *information shocks* that the market does not absorb instantaneously. If a domain-tuned NLP model can extract the polarity of those shocks from headlines and short summaries, there should be an exploitable window — measured in minutes to hours — between the news release and full price discovery.

References this design draws from:

- Tetlock (2007), *Giving Content to Investor Sentiment* — JoF.
- Loughran & McDonald (2011), *When Is a Liability Not a Liability?* — JoF.
- Heston & Sinha (2017), *News vs Sentiment: Predicting Stock Returns from News Stories* — FAJ.

NVDA was chosen for three reasons: extreme media coverage during the 2023–2025 AI cycle, high volatility (the signal/noise ratio of news effects is more visible), and tight bid-ask spreads (slippage assumptions remain credible).

---

## Methodology

### 1. Data

| Stream | Source | Window | Granularity |
|--------|--------|--------|-------------|
| Prices | `yfinance` | last 30 days | 1-minute bars |
| Prices | `yfinance` | last ~2 years | 1-hour bars |
| News   | `Finnhub` `company-news` | up to 365 days (free tier) | second-level timestamps |

Bars and news are filtered to **regular US trading hours** (09:30–16:00 ET). News fired outside this window are discarded.

### 2. Sentiment scoring

Three HuggingFace models are evaluated:

- `ProsusAI/finbert`
- `yiyanghkust/finbert-tone`
- `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis`

Each headline (concatenated with the summary, truncated to 256 tokens) is passed through every model. The continuous score is

$$s = P(\text{positive}) - P(\text{negative}) \in [-1, +1]$$

so neutral content sits near zero rather than being discarded.

The **information coefficient** of each model is then computed against the realized forward return between the news bar and the bar `forward_horizon` ahead:

$$\text{IC}_m = \mathrm{corr}\bigl(s_m,\; r_{t \rightarrow t+h}\bigr)$$

The model with highest in-sample IC is selected per pipeline and used for the backtest.

### 3. Strategy logic

For each news event with score $s$ aligned to the **next** price bar (no look-ahead):

| Condition | Action |
|-----------|--------|
| $\lvert s\rvert < \tau_{\text{entry}}$ | ignore |
| $\lvert s\rvert \ge \tau_{\text{entry}}$ | open a tranche of size `tranche_size` × capital, in the direction $\operatorname{sgn}(s)$ |
| same-direction news, tranches < `max_tranches` | **pyramid** (add a tranche) |
| opposite-direction news, $\lvert s\rvert \ge \tau_{\text{reverse}}$ | force-close all open tranches |

Each tranche is then unwound by a **z-score-based progressive rule**. Let

$$r_t = \frac{P_t - P_{\text{entry}}}{P_{\text{entry}}}, \qquad
z_t = \frac{\operatorname{dir}\cdot r_t}{\hat{\sigma}_{\text{entry}}}$$

where $\hat\sigma$ is the rolling standard deviation of bar log-returns over the previous `sigma_window_bars` (computed strictly using past data so no look-ahead leaks in).

| Trigger | Action |
|---------|--------|
| $z_t \ge z_{\text{partial}}$ (=1) and tranche has not been partially closed | close 50% |
| $z_t \ge z_{\text{full}}$ (=2) | close 100% (take-profit) |
| $z_t \le -z_{\text{stop}}$ | close 100% (stop-loss) |
| `bar_age >= holding_max_bars` | close 100% (time stop) |

Holding caps:
- minute pipeline → **2 hours** (120 bars).
- hourly pipeline → **end of day** (~7 bars).

### 4. Walk-forward calibration

Hyperparameters $(\tau_{\text{entry}}, z_{\text{stop}})$ are recalibrated on a rolling window:

| Pipeline | Train | Test | Step |
|----------|-------|------|------|
| Minute   | 5 days | 1 day | 1 day |
| Hourly   | 6 months | 3 months | 3 months |

A coarse grid search maximizes train Sharpe; the winning pair is applied to the test window. All test-window returns are concatenated into one continuous out-of-sample equity curve.

### 5. Costs and execution realism

- Entry price = **open of the next bar** after the news (execution lag).
- Per-side transaction cost: `cost_bps = 10` bps of notional, charged on every change in net exposure.
- News outside RTH are dropped, so no premarket / aftermarket fills.

### 6. Benchmark and metrics

Benchmark: **buy-and-hold NVDA** over the same OOS window.

Reported for both strategy and benchmark:

- Annualized return
- Annualized volatility
- Sharpe ratio (risk-free rate excluded, per project spec)
- Sortino ratio
- Maximum drawdown
- Calmar ratio
- Hit rate and profit factor (strategy only)

Annualization factors:

$$\text{minute} = 252 \times 390 = 98\,280, \qquad
\text{hourly} = 252 \times 7 = 1\,764, \qquad
\text{daily} = 252.$$

---

## Repository structure

```
nvda-news-sentiment/
├── main.py                          ← Run the full pipeline
├── requirements.txt
├── .env.example                     ← FINNHUB_API_KEY=
├── notebooks/
├── src/
│   ├── data_loader.py               ← yfinance prices + Finnhub news
│   ├── sentiment.py                 ← 3 HuggingFace models, IC ranking
│   ├── alignment.py                 ← news → next-bar entry
│   ├── strategy.py                  ← event-driven state machine
│   ├── backtest.py                  ← walk-forward, sensitivity grid
│   ├── metrics.py                   ← Sharpe / Sortino / Calmar / DD
│   └── visualization.py             ← all charts
├── data/                            ← parquet caches (gitignored)
└── results/                         ← charts and CSVs (gitignored)
```

---

## Setup

```bash
git clone https://github.com/<your-username>/nvda-news-sentiment.git
cd nvda-news-sentiment

python -m venv venv
source venv/bin/activate              # Windows: venv\Scripts\activate

pip install -r requirements.txt

# Get a free Finnhub key at https://finnhub.io
cp .env.example .env
# edit .env and set FINNHUB_API_KEY
```

The first run downloads ~1.5 GB of HuggingFace model weights (cached locally afterwards).

---

## Usage

```bash
# Run both pipelines with all three models (default)
python main.py

# One pipeline only
python main.py --pipeline minute
python main.py --pipeline hourly

# Subset of models
python main.py --models finbert,distilroberta

# Stress test transaction cost
python main.py --cost-bps 20

# Sanity check vs data snooping (shuffles news scores)
python main.py --pipeline hourly --shuffle-news
```

---

## Outputs

After running `main.py`, `results/` contains:

| File | Content |
|------|---------|
| `01_price_with_news_<pipeline>.png` | NVDA close with news markers |
| `02_sentiment_distribution.png` | Score histograms per model |
| `03_sentiment_vs_returns_<pipeline>.png` | Score vs forward return (IC scatter) |
| `04_model_comparison_<pipeline>.png` | IC bar chart |
| `05_equity_curves_<pipeline>.png` | Strategy vs buy-and-hold (OOS) |
| `06_drawdown_<pipeline>.png` | Drawdown comparison |
| `07_walkforward_params_<pipeline>.png` | Selected hyperparameters per fold |
| `08_sensitivity_heatmap_<pipeline>.png` | Sharpe over $(\tau_{\text{entry}}, z_{\text{stop}})$ |
| `09_metrics_summary.png` | Tabular performance summary |
| `metrics_summary.csv` | Same table, machine-readable |
| `trades_log.csv` | Per-tranche trade log with exit reason |
| `walkforward_params.csv` | Per-fold hyperparameters and Sharpe |

---

## Robustness and overfitting checks

- **Walk-forward calibration** prevents the in-sample optimisation of $\tau_{\text{entry}}$ and $z_{\text{stop}}$ from leaking into the test windows.
- **Execution lag**: every entry is filled at the *next* bar's open, so the simulator cannot trade at the exact news timestamp price.
- **Conservative costs** of 10 bps per side eliminate strategies whose alpha relies on free trading.
- **Sensitivity heatmap** (chart 08) shows whether the Sharpe collapses when the chosen $\tau_{\text{entry}}, z_{\text{stop}}$ are perturbed — flat heatmaps imply real signal, sharp peaks imply overfit.
- **Three-model agreement**: chart 04 reports IC for all three NLP models. If the chosen model is the only one with positive IC, the result is fragile.
- **Shuffled-news baseline**: `--shuffle-news` permutes the score column. The resulting OOS Sharpe should be statistically indistinguishable from zero; otherwise the backtester has a bug or the framework allows look-ahead.

---

## Limitations

- **Minute pipeline window**: yfinance only serves the last ~30 days of 1-minute bars. The walk-forward sample is therefore tiny — results from this pipeline are illustrative, not statistical.
- **News provider**: Finnhub free tier exposes ~12 months of company-news. Earlier history would require a paid feed (e.g. Refinitiv, Bloomberg, RavenPack).
- **Survivorship bias on the asset**: NVDA was selected ex-post. The strategy may not transfer to less hype-driven names.
- **Shorting friction**: the simulator assumes shortable inventory at the same execution cost as longs.
- **News completeness**: Finnhub does not include analyst notes nor pre-/post-market press releases that move the price overnight.

---

## References

- Tetlock, P. C. (2007). Giving Content to Investor Sentiment: The Role of Media in the Stock Market. *Journal of Finance*, 62(3).
- Loughran, T., & McDonald, B. (2011). When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks. *Journal of Finance*, 66(1).
- Heston, S. L., & Sinha, N. R. (2017). News vs Sentiment: Predicting Stock Returns from News Stories. *Financial Analysts Journal*, 73(3).
- Araci, D. (2019). FinBERT: Financial Sentiment Analysis with Pre-trained Language Models. *arXiv:1908.10063*.
- Yang, Y., Uy, M. C. S., & Huang, A. (2020). FinBERT: A Pretrained Language Model for Financial Communications. *arXiv:2006.08097*.

---

## Author

**Alejandro Olguín** — MSc Quantitative Finance, UAI Santiago
