"""
Data loading: intraday prices from yfinance and company news from Finnhub.

Two price granularities (minute and hourly) are supported with separate caches.
News are fetched per day to respect Finnhub's per-request range and concatenated.
All caches are written to data/ as parquet so the heavy NLP step can run offline.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

FINNHUB_BASE = "https://finnhub.io/api/v1"

REGULAR_OPEN_ET = "09:30"
REGULAR_CLOSE_ET = "16:00"


# ── Prices ────────────────────────────────────────────────────────────

def _download_prices(
    ticker: str,
    interval: str,
    period: str,
) -> pd.DataFrame:
    df = yf.download(
        tickers=ticker,
        interval=interval,
        period=period,
        prepost=False,
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if df.empty:
        raise RuntimeError(
            f"yfinance returned no data for {ticker} interval={interval} period={period}"
        )

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.rename(columns=str.lower)
    df = df[["open", "high", "low", "close", "volume"]].copy()

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    df.index.name = "datetime"
    return df


def _filter_regular_hours(prices: pd.DataFrame) -> pd.DataFrame:
    et = prices.index.tz_convert("America/New_York")
    mask = (et.time >= pd.Timestamp(REGULAR_OPEN_ET).time()) & (
        et.time < pd.Timestamp(REGULAR_CLOSE_ET).time()
    )
    mask &= et.weekday < 5
    return prices.loc[mask]


def load_minute_prices(
    ticker: str = "NVDA",
    days_back: int = 29,
    cache: bool = True,
) -> pd.DataFrame:
    """
    Load 1-minute bars for the last `days_back` days.
    yfinance limits each 1m request to 8 days, so this fetches in 7-day chunks
    and concatenates. Max lookback is ~30 days.
    Returns regular-hours-only bars indexed in UTC.
    """
    cache_path = DATA_DIR / f"prices_{ticker}_1m_{days_back}d.parquet"
    if cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days_back)

    chunks: list[pd.DataFrame] = []
    chunk_end = end
    while chunk_end > start:
        chunk_start = max(chunk_end - timedelta(days=7), start)
        raw = yf.download(
            tickers=ticker,
            start=chunk_start.strftime("%Y-%m-%d"),
            end=chunk_end.strftime("%Y-%m-%d"),
            interval="1m",
            prepost=False,
            auto_adjust=False,
            progress=False,
            threads=False,
        )
        if not raw.empty:
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            raw = raw.rename(columns=str.lower)
            raw = raw[["open", "high", "low", "close", "volume"]].copy()
            if raw.index.tz is None:
                raw.index = raw.index.tz_localize("UTC")
            else:
                raw.index = raw.index.tz_convert("UTC")
            raw.index.name = "datetime"
            chunks.append(raw)
        chunk_end = chunk_start
        time.sleep(0.3)

    if not chunks:
        raise RuntimeError(f"yfinance returned no 1m data for {ticker} over last {days_back} days")

    df = pd.concat(chunks).sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df = _filter_regular_hours(df)

    if cache:
        df.to_parquet(cache_path)
    return df


def load_hourly_prices(
    ticker: str = "NVDA",
    period: str = "730d",
    cache: bool = True,
) -> pd.DataFrame:
    """
    Load 1-hour bars for the last `period` (max ~730d on yfinance).
    Returns regular-hours-only bars indexed in UTC.
    """
    cache_path = DATA_DIR / f"prices_{ticker}_1h_{period}.parquet"
    if cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    df = _download_prices(ticker, interval="1h", period=period)
    df = _filter_regular_hours(df)

    if cache:
        df.to_parquet(cache_path)
    return df


def load_daily_prices(
    ticker: str = "NVDA",
    start: str | None = None,
    end: str | None = None,
    cache: bool = True,
) -> pd.DataFrame:
    """Used by the buy-and-hold benchmark."""
    cache_path = DATA_DIR / f"prices_{ticker}_1d_{start}_{end}.parquet"
    if cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    df = yf.download(
        ticker, start=start, end=end, interval="1d",
        auto_adjust=False, progress=False, threads=False,
    )
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)
    df = df[["open", "high", "low", "close", "volume"]].copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index.name = "datetime"

    if cache:
        df.to_parquet(cache_path)
    return df


# ── News (Finnhub) ────────────────────────────────────────────────────

def _get_finnhub_key() -> str:
    load_dotenv()
    key = os.environ.get("FINNHUB_API_KEY", "").strip()
    if not key or key == "your_finnhub_api_key_here":
        raise RuntimeError(
            "FINNHUB_API_KEY missing. Copy .env.example to .env and set your key."
        )
    return key


def _fetch_news_one_day(ticker: str, day: datetime, key: str) -> list[dict]:
    day_str = day.strftime("%Y-%m-%d")
    r = requests.get(
        f"{FINNHUB_BASE}/company-news",
        params={"symbol": ticker, "from": day_str, "to": day_str, "token": key},
        timeout=30,
    )
    r.raise_for_status()
    return r.json() or []


def load_news(
    ticker: str = "NVDA",
    start: str | datetime | None = None,
    end: str | datetime | None = None,
    cache: bool = True,
    sleep_between_requests: float = 0.05,
) -> pd.DataFrame:
    """
    Download Finnhub company-news between [start, end] (UTC dates).

    Finnhub free tier limits company-news to roughly the last 12 months and
    enforces per-day requests. This iterates day-by-day and concatenates.
    Returns a DataFrame [datetime (UTC), headline, summary, source, url].
    """
    if end is None:
        end = datetime.now(timezone.utc)
    if start is None:
        start = end - timedelta(days=365)

    if isinstance(start, str):
        start = pd.Timestamp(start, tz="UTC").to_pydatetime()
    if isinstance(end, str):
        end = pd.Timestamp(end, tz="UTC").to_pydatetime()

    cache_path = (
        DATA_DIR / f"news_{ticker}_{start.date()}_{end.date()}.parquet"
    )
    if cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    key = _get_finnhub_key()
    all_rows: list[dict] = []

    day = datetime(start.year, start.month, start.day, tzinfo=timezone.utc)
    end_day = datetime(end.year, end.month, end.day, tzinfo=timezone.utc)

    while day <= end_day:
        try:
            items = _fetch_news_one_day(ticker, day, key)
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 429:
                time.sleep(2.0)
                continue
            raise
        for it in items:
            all_rows.append({
                "datetime": pd.Timestamp(it["datetime"], unit="s", tz="UTC"),
                "headline": (it.get("headline") or "").strip(),
                "summary":  (it.get("summary")  or "").strip(),
                "source":   it.get("source", ""),
                "url":      it.get("url", ""),
            })
        day += timedelta(days=1)
        time.sleep(sleep_between_requests)

    df = pd.DataFrame(all_rows)
    if df.empty:
        df = pd.DataFrame(columns=["datetime", "headline", "summary", "source", "url"])

    df = (
        df.dropna(subset=["headline"])
          .loc[df["headline"].astype(bool)]
          .sort_values("datetime")
          .reset_index(drop=True)
    )

    df = _drop_duplicate_headlines(df, window_minutes=5)

    if cache:
        df.to_parquet(cache_path)
    return df


def _drop_duplicate_headlines(news: pd.DataFrame, window_minutes: int = 5) -> pd.DataFrame:
    """Same headline within `window_minutes` is treated as the same story."""
    if news.empty:
        return news
    news = news.copy()
    news["bucket"] = news["datetime"].dt.floor(f"{window_minutes}min")
    news = news.drop_duplicates(subset=["bucket", "headline"], keep="first")
    return news.drop(columns="bucket").reset_index(drop=True)


def filter_news_to_regular_hours(news: pd.DataFrame) -> pd.DataFrame:
    """Keep only news whose timestamp falls inside US regular trading hours."""
    if news.empty:
        return news
    et = news["datetime"].dt.tz_convert("America/New_York")
    mask = (et.dt.time >= pd.Timestamp(REGULAR_OPEN_ET).time()) & (
        et.dt.time < pd.Timestamp(REGULAR_CLOSE_ET).time()
    )
    mask &= et.dt.weekday < 5
    return news.loc[mask].reset_index(drop=True)
