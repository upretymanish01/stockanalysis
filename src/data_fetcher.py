"""Data fetching utilities for stock analysis."""

import logging

import numpy as np
import yfinance as yf
import pandas as pd
from typing import Optional

logger = logging.getLogger(__name__)


def fetch_price_history(
    ticker: str,
    period: str = "1y",
    interval: str = "1d",
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fetch historical price data for a ticker.

    Args:
        ticker: Stock symbol (e.g. 'AAPL')
        period: Valid periods: 1d,5d,1mo,3mo,6mo,1y,2y,5y,10y,ytd,max.
            Ignored when start or end is set.
        interval: Valid intervals: 1m,2m,5m,15m,30m,60m,90m,1h,1d,5d,1wk,1mo,3mo
        start: Inclusive range start (YYYY-MM-DD). Uses the provider's range
            query instead of period.
        end: Exclusive range end, matching yfinance. Pass the day after the
            last session you want.

    Returns:
        DataFrame with OHLCV data. Empty when the provider returns nothing.
        Failures are logged; exceptions are logged and re-raised.
    """
    kwargs = {"interval": interval}
    if start is not None or end is not None:
        if start is not None:
            kwargs["start"] = start
        if end is not None:
            kwargs["end"] = end
    else:
        kwargs["period"] = period
    try:
        stock = yf.Ticker(ticker)
        df = stock.history(**kwargs)
    except Exception as exc:
        logger.warning(
            "Price fetch failed for %s (period=%s, interval=%s, start=%s, end=%s): %s",
            ticker,
            period,
            interval,
            start,
            end,
            exc,
        )
        raise

    if df is None or df.empty:
        logger.warning(
            "No price data for %s (period=%s, interval=%s)",
            ticker,
            period,
            interval,
        )
        return pd.DataFrame() if df is None else df
    if interval != "1d" or "Close" not in df.columns:
        return df
    close = pd.to_numeric(df["Close"], errors="coerce")
    official = None
    if not np.isfinite(close.to_numpy(dtype=float)).all():
        official = _official_previous_close(stock)
    return finalize_daily_bars(df, official_close=official)


def finalize_daily_bars(
    df: pd.DataFrame,
    official_close: float | None = None,
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Drop partial sessions. Fill a completed session's blank close from the official print.

    A bar dated on the calendar day of `now` whose Close is blank is an
    unfinished session and is dropped. A bar dated before that day with a
    blank Close is filled from `official_close` when that value is finite.
    Any other blank Close is dropped.
    """
    if df is None or df.empty or "Close" not in df.columns:
        return df
    out = df.copy()
    close = pd.to_numeric(out["Close"], errors="coerce")
    stamp = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="America/New_York")
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("America/New_York")
    today = pd.Timestamp(stamp.normalize().tz_localize(None))
    index = pd.to_datetime(out.index)
    if getattr(index, "tz", None) is not None:
        index = index.tz_convert("America/New_York").tz_localize(None)
    out.index = index
    dates = index.normalize()
    values = np.array(close.to_numpy(dtype=float), dtype=float, copy=True)
    missing = ~np.isfinite(values)
    if official_close is not None and np.isfinite(official_close) and missing.any():
        completed = missing & (dates < today)
        if completed.any():
            last = int(np.flatnonzero(completed)[-1])
            values[last] = float(official_close)
            missing = ~np.isfinite(values)
    out["Close"] = values
    return out.loc[~missing].copy()


def _official_previous_close(stock) -> float | None:
    info = getattr(stock, "fast_info", None)
    if info is None:
        return None
    try:
        raw = info.get("previousClose") if hasattr(info, "get") else None
    except Exception:
        logger.warning("official close lookup failed")
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def fetch_info(ticker: str) -> dict:
    """Fetch basic company info."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
    except Exception as exc:
        logger.warning("Info fetch failed for %s: %s", ticker, exc)
        raise
    if not info:
        logger.warning("No company info for %s", ticker)
        return {}
    return info
