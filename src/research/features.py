"""Price and volume features known at the close.

Every column is a backward-looking transform. Nothing here reads a future bar.
Fundamental ratios are intentionally absent: Yahoo's current snapshot is not
the statement that had been published on the decision date.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def price_features(
    close: pd.Series,
    volume: pd.Series,
    benchmark_close: pd.Series,
    high: pd.Series | None = None,
    low: pd.Series | None = None,
) -> pd.DataFrame:
    """Feature row for each session in ``close``.

    Momentum windows follow the evidence that intermediate-horizon past returns
    forecast the next several months (Jegadeesh and Titman 1993; Novy-Marx 2012
    on skipping the most recent month). Trend and volatility features describe
    the same history. Benchmark columns are the market state on that close.
    """
    bench = benchmark_close.reindex(close.index)
    returns = close.pct_change()
    bench_returns = bench.pct_change()
    frame = pd.DataFrame(index=close.index)
    frame["mom_21"] = close / close.shift(21) - 1.0
    frame["mom_63"] = close / close.shift(63) - 1.0
    frame["mom_126"] = close / close.shift(126) - 1.0
    frame["mom_252_21"] = close.shift(21) / close.shift(252) - 1.0
    frame["dist_sma_50"] = close / close.rolling(50).mean() - 1.0
    frame["dist_sma_200"] = close / close.rolling(200).mean() - 1.0
    frame["vol_21"] = returns.rolling(21).std()
    frame["vol_63"] = returns.rolling(63).std()
    frame["dd_63"] = close / close.rolling(63).max() - 1.0
    avg_volume = volume.rolling(21).mean()
    frame["volume_ratio_21"] = volume / avg_volume
    frame["rs_63"] = frame["mom_63"] - (bench / bench.shift(63) - 1.0)
    frame["bench_mom_63"] = bench / bench.shift(63) - 1.0
    frame["bench_vol_21"] = bench_returns.rolling(21).std()
    frame["bench_dd_63"] = bench / bench.rolling(63).max() - 1.0
    if high is not None and low is not None:
        high = high.reindex(close.index)
        low = low.reindex(close.index)
        prior_high = high.shift(1).rolling(20).max()
        prior_low = low.shift(1).rolling(20).min()
        frame["breakout_20"] = close / prior_high - 1.0
        frame["breakdown_20"] = close / prior_low - 1.0
        frame["volume_ratio_20"] = volume / volume.shift(1).rolling(20).mean()
        frame["rsi_14"] = _rsi(close, 14)
        atr = _atr(high, low, close, 14)
        frame["atr_14"] = atr
        frame["atr_rank_100"] = atr.rolling(100).rank(pct=True)
    return frame.replace([np.inf, -np.inf], np.nan)


def _rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    relative = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + relative))
    rsi = rsi.mask((loss == 0) & (gain > 0), 100.0)
    rsi = rsi.mask((loss == 0) & (gain == 0), 50.0)
    return rsi


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int) -> pd.Series:
    previous = close.shift(1)
    true_range = pd.concat(
        [(high - low), (high - previous).abs(), (low - previous).abs()],
        axis=1,
    ).max(axis=1)
    return true_range.rolling(window).mean()


DESK_FEATURE_COLUMNS = [
    "breakout_20",
    "breakdown_20",
    "volume_ratio_20",
    "rsi_14",
    "atr_14",
    "atr_rank_100",
]


FEATURE_COLUMNS = [
    "mom_21",
    "mom_63",
    "mom_126",
    "mom_252_21",
    "dist_sma_50",
    "dist_sma_200",
    "vol_21",
    "vol_63",
    "dd_63",
    "volume_ratio_21",
    "rs_63",
    "bench_mom_63",
    "bench_vol_21",
    "bench_dd_63",
]
