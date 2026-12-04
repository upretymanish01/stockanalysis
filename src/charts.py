"""Price charts with moving averages, swings, volume, and RSI.

Short histories still plot. A 200-day average is omitted until 200 bars exist,
and the chart says so. Swing levels are only those confirmed by later bars.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .backtest.strategies import _rsi


def confirmed_swings(high: pd.Series, low: pd.Series, width: int = 5) -> tuple[pd.Series, pd.Series]:
    """Swing highs and lows that have ``width`` bars on both sides.

    The last ``width`` bars are not treated as confirmed levels.
    """
    highs = high.astype(float)
    lows = low.astype(float)
    swing_high = pd.Series(np.nan, index=highs.index, dtype=float)
    swing_low = pd.Series(np.nan, index=lows.index, dtype=float)
    values_h = highs.to_numpy()
    values_l = lows.to_numpy()
    n = len(highs)
    for i in range(width, n - width):
        window_h = values_h[i - width : i + width + 1]
        window_l = values_l[i - width : i + width + 1]
        if np.isfinite(values_h[i]) and values_h[i] == np.nanmax(window_h):
            swing_high.iloc[i] = values_h[i]
        if np.isfinite(values_l[i]) and values_l[i] == np.nanmin(window_l):
            swing_low.iloc[i] = values_l[i]
    return swing_high, swing_low


def chart_levels(ohlcv: pd.DataFrame) -> dict:
    """Support, resistance, 52-week range, and the latest trend/breakout flags."""
    close = pd.to_numeric(ohlcv["Close"], errors="coerce")
    high = pd.to_numeric(ohlcv.get("High", close), errors="coerce")
    low = pd.to_numeric(ohlcv.get("Low", close), errors="coerce")
    volume = pd.to_numeric(ohlcv.get("Volume", pd.Series(np.nan, index=close.index)), errors="coerce")
    swing_high, swing_low = confirmed_swings(high, low)
    recent_high = swing_high.dropna()
    recent_low = swing_low.dropna()
    resistance = float(recent_high.iloc[-1]) if len(recent_high) else float("nan")
    support = float(recent_low.iloc[-1]) if len(recent_low) else float("nan")
    year = close.tail(252)
    sma200 = close.rolling(200).mean()
    latest = float(close.iloc[-1]) if len(close) else float("nan")
    trend_value = float(sma200.iloc[-1]) if sma200.notna().any() else float("nan")
    prior_high = high.shift(1).rolling(20).max()
    prior_low = low.shift(1).rolling(20).min()
    return {
        "support": support,
        "resistance": resistance,
        "high_52w": float(year.max()) if len(year) else float("nan"),
        "low_52w": float(year.min()) if len(year) else float("nan"),
        "sma200_available": bool(sma200.notna().any()),
        "trend_on": bool(np.isfinite(latest) and np.isfinite(trend_value) and latest > trend_value),
        "breakout": float(prior_high.iloc[-1]) if len(prior_high) else float("nan"),
        "stop": float(prior_low.iloc[-1]) if len(prior_low) else float("nan"),
        "bars": int(close.notna().sum()),
        "last_close": latest,
        "last_volume": float(volume.iloc[-1]) if len(volume) else float("nan"),
    }


def render_chart(ohlcv: pd.DataFrame, path: str | Path, ticker: str) -> Path:
    """Write a PNG. Uses candles when high and low exist, otherwise a close line."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = ohlcv.copy()
    frame.index = pd.to_datetime(frame.index)
    close = pd.to_numeric(frame["Close"], errors="coerce")
    high = pd.to_numeric(frame["High"], errors="coerce") if "High" in frame.columns else close
    low = pd.to_numeric(frame["Low"], errors="coerce") if "Low" in frame.columns else close
    volume = pd.to_numeric(frame["Volume"], errors="coerce") if "Volume" in frame.columns else pd.Series(np.nan, index=frame.index)
    levels = chart_levels(frame.assign(High=high, Low=low, Volume=volume))
    swing_high, swing_low = confirmed_swings(high, low)
    sma = {window: close.rolling(window).mean() for window in (20, 50, 200)}
    rsi = _rsi(close, 14)
    direction = np.sign(close.diff()).fillna(0.0)
    obv = (direction * volume.fillna(0.0)).cumsum()
    vol_avg = volume.rolling(20).mean()

    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1, 1]})
    ax, vol_ax, rsi_ax = axes
    x = np.arange(len(frame))
    if high.notna().any() and low.notna().any() and not high.equals(close):
        for i in range(len(frame)):
            color = "#2ca02c" if close.iloc[i] >= (frame["Open"].iloc[i] if "Open" in frame.columns else close.iloc[i]) else "#d62728"
            ax.vlines(i, low.iloc[i], high.iloc[i], color=color, linewidth=0.6)
            ax.plot([i, i], [min(close.iloc[i], frame["Open"].iloc[i] if "Open" in frame.columns else close.iloc[i]),
                             max(close.iloc[i], frame["Open"].iloc[i] if "Open" in frame.columns else close.iloc[i])],
                    color=color, linewidth=2)
    else:
        ax.plot(x, close.to_numpy(), color="#1f77b4", linewidth=1.0, label="Close")
    colors = {20: "#ff7f0e", 50: "#9467bd", 200: "#8c564b"}
    for window, series in sma.items():
        if series.notna().any():
            ax.plot(x, series.to_numpy(), color=colors[window], linewidth=0.8, label=f"SMA {window}")
    if np.isfinite(levels["high_52w"]):
        ax.axhline(levels["high_52w"], color="#2ca02c", linestyle="--", linewidth=0.7, label="52w high")
    if np.isfinite(levels["low_52w"]):
        ax.axhline(levels["low_52w"], color="#d62728", linestyle="--", linewidth=0.7, label="52w low")
    if np.isfinite(levels["resistance"]):
        ax.axhline(levels["resistance"], color="#7f7f7f", linewidth=0.6, label="Swing resistance")
    if np.isfinite(levels["support"]):
        ax.axhline(levels["support"], color="#17becf", linewidth=0.6, label="Swing support")
    note = "trend filter on" if levels["trend_on"] else "trend filter off"
    if not levels["sma200_available"]:
        note += "; 200-day SMA unavailable"
    if np.isfinite(levels["breakout"]):
        note += f"; breakout {levels['breakout']:.2f}"
    if np.isfinite(levels["stop"]):
        note += f"; stop {levels['stop']:.2f}"
    ax.set_title(f"{ticker}  {note}")
    ax.legend(loc="upper left", fontsize=7, ncol=3)
    ax.scatter(x, swing_high.to_numpy(), s=8, color="#7f7f7f")
    ax.scatter(x, swing_low.to_numpy(), s=8, color="#17becf")

    vol_ax.bar(x, volume.fillna(0).to_numpy(), color="#aec7e8", width=0.8)
    vol_ax.plot(x, vol_avg.to_numpy(), color="#1f77b4", linewidth=0.8, label="Volume 20d")
    if obv.notna().any() and float(np.nanmax(np.abs(obv.to_numpy()))) > 0:
        twin = vol_ax.twinx()
        twin.plot(x, obv.to_numpy(), color="#ff7f0e", linewidth=0.7, label="OBV")
        twin.tick_params(labelsize=7)
    vol_ax.legend(loc="upper left", fontsize=7)
    rsi_ax.plot(x, rsi.to_numpy(), color="#1f77b4", linewidth=0.8)
    rsi_ax.axhline(70, color="#d62728", linewidth=0.5)
    rsi_ax.axhline(30, color="#2ca02c", linewidth=0.5)
    rsi_ax.set_ylim(0, 100)
    rsi_ax.set_ylabel("RSI 14")
    step = max(1, len(x) // 6)
    ax.set_xticks(x[::step])
    ax.set_xticklabels([frame.index[i].strftime("%Y-%m-%d") for i in range(0, len(x), step)], rotation=0, fontsize=7)
    fig.tight_layout()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=100)
    plt.close(fig)
    return destination
