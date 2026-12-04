"""Daily markdown report. It describes the latest bar. It does not place orders."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .backtest.engine import decision_dates
from .backtest.panel import PricePanel
from .charts import chart_levels, render_chart
from .research.momentum_variants import DEFAULT_VARIANT, LOOKBACK, TREND, build_variant_weights


def market_regime(close: pd.Series, window: int = 200) -> dict:
    series = close.dropna().astype(float)
    if series.empty:
        return {"close": float("nan"), "sma200": float("nan"), "above": False, "sma_available": False}
    sma = series.rolling(window).mean()
    latest = float(series.iloc[-1])
    average = float(sma.iloc[-1]) if np.isfinite(sma.iloc[-1]) else float("nan")
    return {
        "close": latest,
        "sma200": average,
        "above": bool(np.isfinite(average) and latest > average),
        "sma_available": bool(np.isfinite(average)),
    }


def write_daily_report(
    panel: PricePanel,
    member: pd.DataFrame,
    sectors: dict[str, str],
    output_dir: str | Path,
    as_of: pd.Timestamp | None = None,
    fundamentals: pd.DataFrame | None = None,
    top_n: int = 20,
    chart_limit: int = 8,
) -> Path:
    """Write ``reports/YYYY-MM-DD.md`` and charts for the watchlist."""
    stamp = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp(panel.index[-1])
    stamp = stamp.normalize()
    view = panel.through(stamp)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    regimes = {}
    for ticker in ("SPY", "XLK"):
        if ticker in view.closes.columns:
            regimes[ticker] = market_regime(view.closes[ticker])
    names = [ticker for ticker in view.tickers if ticker not in {"SPY", "XLK"} and not str(ticker).startswith("XL")]
    dates = decision_dates(view.index, "monthly", warmup=min(LOOKBACK, max(len(view.index) - 2, 0)))
    if len(dates) == 0 and len(view.index) > 2:
        dates = pd.DatetimeIndex([view.index[-2]])
    weights, _stats = build_variant_weights(
        view.closes[names],
        view.volumes[names],
        dates[-1:],
        member.reindex(index=view.index, columns=names).fillna(False),
        sectors,
        DEFAULT_VARIANT if DEFAULT_VARIANT != "regime_filter" else "baseline_12_1",
        view.closes["SPY"] if "SPY" in view.closes.columns else view.closes[names[0]],
        view.closes[[c for c in view.closes.columns if c.startswith("XL")]],
        top_n=top_n,
    )
    ranked = []
    if not weights.empty:
        last = weights[weights["date"] == weights["date"].max()].sort_values("weight", ascending=False)
        ranked = last["ticker"].tolist()
    buckets = _quality_buckets(view, names, member, fundamentals, stamp)
    watch = []
    for ticker in ranked[:top_n]:
        frame = _ohlcv(view, ticker)
        levels = chart_levels(frame)
        watch.append({"ticker": ticker, **levels})
    chart_dir = out / "charts"
    written = []
    for item in watch[:chart_limit]:
        destination = chart_dir / f"{item['ticker']}.png"
        render_chart(_ohlcv(view, item["ticker"]), destination, item["ticker"])
        written.append(destination.name)
    path = out / f"{stamp.strftime('%Y-%m-%d')}.md"
    path.write_text(_markdown(stamp, regimes, ranked, buckets, watch, written, DEFAULT_VARIANT))
    return path


def _ohlcv(panel: PricePanel, ticker: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Open": panel.opens[ticker],
            "High": panel.highs[ticker],
            "Low": panel.lows[ticker],
            "Close": panel.closes[ticker],
            "Volume": panel.volumes[ticker],
        }
    ).dropna(subset=["Close"])


def _quality_buckets(panel, names, member, fundamentals, stamp) -> dict:
    close = panel.closes[names]
    if stamp not in close.index or len(close) < 6:
        return {"strong_fundamentals": [], "below_sma200": [], "reclaimed_sma200": [], "fundamentals_note": "not enough bars"}
    latest = close.loc[stamp]
    sma = close.rolling(TREND).mean().loc[stamp]
    in_index = member.reindex(index=[stamp], columns=names).fillna(False).iloc[0].astype(bool)
    below = latest.index[(in_index.reindex(latest.index).fillna(False)) & (latest < sma)].tolist()
    prior = close.shift(5).loc[stamp]
    prior_sma = close.rolling(TREND).mean().shift(5).loc[stamp]
    reclaimed = latest.index[
        in_index.reindex(latest.index).fillna(False)
        & (latest > sma)
        & (prior <= prior_sma)
    ].tolist()
    strong = []
    note = "no fundamental cache for this report"
    if fundamentals is not None and not fundamentals.empty and {"earnings_yield", "gross_margin", "ticker"}.issubset(fundamentals.columns):
        known = fundamentals.copy()
        if "filed" in known.columns:
            known = known[pd.to_datetime(known["filed"]) <= stamp].sort_values("filed")
            known = known.groupby("ticker").tail(1)
        usable = known.dropna(subset=["earnings_yield", "gross_margin"])
        if not usable.empty:
            ey = float(usable["earnings_yield"].median())
            gm = float(usable["gross_margin"].median())
            picked = usable[(usable["earnings_yield"] > ey) & (usable["gross_margin"] > gm)]
            strong = picked["ticker"].astype(str).tolist()
            note = "strong means earnings yield and gross margin both above the median of the latest filing already public"
    return {
        "strong_fundamentals": strong[:20],
        "below_sma200": [str(t) for t in below[:20]],
        "reclaimed_sma200": [str(t) for t in reclaimed[:20]],
        "fundamentals_note": note,
    }


def _markdown(stamp, regimes, ranked, buckets, watch, charts, variant) -> str:
    lines = [
        f"# Daily report {stamp.strftime('%Y-%m-%d')}",
        "",
        "Research output only. This file does not send orders.",
        "",
        f"Momentum list uses `{variant}`.",
        "",
        "## Market regime",
        "",
    ]
    for ticker, row in regimes.items():
        if row["sma_available"]:
            state = "above" if row["above"] else "below"
            lines.append(f"- {ticker} close {row['close']:.2f} is {state} its 200-day average {row['sma200']:.2f}.")
        else:
            lines.append(f"- {ticker} close {row['close']:.2f}; 200-day average is not available yet.")
    lines += ["", "## Momentum top", ""]
    lines.append(", ".join(ranked) if ranked else "No eligible names.")
    lines += ["", "## Quality buckets", "", buckets["fundamentals_note"], ""]
    lines.append("Strong fundamentals: " + (", ".join(buckets["strong_fundamentals"]) or "none"))
    lines.append("")
    lines.append("Below the 200-day average: " + (", ".join(buckets["below_sma200"]) or "none"))
    lines.append("")
    lines.append("Reclaimed the 200-day average in the last 5 sessions: " + (", ".join(buckets["reclaimed_sma200"]) or "none"))
    lines += ["", "## Watchlist", ""]
    if not watch:
        lines.append("No names.")
    for item in watch:
        lines.append(
            f"- {item['ticker']}: last {item['last_close']:.2f}, "
            f"entry (prior 20-session high) {_fmt(item['breakout'])}, "
            f"stop (prior 20-session low) {_fmt(item['stop'])}, "
            f"trend {'on' if item['trend_on'] else 'off'}"
        )
    if charts:
        lines += ["", "## Charts", ""]
        for name in charts:
            lines.append(f"- charts/{name}")
    lines.append("")
    return "\n".join(lines)


def _fmt(value: float) -> str:
    return f"{value:.2f}" if np.isfinite(value) else "n/a"
