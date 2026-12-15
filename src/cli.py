"""Chart and daily-report commands. No order routing.

    python -m src.cli chart TSLA
    python -m src.cli report --output reports
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from .charts import render_chart
from .data_fetcher import fetch_price_history, finalize_daily_bars


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Charts and the daily research report")
    sub = parser.add_subparsers(dest="command", required=True)
    chart = sub.add_parser("chart", help="Write a PNG for one ticker")
    chart.add_argument("ticker")
    chart.add_argument("--output", default="reports/charts")
    chart.add_argument("--start", default=None)
    chart.add_argument("--end", default=None)
    chart.add_argument("--period", default="2y")
    report = sub.add_parser("report", help="Write the daily markdown report")
    report.add_argument("--output", default="reports")
    report.add_argument("--start", default="2024-01-01")
    report.add_argument("--end", default=None)
    args = parser.parse_args(argv)
    if args.command == "chart":
        frame = fetch_price_history(args.ticker, period=args.period, start=args.start, end=args.end)
        if frame is None or frame.empty:
            raise SystemExit(f"no prices for {args.ticker}")
        path = Path(args.output) / f"{args.ticker.upper()}.png"
        render_chart(frame, path, args.ticker.upper())
        print(path)
        return 0
    from .report_live import write_live_report

    path = write_live_report(args.output, start=args.start, end=args.end)
    print(path)
    return 0


def batch_history(tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    """Download many tickers. Failures are omitted and listed by the caller."""
    import yfinance as yf

    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    frames: dict[str, pd.DataFrame] = {}
    chunk = 40
    for offset in range(0, len(tickers), chunk):
        group = tickers[offset : offset + chunk]
        try:
            raw = yf.download(
                group,
                start=start,
                end=end_exclusive,
                auto_adjust=True,
                group_by="ticker",
                threads=True,
                progress=False,
            )
        except Exception:
            for ticker in group:
                try:
                    one = fetch_price_history(ticker, start=start, end=end_exclusive)
                except Exception:
                    continue
                if one is not None and not one.empty:
                    frames[ticker] = one
            continue
        if raw is None or raw.empty:
            continue
        for ticker in group:
            frame = _extract(raw, ticker, len(group) == 1)
            if frame is None or frame.empty:
                continue
            cleaned = finalize_daily_bars(frame)
            if cleaned is None or cleaned.empty or "Close" not in cleaned.columns:
                continue
            if not pd.to_numeric(cleaned["Close"], errors="coerce").notna().any():
                continue
            frames[ticker] = cleaned
        time.sleep(0.2)
    return frames


def _extract(raw: pd.DataFrame, ticker: str, single: bool) -> pd.DataFrame | None:
    if single and not isinstance(raw.columns, pd.MultiIndex):
        return raw
    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0)
        level1 = raw.columns.get_level_values(1)
        if ticker in level0:
            return raw[ticker]
        if ticker in level1:
            return raw.xs(ticker, axis=1, level=1)
    return None


if __name__ == "__main__":
    raise SystemExit(main())
