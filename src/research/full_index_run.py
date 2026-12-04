"""Download the full point-in-time index once, then run the frozen study."""

from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

from ..backtest.panel import panel_from_frames
from ..cli import batch_history
from ..universe.sp500 import MembershipTable as _MembershipTable
from .dataset import build_learning_frame
from .full_index import labeled_intervals, member_frame, price_coverage, run_full_index
from .models import evaluate_horizon
from .momentum_variants import GICS_TO_ETF
from .stats import HOLDOUT_START

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache"


def run_saved_study(start: str, end: str, holdout_days: int = 126, include_models: bool = True) -> dict:
    """Prices are cached under data/cache, which is gitignored.

    The comparison window ends on 2026-11-20 so the holdout stays the original
    126 sessions that begin on 2026-05-26. ``holdout_days`` is recorded and is
    not used to move that date.
    """
    intervals, coverage = labeled_intervals()
    tickers = sorted(
        set(intervals["yahoo_ticker"].astype(str)) | {"SPY", *GICS_TO_ETF.values()}
    )
    panel, skipped = _panel(tickers, start, end)
    panel = panel.slice(end="2026-11-20")
    present = [ticker for ticker in panel.tickers if panel.closes[ticker].notna().any()]
    missing_prices = sorted(set(tickers) - set(present))
    panel = panel_from_frames(
        {
            ticker: pd.DataFrame(
                {
                    "Open": panel.opens[ticker],
                    "High": panel.highs[ticker],
                    "Low": panel.lows[ticker],
                    "Close": panel.closes[ticker],
                    "Volume": panel.volumes[ticker],
                }
            ).dropna(subset=["Close"])
            for ticker in present
        },
        calendar="SPY",
    )
    print("running momentum variants", flush=True)
    report = run_full_index(panel, intervals, holdout_start=HOLDOUT_START)
    print("momentum variants finished", flush=True)
    report["coverage"] = coverage
    report["price_coverage"] = price_coverage(
        panel,
        _MembershipTable(intervals),
        ["2016-01-04", "2018-01-03", "2020-01-02", "2024-01-02", "2026-11-20"],
    )
    report["skipped_tickers"] = missing_prices
    report["n_skipped"] = len(missing_prices)
    report["sessions"] = {"start": str(panel.index[0].date()), "end": str(panel.index[-1].date()), "n": int(len(panel.index))}
    report["holdout_days_requested"] = int(holdout_days)
    report["holdout_definition"] = "sessions from 2026-05-26 through 2026-11-20, not used to rank variants"
    _checkpoint(report)
    if include_models:
        print("running price-only models", flush=True)
        try:
            report["price_models"] = _price_models(panel, intervals)
        except Exception as exc:
            report["price_models_error"] = f"{type(exc).__name__}: {exc}"
        _checkpoint(report)
    return report


def _checkpoint(report: dict) -> None:
    import json
    import math
    from pathlib import Path

    def convert(value):
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    destination = Path("output")
    destination.mkdir(exist_ok=True)
    (destination / "full_index_report.json").write_text(json.dumps(convert(report), indent=2, default=str))


def _panel(tickers: list[str], start: str, end: str):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"full_index_ohlcv_{start}_{end}.pkl"
    if path.exists():
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        return payload["panel"], payload["skipped"]
    frames = batch_history(tickers, start, end)
    skipped = sorted(set(tickers) - set(frames))
    if "SPY" not in frames:
        raise RuntimeError("SPY download failed")
    panel = panel_from_frames(frames, calendar="SPY")
    with path.open("wb") as handle:
        pickle.dump({"panel": panel, "skipped": skipped}, handle)
    return panel, skipped


def _price_models(panel, intervals) -> dict:
    """Price-only ridge, momentum, and logistic on the full index.

    The boosted tree is not refit here. The sector study already ran it, and
    a tree on every purged fold of the full index is a separate, longer job.
    """
    membership = _MembershipTable(intervals)
    names = [ticker for ticker in panel.tickers if ticker not in {"SPY", *GICS_TO_ETF.values()}]
    member = member_frame(panel, membership, names)
    member = member.copy()
    member.index.name = "date"
    long = member.reset_index().melt(id_vars="date", var_name="ticker", value_name="member")
    allowed = long[long["member"].astype(bool)][["date", "ticker"]]
    allowed["date"] = pd.to_datetime(allowed["date"])
    out = {}
    for horizon in (21, 42, 63):
        frame = build_learning_frame(panel, names, horizon, member_on=None)
        frame = frame.merge(allowed, on=["date", "ticker"], how="inner")
        report = evaluate_horizon(frame, panel.index, horizon, include_tree=False)
        out[str(horizon)] = {
            "selected_model": report.selected_model,
            "validation": report.validation,
            "holdout": report.holdout,
            "notes": report.notes,
        }
    return out
