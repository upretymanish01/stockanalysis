"""Purged study on a point-in-time S&P sector subset.

The runnable universe on a date is the cached membership table, further limited
to names whose GICS sector is on the current Wikipedia constituent list. Removed
companies usually have no sector in that table, so they stay in the membership
file and out of this sector run. That gap is counted, not dropped silently.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..backtest.engine import BacktestConfig, run_backtest
from ..backtest.panel import PricePanel, load_yahoo_panel
from ..backtest.strategies import BuyAndHold, MembershipConstrained, MomentumStrategy, ScoreBookStrategy
from .dataset import build_learning_frame
from .features import FEATURE_COLUMNS
from .fundamentals import FUNDAMENTAL_COLUMNS
from .models import evaluate_horizon, mean_daily_feature_ics
from .quality import summarize_prices
from .splits import holdout_start, pre_holdout_train_dates
from ..universe.edgar import annual_statements, filing_features, load_companyfacts
from ..universe.sp500 import SECTORS_TECH_FINANCE_HEALTH, MembershipTable

ROOT = Path(__file__).resolve().parents[2]
MEMBERSHIP_CSV = ROOT / "data" / "universe" / "sp500_membership.csv"
EDGAR_CACHE = ROOT / "data" / "edgar" / "companyfacts"


def load_filings(intervals: pd.DataFrame, cache_dir: Path = EDGAR_CACHE) -> tuple[pd.DataFrame, dict]:
    """Parse cached companyfacts. Tickers with no file or no annual 10-K are counted."""
    sector = intervals[intervals["sector"].isin(SECTORS_TECH_FINANCE_HEALTH)].copy()
    by_cik: dict[str, list[str]] = {}
    for _, row in sector.iterrows():
        cik = str(row["cik"]).zfill(10)
        if not cik.strip("0"):
            continue
        by_cik.setdefault(cik, []).append(str(row["yahoo_ticker"]))
    frames = []
    missing_file = []
    empty_statement = []
    for cik, tickers in sorted(by_cik.items()):
        path = cache_dir / f"{cik}.json"
        if not path.exists():
            missing_file.extend(tickers)
            continue
        annual = annual_statements(load_companyfacts(path))
        features = filing_features(annual)
        if features.empty:
            empty_statement.extend(tickers)
            continue
        for ticker in tickers:
            copy = features.copy()
            copy["ticker"] = ticker
            copy["cik"] = cik
            frames.append(copy)
    filings = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return filings, {
        "ciks": len(by_cik),
        "filings_rows": int(len(filings)),
        "tickers_missing_file": sorted(set(missing_file)),
        "tickers_without_annual_10k": sorted(set(empty_statement)),
    }


def run_pit_study(
    panel: PricePanel,
    membership: MembershipTable,
    intervals: pd.DataFrame,
    filings: pd.DataFrame,
    price_skip: list[str],
    holdout_days: int = 126,
) -> dict:
    sector = intervals[intervals["sector"].isin(SECTORS_TECH_FINANCE_HEALTH)]
    yahoo = sorted(set(sector["yahoo_ticker"].astype(str)) & set(panel.tickers))
    is_member = membership.is_member
    config = BacktestConfig(rebalance="monthly", commission_bps=1.0, slippage_bps=5.0)
    momentum = MembershipConstrained(
        MomentumStrategy(yahoo, top_n=20, sizing="equal", name="momentum_pit_top20"),
        is_member,
        name="momentum_pit_top20",
    )
    books = [
        run_backtest(panel, momentum, config, sample="out_of_sample"),
        run_backtest(panel, BuyAndHold("SPY"), config, sample="benchmark"),
        run_backtest(panel, BuyAndHold("XLK"), config, sample="benchmark"),
    ]
    cutoff = holdout_start(panel.index, holdout_days)
    baseline_rows = []
    final_rows = []
    for result in books:
        baseline_rows.append(result.metrics)
        sliced = result.equity.loc[result.equity.index >= cutoff]
        if len(sliced) >= 3:
            from ..backtest.metrics import compute_metrics
            window = compute_metrics(sliced, float("nan"), float("nan"), 0)
            window["strategy"] = result.name
            window["sample"] = "final_126_sessions"
            final_rows.append(window)

    horizons = []
    for use_fundamentals in (False, True):
        label = "price_and_fundamentals" if use_fundamentals else "price_only"
        columns = list(FEATURE_COLUMNS)
        if use_fundamentals:
            columns = columns + list(FUNDAMENTAL_COLUMNS)
        for horizon in (21, 42, 63):
            frame = build_learning_frame(
                panel,
                yahoo,
                horizon,
                member_on=is_member,
                filings=filings if use_fundamentals else None,
            )
            report = evaluate_horizon(
                frame,
                panel.index,
                horizon,
                holdout_days=holdout_days,
                feature_columns=columns,
            )
            develop = pre_holdout_train_dates(panel.index, horizon, holdout_days)
            holdout_dates = panel.index[panel.index >= cutoff]
            ic_columns = [column for column in columns if column in frame.columns]
            portfolio = _score_portfolio(panel, report, is_member, cutoff)
            horizons.append(
                {
                    "feature_set": label,
                    "horizon": horizon,
                    "selected_model": report.selected_model,
                    "validation": report.validation,
                    "holdout": report.holdout,
                    "feature_ic_development": mean_daily_feature_ics(frame, develop, ic_columns),
                    "feature_ic_holdout": mean_daily_feature_ics(frame, holdout_dates, ic_columns),
                    "portfolio": portfolio,
                    "notes": report.notes,
                }
            )
    unlabeled = sorted(set(intervals.loc[intervals["sector"].fillna("") == "", "ticker"].astype(str)))
    return {
        "universe": {
            "definition": "S&P 500 point-in-time members whose current Wikipedia GICS sector is Information Technology, Financials, or Health Care",
            "sector_tickers": len(yahoo),
            "historical_tickers_without_sector": len(unlabeled),
            "price_fetch_skipped": price_skip,
            "price_fetch_skipped_count": len(price_skip),
        },
        "price_quality": summarize_prices(panel).to_dict(orient="records"),
        "baseline": baseline_rows,
        "final_window": final_rows,
        "holdout_start": str(pd.Timestamp(cutoff).date()),
        "horizons": horizons,
    }


def _score_portfolio(panel, report, is_member, cutoff) -> dict:
    """Monthly top-20 book from out-of-fold and holdout scores. Not a broker."""
    if report.scores is None or report.scores.empty:
        return {}
    column = report.selected_model
    scores = report.scores[["date", "ticker", column]].rename(columns={column: "score"})
    strategy = MembershipConstrained(
        ScoreBookStrategy(scores, top_n=20, min_score=0.0, name=f"{report.selected_model}_top20_h{report.horizon}"),
        is_member,
    )
    first = pd.Timestamp(scores["date"].min())
    result = run_backtest(
        panel,
        strategy,
        BacktestConfig(rebalance="monthly", commission_bps=1.0, slippage_bps=5.0, trade_start=first),
        sample="out_of_sample_scores",
    )
    sliced = result.equity.loc[result.equity.index >= cutoff]
    from ..backtest.metrics import compute_metrics
    holdout = compute_metrics(sliced, float("nan"), float("nan"), 0) if len(sliced) >= 3 else {}
    holdout["sample"] = "holdout"
    return {"full_oos": result.metrics, "holdout": holdout}


def load_sector_panel(start: str, end: str):
    intervals = pd.read_csv(MEMBERSHIP_CSV, dtype=str)
    membership = MembershipTable(intervals)
    sector = intervals[intervals["sector"].isin(SECTORS_TECH_FINANCE_HEALTH)]
    tickers = sorted(set(sector["yahoo_ticker"].astype(str)))
    cache = ROOT / "data" / "cache" / f"sector_panel_ohlcv_{start}_{end}.pkl"
    skipped: list[str] = []
    if cache.exists():
        cached = pd.read_pickle(cache)
        panel = cached["panel"]
        skipped = list(cached["skipped"])
    else:
        panel, skipped = load_yahoo_panel(tickers + ["SPY", "XLK"], start=start, end=end, calendar="SPY")
        cache.parent.mkdir(parents=True, exist_ok=True)
        pd.to_pickle({"panel": panel, "skipped": skipped}, cache)
    filings, filing_report = load_filings(intervals)
    return panel, membership, intervals, filings, skipped, filing_report
