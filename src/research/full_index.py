"""Full point-in-time index study: sector labels, momentum variants, and IC.

The holdout that starts on 2026-05-26 is scored inside ``run_variant_study``
after walk-forward Sharpes are computed. This module does not retune the gate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..backtest.engine import BacktestConfig, run_backtest
from ..backtest.metrics import compute_metrics
from ..backtest.panel import PricePanel
from ..backtest.strategies import BuyAndHold
from ..universe.sic import apply_sic_sectors
from ..universe.sp500 import MembershipTable
from .momentum_variants import GICS_TO_ETF, run_variant_study
from .stats import HOLDOUT_START, bootstrap_mean_ci

ROOT = Path(__file__).resolve().parents[2]


def labeled_intervals(path: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Membership with blank sectors filled from the SIC table when that file exists."""
    csv_path = path or (ROOT / "data" / "universe" / "sp500_membership.csv")
    intervals = pd.read_csv(csv_path, dtype=str)
    before = int((intervals["sector"].fillna("").str.strip() == "").sum())
    sic_path = csv_path.parent / "sic_sectors.csv"
    used = False
    if sic_path.exists():
        intervals = apply_sic_sectors(intervals, pd.read_csv(sic_path, dtype=str))
        used = True
    after = int((intervals["sector"].fillna("").str.strip() == "").sum())
    tickers = intervals.loc[intervals["sector"].fillna("").str.strip() == "", "ticker"]
    return intervals, {
        "sic_table_used": used,
        "blank_sector_rows_before": before,
        "blank_sector_rows_after": after,
        "tickers_still_unlabeled": sorted(set(tickers.astype(str))),
    }


def sector_map(intervals: pd.DataFrame) -> dict[str, str]:
    mapping = {}
    for _, row in intervals.iterrows():
        sector = str(row.get("sector") or "").strip()
        if sector:
            mapping[str(row["yahoo_ticker"])] = sector
    return mapping


def member_frame(panel: PricePanel, membership: MembershipTable, tickers: list[str]) -> pd.DataFrame:
    dates = panel.index
    sample = list(dates.to_series().groupby([dates.year, dates.month]).tail(1).index)
    rows = []
    for stamp in sample:
        names = set(membership.members_on(stamp))
        rows.append([ticker in names for ticker in tickers])
    sparse = pd.DataFrame(rows, index=pd.DatetimeIndex(sample), columns=tickers)
    return sparse.reindex(panel.index).ffill().fillna(False)


def price_coverage(panel: PricePanel, membership: MembershipTable, dates: list[str]) -> list[dict]:
    """How many index members have a price on sample dates. Missing prices stay counted."""
    rows = []
    for text in dates:
        stamp = pd.Timestamp(text)
        sessions = panel.index[panel.index <= stamp]
        session = sessions[-1] if len(sessions) else None
        members = membership.members_on(stamp)
        have = 0
        for ticker in members:
            if session is None or ticker not in panel.closes.columns:
                continue
            value = panel.closes.at[session, ticker]
            if pd.notna(value):
                have += 1
        rows.append({"date": text, "members": len(members), "with_price": have, "missing_price": len(members) - have})
    return rows


def run_full_index(
    panel: PricePanel,
    intervals: pd.DataFrame,
    holdout_start: str = HOLDOUT_START,
) -> dict:
    membership = MembershipTable(intervals)
    sectors = sector_map(intervals)
    names = [ticker for ticker in panel.tickers if ticker not in {"SPY", *GICS_TO_ETF.values()}]
    member = member_frame(panel, membership, names)
    cutoff = pd.Timestamp(holdout_start)
    study = run_variant_study(panel, member, sectors, cutoff)
    study["regimes"] = {}
    # Regime splits use the baseline book, which is the comparison, and the
    # promoted book when one exists. Returns are rebuilt from the stored metrics
    # window by rerunning is unnecessary: regime_performance needs the series.
    benchmarks = _benchmarks(panel, cutoff)
    ic = momentum_rank_ic(panel, member, names, cutoff)
    return {
        "variants": study,
        "benchmarks": benchmarks,
        "momentum_ic": ic,
        "n_names": len(names),
        "holdout_start": str(cutoff.date()),
    }


def momentum_rank_ic(
    panel: PricePanel,
    member: pd.DataFrame,
    names: list[str],
    cutoff: pd.Timestamp,
) -> dict:
    """Daily Spearman IC of 12-1 momentum versus the next 21-session open-to-open return."""
    closes = panel.closes[names]
    opens = panel.opens[names]
    score = closes.shift(21) / closes.shift(252) - 1.0
    forward = opens.shift(-22) / opens.shift(-1) - 1.0 - 0.0012
    flags = member.reindex(index=closes.index, columns=names).fillna(False)
    pre = []
    post = []
    for stamp in closes.index:
        if stamp not in score.index:
            continue
        both = pd.DataFrame({"score": score.loc[stamp], "forward": forward.loc[stamp], "member": flags.loc[stamp]})
        both = both[both["member"].astype(bool)].dropna()
        if len(both) < 5:
            continue
        value = float(both["score"].corr(both["forward"], method="spearman"))
        if not np.isfinite(value):
            continue
        if stamp < cutoff:
            pre.append(value)
        else:
            post.append(value)
    return {
        "pre_holdout": bootstrap_mean_ci(pd.Series(pre), n_boot=400, seed=0),
        "holdout": bootstrap_mean_ci(pd.Series(post), n_boot=400, seed=1),
        "label": "open[t+22]/open[t+1] - 1 - 12 bps, ranked by close[t-21]/close[t-252] - 1",
    }


def _benchmarks(panel: PricePanel, cutoff: pd.Timestamp) -> dict:
    config = BacktestConfig(rebalance="monthly", commission_bps=1.0, slippage_bps=5.0)
    out = {}
    for ticker in ("SPY", "XLK"):
        if ticker not in panel.tickers:
            continue
        benchmark = BuyAndHold(ticker)
        benchmark.warmup = 252
        result = run_backtest(panel, benchmark, config, sample="benchmark")
        post = result.equity.loc[result.equity.index >= cutoff]
        window = compute_metrics(post, float("nan"), float("nan"), 0) if len(post) > 2 else {}
        out[ticker] = {
            "full": result.metrics,
            "holdout": window,
        }
    return out
