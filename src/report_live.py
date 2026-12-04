"""Download the current point-in-time members and write the daily report."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .backtest.panel import panel_from_frames
from .cli import batch_history
from .report import write_daily_report
from .research.momentum_variants import GICS_TO_ETF
from .universe.sic import apply_sic_sectors
from .universe.sp500 import MembershipTable

ROOT = Path(__file__).resolve().parents[1]


def write_live_report(output: str, start: str, end: str | None = None) -> Path:
    intervals = pd.read_csv(ROOT / "data" / "universe" / "sp500_membership.csv", dtype=str)
    sic_path = ROOT / "data" / "universe" / "sic_sectors.csv"
    if sic_path.exists():
        intervals = apply_sic_sectors(intervals, pd.read_csv(sic_path, dtype=str))
    membership = MembershipTable(intervals)
    as_of = pd.Timestamp(end) if end else pd.Timestamp.today().normalize()
    members = membership.members_on(as_of)
    tickers = sorted(set(members) | {"SPY", "XLK", *GICS_TO_ETF.values()})
    frames = batch_history(tickers, start, as_of.strftime("%Y-%m-%d"))
    if "SPY" not in frames:
        raise RuntimeError("SPY download failed; the report needs it for the regime")
    panel = panel_from_frames(frames, calendar="SPY")
    sectors = {}
    for _, row in intervals.iterrows():
        sector = str(row.get("sector") or "").strip()
        if sector:
            sectors[str(row["yahoo_ticker"])] = sector
    member = _member_frame(panel, membership)
    return write_daily_report(panel, member, sectors, output, as_of=panel.index[-1])


def _member_frame(panel, membership) -> pd.DataFrame:
    dates = panel.index
    columns = panel.tickers
    # Membership changes slowly. Sample month-ends and the last bar, then
    # forward-fill so a name is not marked in on days we did not check.
    sample = list(dates.to_series().groupby([dates.year, dates.month]).tail(1).index)
    if dates[-1] not in sample:
        sample.append(dates[-1])
    built = []
    index = []
    for stamp in sample:
        names = set(membership.members_on(stamp))
        built.append([ticker in names for ticker in columns])
        index.append(stamp)
    sparse = pd.DataFrame(built, index=pd.DatetimeIndex(index), columns=columns)
    return sparse.reindex(dates).ffill().fillna(False)
