"""Point-in-time S&P 500 membership from a cached constituent table.

The cache is built from Wikipedia's current constituent list and the dated
additions and removals on "Historical components of the S&P 500". A name is a
member on date D only when an interval covers D. Intervals whose start was
never observed in the changes table are marked start_known false; they are
still used, and the gap is reported rather than filled with guesses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

SOURCE_CURRENT = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
SOURCE_CHANGES = "https://en.wikipedia.org/wiki/Historical_components_of_the_S%26P_500"
SECTORS_TECH_FINANCE_HEALTH = ("Information Technology", "Financials", "Health Care")

COLUMNS = [
    "ticker",
    "yahoo_ticker",
    "name",
    "sector",
    "cik",
    "start",
    "end",
    "start_known",
    "source",
    "fetched_on",
]


def yahoo_symbol(ticker: str) -> str:
    """Wikipedia uses BRK.B; Yahoo's daily bars use BRK-B."""
    return str(ticker).strip().replace(".", "-")


def cik_text(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if not text or text.lower() == "nan":
        return ""
    return text.zfill(10)


def build_intervals(
    current: pd.DataFrame,
    changes: pd.DataFrame,
    fetched_on: str,
) -> pd.DataFrame:
    """Turn the two Wikipedia tables into inclusive membership intervals.

    ``current`` columns: Symbol, Security, GICS Sector, Date added, CIK.
    ``changes`` columns: date, add_ticker, rem_ticker, and optional names.
    ``end`` is empty when the name was still a member on ``fetched_on``.
    """
    fetched = pd.Timestamp(fetched_on).normalize()
    meta = {}
    for _, row in current.iterrows():
        ticker = str(row["Symbol"]).strip()
        added = pd.to_datetime(row.get("Date added"), errors="coerce")
        meta[ticker] = {
            "name": row.get("Security"),
            "sector": row.get("GICS Sector"),
            "cik": cik_text(row.get("CIK")),
            "listed_added": None if pd.isna(added) else pd.Timestamp(added).normalize(),
        }

    open_past: dict[str, dict] = {}
    for ticker in meta:
        open_past[ticker] = {
            "ticker": ticker,
            "start": None,
            "end": None,
            "start_known": False,
        }
    finished: list[dict] = []

    events = changes.copy()
    events["date"] = pd.to_datetime(events["date"], errors="coerce")
    events = events.dropna(subset=["date"]).sort_values("date", ascending=False)

    for _, row in events.iterrows():
        when = pd.Timestamp(row["date"]).normalize()
        if when > fetched:
            # A change dated after the snapshot is not applied. The current
            # table is the membership we fetched.
            continue
        added = _clean_ticker(row.get("add_ticker"))
        removed = _clean_ticker(row.get("rem_ticker"))
        if added and added == removed:
            continue
        if added:
            interval = open_past.get(added)
            if interval is not None:
                interval["start"] = when
                interval["start_known"] = True
                finished.append(interval)
                del open_past[added]
            # An addition with no later removal and no current membership is
            # left out. The removal on the same row is still applied.
        if removed:
            open_past[removed] = {
                "ticker": removed,
                "start": None,
                "end": when - pd.Timedelta(days=1),
                "start_known": False,
            }

    finished.extend(open_past.values())
    rows = []
    source = f"{SOURCE_CURRENT} | {SOURCE_CHANGES}"
    for interval in finished:
        ticker = interval["ticker"]
        info = meta.get(ticker, {})
        start = interval["start"]
        start_known = bool(interval["start_known"])
        if start is None and info.get("listed_added") is not None and interval["end"] is None:
            start = info["listed_added"]
            start_known = True
        if start is not None and interval["end"] is not None and start > interval["end"]:
            continue
        rows.append(
            {
                "ticker": ticker,
                "yahoo_ticker": yahoo_symbol(ticker),
                "name": info.get("name") or "",
                "sector": info.get("sector") or "",
                "cik": info.get("cik") or "",
                "start": "" if start is None else pd.Timestamp(start).strftime("%Y-%m-%d"),
                "end": "" if interval["end"] is None else pd.Timestamp(interval["end"]).strftime("%Y-%m-%d"),
                "start_known": start_known,
                "source": source,
                "fetched_on": fetched.strftime("%Y-%m-%d"),
            }
        )
    out = pd.DataFrame(rows, columns=COLUMNS)
    return out.sort_values(["ticker", "start"], kind="mergesort").reset_index(drop=True)


def _clean_ticker(value) -> Optional[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if text.lower() in {"", "nan", "none"}:
        return None
    return text


class MembershipTable:
    """Lookup of who was in the index on a calendar date."""

    def __init__(self, intervals: pd.DataFrame):
        frame = intervals.copy()
        frame["start_ts"] = pd.to_datetime(frame["start"], errors="coerce")
        frame["end_ts"] = pd.to_datetime(frame["end"], errors="coerce")
        self.intervals = frame
        self._by_ticker: dict[str, list[tuple[pd.Timestamp, Optional[pd.Timestamp]]]] = {}
        symbol_col = "yahoo_ticker" if "yahoo_ticker" in frame.columns else "ticker"
        for _, row in frame.iterrows():
            start = row["start_ts"]
            if pd.isna(start):
                start = pd.Timestamp("1900-01-01")
            end = None if pd.isna(row["end_ts"]) else pd.Timestamp(row["end_ts"])
            self._by_ticker.setdefault(str(row[symbol_col]), []).append((start, end))
            if symbol_col != "ticker":
                self._by_ticker.setdefault(str(row["ticker"]), []).append((start, end))

    @classmethod
    def from_csv(cls, path: str | Path) -> "MembershipTable":
        return cls(pd.read_csv(path, dtype=str))

    def is_member(self, ticker: str, when) -> bool:
        stamp = pd.Timestamp(when).normalize()
        for start, end in self._by_ticker.get(str(ticker), []):
            if stamp < start:
                continue
            if end is None or stamp <= end:
                return True
        return False

    def members_on(self, when) -> list[str]:
        stamp = pd.Timestamp(when).normalize()
        names = []
        for ticker, spans in self._by_ticker.items():
            if "." in ticker:
                continue
            for start, end in spans:
                if stamp >= start and (end is None or stamp <= end):
                    names.append(ticker)
                    break
        return sorted(set(names))

    def coverage_report(self, start: str, end: str) -> dict:
        """Count members and how many intervals have an unknown start."""
        dates = pd.bdate_range(start, end, freq="BQE")
        if len(dates) == 0:
            dates = pd.DatetimeIndex([pd.Timestamp(start), pd.Timestamp(end)])
        counts = [len(self.members_on(day)) for day in dates]
        unknown = self.intervals["start_known"].astype(str).str.lower().isin(["false", "0"])
        return {
            "sample_dates": int(len(dates)),
            "min_members": int(min(counts) if counts else 0),
            "max_members": int(max(counts) if counts else 0),
            "median_members": float(pd.Series(counts).median() if counts else 0),
            "intervals": int(len(self.intervals)),
            "intervals_with_unknown_start": int(unknown.sum()),
            "tickers": int(self.intervals["ticker"].nunique()),
        }
