"""Align filing-dated fundamentals to decision dates.

Earnings yield and book-to-market use the close on the decision date and the
share count from the latest filing already public that day. A filing dated
tomorrow does not change today's feature.
"""

from __future__ import annotations

import pandas as pd

FUNDAMENTAL_COLUMNS = [
    "earnings_yield",
    "revenue_growth_yoy",
    "gross_margin",
    "accruals",
    "book_to_market",
]


def attach_fundamentals(frame: pd.DataFrame, filings: pd.DataFrame, close: pd.Series | None = None) -> pd.DataFrame:
    """Add fundamental columns. ``frame`` has ``date`` and ``ticker``.

    ``filings`` has ``ticker``, ``filed``, and the statement fields from
    ``filing_features``. ``close`` is optional; when omitted, ``frame`` must
    already contain ``close``.
    """
    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
    if close is not None:
        raise ValueError("Pass close on the frame; a single series cannot cover every ticker")
    if "close" not in out.columns:
        out["close"] = pd.NA
    if filings is None or filings.empty:
        for column in FUNDAMENTAL_COLUMNS:
            out[column] = pd.NA
        return out
    facts = filings.copy()
    facts["filed"] = pd.to_datetime(facts["filed"]).astype("datetime64[ns]")
    pieces = []
    for ticker, group in out.groupby("ticker", sort=False):
        mine = facts[facts["ticker"] == ticker].sort_values("filed").drop_duplicates("filed", keep="last")
        if mine.empty:
            pieces.append(group)
            continue
        left = group.sort_values("date")
        right = mine.drop(columns=["ticker"], errors="ignore")
        merged = pd.merge_asof(
            left,
            right,
            left_on="date",
            right_on="filed",
            direction="backward",
        )
        pieces.append(merged)
    combined = pd.concat(pieces, ignore_index=True)
    combined["earnings_yield"] = _yield(combined.get("net_income"), combined.get("shares"), combined.get("close"))
    combined["book_to_market"] = _yield(combined.get("equity"), combined.get("shares"), combined.get("close"))
    for column in FUNDAMENTAL_COLUMNS:
        if column not in combined.columns:
            combined[column] = pd.NA
    return combined


def _yield(numerator, shares, price):
    if numerator is None or shares is None or price is None:
        return pd.NA
    num = pd.to_numeric(numerator, errors="coerce")
    sh = pd.to_numeric(shares, errors="coerce")
    px = pd.to_numeric(price, errors="coerce")
    denom = sh * px
    return num / denom.where(denom > 0)
