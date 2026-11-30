"""Point-in-time annual fundamentals from SEC companyfacts JSON.

Values are dated by the filing date (`filed`), not the fiscal period end.
A feature is invisible until that filing date. Raw JSON is cached on disk and
is not committed. The SEC asks for a descriptive User-Agent and no more than
10 requests per second; this client stays well under that.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Optional

import pandas as pd

DEFAULT_USER_AGENT = "stockanalysis research (educational cache) research@localhost"
COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"

ANNUAL_TAGS = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    ),
    "gross_profit": ("GrossProfit",),
    "cost_of_revenue": ("CostOfRevenue", "CostOfGoodsAndServicesSold"),
    "net_income": ("NetIncomeLoss",),
    "cfo": ("NetCashProvidedByUsedInOperatingActivities",),
    "assets": ("Assets",),
    "equity": (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ),
    "shares": (
        "CommonStockSharesOutstanding",
        "EntityCommonStockSharesOutstanding",
        "WeightedAverageNumberOfDilutedSharesOutstanding",
    ),
}


def user_agent() -> str:
    return os.environ.get("SEC_USER_AGENT", DEFAULT_USER_AGENT)


def fetch_companyfacts(cik: str, cache_dir: str | Path, pause_seconds: float = 0.15) -> Path:
    """Download one companyfacts file if it is not already cached."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    padded = str(cik).zfill(10)
    path = cache / f"{padded}.json"
    if path.exists() and path.stat().st_size > 0:
        return path
    request = urllib.request.Request(
        COMPANYFACTS_URL.format(cik=padded),
        headers={"User-Agent": user_agent(), "Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        path.write_bytes(response.read())
    time.sleep(pause_seconds)
    return path


def load_companyfacts(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def annual_statements(facts: dict) -> pd.DataFrame:
    """One row per fiscal year, using the earliest filing that reported it.

    Later amendments stay in the timeline: a restatement does not replace the
    original value until the amendment's own filing date.
    """
    gaap = (facts.get("facts") or {}).get("us-gaap") or {}
    collected: dict[str, list[dict]] = {name: [] for name in ANNUAL_TAGS}
    for name, tags in ANNUAL_TAGS.items():
        for tag in tags:
            node = gaap.get(tag)
            if not node:
                continue
            for unit, records in (node.get("units") or {}).items():
                for record in records:
                    if not _is_annual(record, name):
                        continue
                    if str(record.get("form") or "").upper() not in {"10-K", "10-K/A"}:
                        continue
                    collected[name].append(
                        {
                            "end": pd.Timestamp(record["end"]).normalize(),
                            "filed": pd.Timestamp(record["filed"]).normalize(),
                            "value": float(record["val"]),
                            "unit": unit,
                        }
                    )
            if collected[name]:
                break
    if not collected["revenue"] and not collected["net_income"]:
        return pd.DataFrame()
    ends = sorted({row["end"] for rows in collected.values() for row in rows})
    table = []
    for end in ends:
        row = {"end": end}
        filed_candidates = []
        for name, rows in collected.items():
            chosen = _first_filing(rows, end)
            if chosen is None:
                row[name] = None
                continue
            row[name] = chosen["value"]
            filed_candidates.append(chosen["filed"])
        if not filed_candidates:
            continue
        # The statement is available only when every used fact has been filed.
        # Facts missing from this year do not delay the ones that were filed.
        row["filed"] = min(filed_candidates)
        if row.get("gross_profit") is None and row.get("revenue") is not None and row.get("cost_of_revenue") is not None:
            row["gross_profit"] = row["revenue"] - row["cost_of_revenue"]
        table.append(row)
    if not table:
        return pd.DataFrame()
    return pd.DataFrame(table).sort_values(["end", "filed"]).reset_index(drop=True)


def filing_features(annual: pd.DataFrame) -> pd.DataFrame:
    """Features as of each filing. Nothing is visible before `filed`."""
    if annual.empty:
        return pd.DataFrame()
    known: dict[pd.Timestamp, dict] = {}
    snapshots = []
    for _, statement in annual.sort_values(["filed", "end"]).iterrows():
        known[pd.Timestamp(statement["end"])] = statement
        latest_end = max(known)
        latest = known[latest_end]
        prior = _prior_year(known, latest_end)
        revenue = _num(latest.get("revenue"))
        gross = _num(latest.get("gross_profit"))
        income = _num(latest.get("net_income"))
        cfo = _num(latest.get("cfo"))
        assets = _num(latest.get("assets"))
        growth = None
        if prior is not None and revenue is not None:
            old = _num(prior.get("revenue"))
            if old not in (None, 0):
                growth = revenue / old - 1.0
        margin = None
        if revenue not in (None, 0) and gross is not None:
            margin = gross / revenue
        accruals = None
        if income is not None and cfo is not None and assets not in (None, 0):
            accruals = (income - cfo) / assets
        snapshots.append(
            {
                "filed": pd.Timestamp(statement["filed"]),
                "fiscal_end": latest_end,
                "revenue_growth_yoy": growth,
                "gross_margin": margin,
                "accruals": accruals,
                "net_income": income,
                "shares": _num(latest.get("shares")),
                "equity": _num(latest.get("equity")),
            }
        )
    return pd.DataFrame(snapshots)


def _is_annual(record: dict, concept: str) -> bool:
    if not record.get("end") or record.get("val") is None:
        return False
    if str(record.get("fp") or "").upper() not in {"FY", ""} and concept not in {"assets", "equity", "shares"}:
        return False
    start = record.get("start")
    if start:
        days = (pd.Timestamp(record["end"]) - pd.Timestamp(start)).days
        return 300 <= days <= 380
    return concept in {"assets", "equity", "shares"}


def _first_filing(rows: list[dict], end: pd.Timestamp) -> Optional[dict]:
    matches = [row for row in rows if row["end"] == end]
    if not matches:
        return None
    return sorted(matches, key=lambda row: row["filed"])[0]


def _prior_year(known: dict, latest_end: pd.Timestamp) -> Optional[dict]:
    candidates = []
    for end, statement in known.items():
        gap = (latest_end - end).days
        if 300 <= gap <= 430:
            candidates.append(statement)
    if not candidates:
        return None
    return max(candidates, key=lambda row: row["end"])


def _num(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    return float(value)
