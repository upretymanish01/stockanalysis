"""SEC SIC codes mapped to GICS-like sector labels.

The SIC code comes from an EDGAR submissions file (`sic`). The bucket is this
project's mapping, documented below, not S&P Dow Jones's official GICS code.
A ticker with no SIC stays unlabeled and is counted as such.
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

from .edgar import user_agent

TICKER_URL = "https://www.sec.gov/include/ticker.txt"
EFTS_URL = "https://efts.sec.gov/LATEST/search-index"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"

# Inclusive SIC ranges. First match wins. Real Estate is separated from
# Financials where the SIC group is a REIT or an equity real-estate operator,
# matching the post-2016 GICS split as closely as a SIC code allows.
SIC_RANGES = (
    ((100, 999), "Consumer Staples"),
    ((2000, 2199), "Consumer Staples"),
    ((2200, 2399), "Consumer Discretionary"),
    ((3000, 3199), "Consumer Discretionary"),
    ((3200, 3299), "Materials"),
    ((5140, 5199), "Consumer Staples"),
    ((5400, 5499), "Consumer Staples"),
    ((1300, 1389), "Energy"),
    ((2910, 2999), "Energy"),
    ((4900, 4949), "Utilities"),
    ((2830, 2836), "Health Care"),
    ((3840, 3851), "Health Care"),
    ((8000, 8099), "Health Care"),
    ((8731, 8731), "Health Care"),
    ((3570, 3579), "Information Technology"),
    ((3640, 3650), "Industrials"),
    ((3600, 3652), "Consumer Discretionary"),
    ((3812, 3812), "Information Technology"),
    ((3826, 3827), "Health Care"),
    ((3820, 3829), "Industrials"),
    ((3860, 3879), "Consumer Discretionary"),
    ((3940, 3949), "Consumer Discretionary"),
    ((3990, 3999), "Industrials"),
    ((2750, 2799), "Industrials"),
    ((4950, 4959), "Industrials"),
    ((3661, 3679), "Information Technology"),
    ((7370, 7379), "Information Technology"),
    ((2700, 2741), "Communication Services"),
    ((4800, 4899), "Communication Services"),
    ((7810, 7841), "Communication Services"),
    ((6500, 6553), "Real Estate"),
    ((6798, 6798), "Real Estate"),
    ((6000, 6411), "Financials"),
    ((6700, 6799), "Financials"),
    ((1500, 1799), "Industrials"),
    ((2400, 2699), "Materials"),
    ((2800, 2899), "Materials"),
    ((1000, 1499), "Materials"),
    ((3300, 3399), "Materials"),
    ((3400, 3499), "Industrials"),
    ((3500, 3569), "Industrials"),
    ((3700, 3799), "Consumer Discretionary"),
    ((4011, 4581), "Industrials"),
    ((5000, 5199), "Industrials"),
    ((5200, 5399), "Consumer Discretionary"),
    ((5500, 5999), "Consumer Discretionary"),
    ((7000, 7369), "Consumer Discretionary"),
    ((7380, 7389), "Industrials"),
    ((7500, 7999), "Consumer Discretionary"),
    ((8200, 8299), "Consumer Discretionary"),
    ((8700, 8748), "Industrials"),
)


def sic_to_sector(sic) -> str:
    """Return a GICS-like sector for an SEC SIC code, or an empty string."""
    try:
        code = int(str(sic).strip())
    except (TypeError, ValueError):
        return ""
    for (low, high), sector in SIC_RANGES:
        if low <= code <= high:
            return sector
    return ""


def fetch_ticker_cik_table(cache_dir: str | Path, pause_seconds: float = 0.0) -> pd.DataFrame:
    """Download SEC ticker.txt (ticker, CIK), including many retired symbols."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "ticker.txt"
    if not path.exists():
        request = urllib.request.Request(TICKER_URL, headers={"User-Agent": user_agent()})
        with urllib.request.urlopen(request, timeout=60) as response:
            path.write_bytes(response.read())
        time.sleep(pause_seconds)
    rows = []
    for line in path.read_text().splitlines():
        parts = line.strip().split("\t")
        if len(parts) != 2:
            continue
        rows.append({"ticker": parts[0].upper(), "cik": parts[1].zfill(10)})
    return pd.DataFrame(rows)


def fetch_submission_sic(cik: str, cache_dir: str | Path, pause_seconds: float = 0.15) -> dict:
    """Read `sic` and `sicDescription` from a cached or downloaded submissions file."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    padded = str(cik).zfill(10)
    path = cache / f"{padded}.json"
    if not path.exists() or path.stat().st_size == 0:
        request = urllib.request.Request(
            SUBMISSIONS_URL.format(cik=padded),
            headers={"User-Agent": user_agent(), "Accept": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            path.write_bytes(response.read())
        time.sleep(pause_seconds)
    payload = json.loads(path.read_text())
    return {
        "cik": padded,
        "sic": str(payload.get("sic") or ""),
        "sic_description": str(payload.get("sicDescription") or ""),
        "name": str(payload.get("name") or ""),
    }


def lookup_sic_sectors(
    tickers: list[str],
    ticker_cik: pd.DataFrame,
    cache_dir: str | Path,
    fetched_on: str,
) -> pd.DataFrame:
    """Map tickers to sectors. Tickers missing from ticker.txt are listed with a blank sector."""
    lookup = {
        str(row.ticker).upper(): str(row.cik).zfill(10)
        for row in ticker_cik.itertuples(index=False)
    }
    rows = []
    for ticker in sorted(set(tickers)):
        key = str(ticker).upper().replace("-", "")
        # ticker.txt uses symbols without punctuation. Also try the raw form.
        cik = lookup.get(str(ticker).upper()) or lookup.get(key) or lookup.get(str(ticker).upper().replace(".", ""))
        if not cik:
            rows.append(_blank(ticker, fetched_on, "no_cik"))
            continue
        try:
            info = fetch_submission_sic(cik, cache_dir)
        except Exception as exc:
            rows.append(_blank(ticker, fetched_on, f"submissions_failed:{exc}"))
            continue
        sector = sic_to_sector(info["sic"])
        rows.append(
            {
                "ticker": ticker,
                "cik": info["cik"],
                "sic": info["sic"],
                "sic_description": info["sic_description"],
                "sector": sector,
                "source": "https://data.sec.gov/submissions/ CIK submissions sic field; sector via src/universe/sic.py",
                "fetched_on": fetched_on,
                "status": "ok" if sector else "sic_unmapped",
            }
        )
    return pd.DataFrame(rows)


def apply_sic_sectors(intervals: pd.DataFrame, sic_table: pd.DataFrame) -> pd.DataFrame:
    """Fill blank membership sectors from the SIC table. Known GICS labels stay."""
    out = intervals.copy()
    mapped = sic_table.copy()
    mapped["sector"] = mapped["sector"].fillna("")
    by_ticker = {
        str(row.ticker): str(row.sector)
        for row in mapped.itertuples(index=False)
        if str(row.sector).strip()
    }
    blank = out["sector"].fillna("").astype(str).str.strip() == ""
    out.loc[blank, "sector"] = out.loc[blank, "ticker"].map(by_ticker).fillna("")
    return out


def search_company_filings(query: str, cache_dir: str | Path, pause_seconds: float = 0.2) -> list[dict]:
    """10-K search hits. www.sec.gov ticker.txt returned 403 from this environment.

    The full-text search on efts.sec.gov still answers, and each hit carries
    the filing's SIC. Results are cached. The caller has to decide which hit
    is the company; a short ticker matches unrelated filings.
    """
    import urllib.parse

    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    key = "".join(ch if ch.isalnum() else "_" for ch in query.upper())[:80]
    path = cache / f"{key}.json"
    if not path.exists() or path.stat().st_size == 0:
        url = EFTS_URL + "?" + urllib.parse.urlencode(
            {
                "q": f'"{query}"',
                "forms": "10-K",
                "dateRange": "custom",
                "startdt": "2001-01-01",
                "enddt": "2026-12-01",
            }
        )
        request = urllib.request.Request(
            url, headers={"User-Agent": user_agent(), "Accept": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            path.write_bytes(response.read())
        time.sleep(pause_seconds)
    payload = json.loads(path.read_text())
    return payload.get("hits", {}).get("hits", [])


def filings_to_sector_row(ticker: str, security_name: str, hits: list[dict], fetched_on: str) -> dict:
    chosen = choose_filing_sic(hits, ticker, security_name)
    if not chosen:
        return _blank(ticker, fetched_on, "no_matching_filing")
    sector = sic_to_sector(chosen["sic"])
    return {
        "ticker": ticker,
        "cik": chosen["cik"],
        "sic": chosen["sic"],
        "sic_description": "",
        "sector": sector,
        "security_name": security_name,
        "matched_name": chosen["name"],
        "source": "EDGAR full-text search 10-K SIC (efts.sec.gov); sector via src/universe/sic.py",
        "fetched_on": fetched_on,
        "status": "ok" if sector else "sic_unmapped",
    }


def display_has_ticker(name: str, ticker: str) -> bool:
    """True when the EDGAR display name lists this symbol, not just a longer one."""
    import re

    wanted = str(ticker).upper().replace(".", "-")
    for group in re.findall(r"\(([^)]*)\)", str(name)):
        if group.upper().strip().startswith("CIK"):
            continue
        parts = [part.strip().upper().replace(".", "-") for part in group.split(",")]
        if wanted in parts:
            return True
    return False


def choose_filing_sic(hits: list[dict], ticker: str, security_name: str) -> dict | None:
    """Pick the filing whose display name lists the ticker, else a unique name match.

    A quoted search for a short ticker matches unrelated filings. This refuses
    a hit unless the ticker is in the display name, or every hit is the same
    company and that company's name starts with the Wikipedia security name.
    """
    ranked = []
    for hit in hits:
        source = hit.get("_source", hit)
        names = source.get("display_names") or []
        sics = [str(code) for code in (source.get("sics") or []) if str(code).strip()]
        ciks = source.get("ciks") or []
        if not sics or not ciks:
            continue
        ticker_match = any(display_has_ticker(name, ticker) for name in names)
        closeness = _name_closeness(names, security_name)
        if ticker_match or closeness < 9:
            ranked.append((ticker_match, -closeness, sics[0], str(ciks[0]).zfill(10), names))
    if not ranked:
        return None
    ranked.sort(key=lambda row: (row[0], row[1]), reverse=True)
    if not ranked[0][0]:
        best = ranked[0][1]
        ciks = {row[3] for row in ranked if row[1] == best and row[1] > -9}
        if len(ciks) != 1:
            return None
    sic, cik, names = ranked[0][2], ranked[0][3], ranked[0][4]
    return {"sic": sic, "cik": cik, "name": names[0] if names else ""}


def _name_closeness(display_names: list[str], security_name: str) -> int:
    """0 is an exact name, 1 is a longer name that starts with it, 9 is no match."""
    security = _strip_suffix(_compact(security_name))
    if len(security) < 5:
        return 9
    best = 9
    for name in display_names:
        compact = _strip_suffix(_compact(name))
        if compact == security:
            return 0
        if compact.startswith(security):
            best = min(best, 1)
    return best


def _compact(value: str) -> str:
    import re

    text = re.sub(r"\([^)]*\)", " ", str(value).upper())
    return "".join(ch for ch in text if ch.isalnum())


def _strip_suffix(value: str) -> str:
    for suffix in ("INCORPORATED", "CORPORATION", "COMPANY", "INC", "CORP"):
        if value.endswith(suffix) and len(value) > len(suffix) + 3:
            return value[: -len(suffix)]
    return value


def _blank(ticker: str, fetched_on: str, status: str) -> dict:
    return {
        "ticker": ticker,
        "cik": "",
        "sic": "",
        "sic_description": "",
        "sector": "",
        "source": "https://www.sec.gov/include/ticker.txt and EDGAR submissions",
        "fetched_on": fetched_on,
        "status": status,
    }
