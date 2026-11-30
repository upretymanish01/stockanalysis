"""Point-in-time membership and filing-date fundamentals. No network."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.research.dataset import build_learning_frame
from src.research.fundamentals import attach_fundamentals
from src.universe.edgar import annual_statements, filing_features
from src.universe.sp500 import MembershipTable, build_intervals
from src.backtest.panel import panel_from_frames


def _current() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Symbol": "AAA", "Security": "Alpha", "GICS Sector": "Information Technology", "Date added": "2010-01-04", "CIK": 123},
            {"Symbol": "BBB", "Security": "Beta", "GICS Sector": "Financials", "Date added": "2018-06-01", "CIK": 456},
            {"Symbol": "CCC", "Security": "Gamma", "GICS Sector": "Health Care", "Date added": "2001-01-02", "CIK": 789},
        ]
    )


def _changes() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"date": "2018-06-01", "add_ticker": "BBB", "rem_ticker": "DDD"},
            {"date": "2020-01-15", "add_ticker": "EEE", "rem_ticker": "CCC"},
            {"date": "2024-03-01", "add_ticker": "CCC", "rem_ticker": "FFF"},
        ]
    )


def test_cached_membership_file_matches_known_index_events():
    path = "data/universe/sp500_membership.csv"
    table = MembershipTable.from_csv(path)
    assert 490 <= len(table.members_on("2020-01-02")) <= 510
    assert not table.is_member("TSLA", "2019-06-01")
    assert table.is_member("TSLA", "2021-06-01")
    assert table.is_member("AAPL", "2016-01-04")
    report = table.coverage_report("2016-01-04", "2026-11-20")
    assert report["min_members"] >= 480
    assert report["max_members"] <= 520


def test_membership_respects_additions_and_removals():
    intervals = build_intervals(_current(), _changes(), fetched_on="2026-11-30")
    table = MembershipTable(intervals)
    assert table.is_member("AAA", "2016-01-04")
    assert not table.is_member("AAA", "2009-12-31")
    assert not table.is_member("BBB", "2018-05-31")
    assert table.is_member("BBB", "2018-06-01")
    assert table.is_member("CCC", "2019-01-02")
    assert not table.is_member("CCC", "2020-01-15")
    assert table.is_member("CCC", "2024-03-01")
    assert table.is_member("DDD", "2018-05-31")
    assert not table.is_member("DDD", "2018-06-01")
    assert "BBB" in table.members_on("2020-01-02")
    assert "CCC" not in table.members_on("2021-01-04")


def test_learning_rows_drop_names_before_they_join():
    index = pd.bdate_range("2018-01-02", periods=160)
    close = pd.Series(range(100, 260), index=index, dtype=float)
    panel = panel_from_frames(
        {
            "BBB": pd.DataFrame({"Open": close, "Close": close, "Volume": 1e6}, index=index),
            "SPY": pd.DataFrame({"Open": close, "Close": close, "Volume": 1e6}, index=index),
        }
    )
    table = MembershipTable(build_intervals(_current(), _changes(), "2026-11-30"))
    frame = build_learning_frame(
        panel,
        ["BBB"],
        horizon=2,
        member_on=table.is_member,
    )
    assert frame["date"].min() >= pd.Timestamp("2018-06-01")
    assert table.is_member("BBB", frame["date"].min())


def _facts():
    def annual(tag, end, filed, value, start):
        return {
            "start": start,
            "end": end,
            "val": value,
            "fp": "FY",
            "form": "10-K",
            "filed": filed,
        }

    return {
        "facts": {
            "us-gaap": {
                "Revenues": {"units": {"USD": [
                    annual("Revenues", "2019-12-31", "2020-02-15", 200, "2019-01-01"),
                    annual("Revenues", "2020-12-31", "2021-02-20", 220, "2020-01-01"),
                ]}},
                "GrossProfit": {"units": {"USD": [
                    annual("GrossProfit", "2020-12-31", "2021-02-20", 88, "2020-01-01"),
                ]}},
                "NetIncomeLoss": {"units": {"USD": [
                    annual("NetIncomeLoss", "2020-12-31", "2021-02-20", 50, "2020-01-01"),
                ]}},
                "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": [
                    annual("NetCash", "2020-12-31", "2021-02-20", 60, "2020-01-01"),
                ]}},
                "Assets": {"units": {"USD": [
                    {"end": "2020-12-31", "val": 300, "fp": "FY", "form": "10-K", "filed": "2021-02-20"},
                ]}},
                "StockholdersEquity": {"units": {"USD": [
                    {"end": "2020-12-31", "val": 100, "fp": "FY", "form": "10-K", "filed": "2021-02-20"},
                ]}},
                "CommonStockSharesOutstanding": {"units": {"shares": [
                    {"end": "2020-12-31", "val": 10, "fp": "FY", "form": "10-K", "filed": "2021-02-20"},
                ]}},
            }
        }
    }


def test_filing_date_hides_the_statement_until_it_is_filed():
    annual = annual_statements(_facts())
    features = filing_features(annual)
    assert features["filed"].min() >= pd.Timestamp("2020-02-15")
    visible = features[features["filed"] <= pd.Timestamp("2021-02-19")]
    assert visible["revenue_growth_yoy"].isna().all()
    published = features[features["filed"] >= pd.Timestamp("2021-02-20")].iloc[-1]
    assert published["revenue_growth_yoy"] == pytest.approx(0.10)
    assert published["gross_margin"] == pytest.approx(88 / 220)
    assert published["accruals"] == pytest.approx((50 - 60) / 300)

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2021-02-19", "2021-02-20"]),
            "ticker": ["AAA", "AAA"],
            "close": [20.0, 20.0],
        }
    )
    facts = features.copy()
    facts["ticker"] = "AAA"
    attached = attach_fundamentals(frame, facts)
    before = attached.iloc[0]
    after = attached.iloc[1]
    assert pd.isna(before["earnings_yield"])
    assert after["earnings_yield"] == pytest.approx(50 / (10 * 20))
    assert after["book_to_market"] == pytest.approx(100 / (10 * 20))
    assert json.dumps({"filed": str(after["filed"].date())})
