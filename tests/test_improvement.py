"""Sectors, official closes, momentum variants, charts, and the promotion gate."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.panel import panel_from_frames
from src.backtest.strategies import WeightBookStrategy
from src.charts import chart_levels, render_chart
from src.data_fetcher import finalize_daily_bars
from src.report import write_daily_report
from src.research.momentum_variants import apply_adv_cap, build_variant_weights
from src.research.stats import block_bootstrap_ci, deflated_sharpe, promotion_decision
from src.universe.sic import apply_sic_sectors, choose_filing_sic, sic_to_sector


def test_sic_map_and_fill_leave_known_gics_alone():
    assert sic_to_sector(2834) == "Health Care"
    assert sic_to_sector("7372") == "Information Technology"
    assert sic_to_sector(6798) == "Real Estate"
    assert sic_to_sector(4911) == "Utilities"
    assert sic_to_sector(3350) == "Materials"
    assert sic_to_sector(9999) == ""
    hits = [
        {"_source": {"display_names": ["ALCOA INC  (HWM, HWM-P)  (CIK 0000004281)"], "sics": ["3350"], "ciks": ["0000004281"]}},
        {"_source": {"display_names": ["Alcoa Corp  (AA)  (CIK 0001675149)"], "sics": ["3334"], "ciks": ["0001675149"]}},
    ]
    chosen = choose_filing_sic(hits, "AA", "Alcoa")
    assert chosen["cik"] == "0001675149"
    warner = [
        {"_source": {"display_names": ["TIME WARNER INC.  (CIK 0001105705)"], "sics": ["4841"], "ciks": ["0001105705"]}},
        {"_source": {"display_names": ["TIME WARNER TELECOM INC  (CIK 0001057758)"], "sics": ["4813"], "ciks": ["0001057758"]}},
    ]
    parent = choose_filing_sic(warner, "TWX", "Time Warner")
    assert parent["cik"] == "0001105705"
    assert choose_filing_sic(
        [{"_source": {"display_names": ["OTHER CO  (ZZZ)  (CIK 0000000001)"], "sics": ["9999"], "ciks": ["0000000001"]}}],
        "AA",
        "Alcoa",
    ) is None
    intervals = pd.DataFrame(
        {
            "ticker": ["A", "B"],
            "yahoo_ticker": ["A", "B"],
            "sector": ["Information Technology", ""],
        }
    )
    sic = pd.DataFrame({"ticker": ["A", "B"], "sector": ["Financials", "Energy"]})
    filled = apply_sic_sectors(intervals, sic)
    assert filled.loc[0, "sector"] == "Information Technology"
    assert filled.loc[1, "sector"] == "Energy"


def test_blank_completed_close_is_filled_and_partial_session_is_dropped():
    index = pd.to_datetime(["2026-11-18", "2026-11-19", "2026-11-20"])
    frame = pd.DataFrame({"Close": [10.0, np.nan, np.nan]}, index=index)
    now = pd.Timestamp("2026-11-20 18:00", tz="America/New_York")
    filled = finalize_daily_bars(frame, official_close=11.5, now=now)
    assert list(filled["Close"]) == [10.0, 11.5]
    assert pd.Timestamp("2026-11-20") not in filled.index

    partial = pd.DataFrame({"Close": [10.0, np.nan]}, index=index[:2])
    dropped = finalize_daily_bars(partial, official_close=99.0, now=pd.Timestamp("2026-11-19"))
    assert list(dropped["Close"]) == [10.0]


def test_adv_cap_does_not_scale_the_other_weights_up():
    weights = pd.Series({"AAA": 0.5, "BBB": 0.5})
    adv = pd.Series({"AAA": 10_000_000.0, "BBB": 100_000.0})
    capped, bound = apply_adv_cap(weights, adv, capital=100_000, participation=0.01)
    assert bound == 1
    assert capped["BBB"] == 0.01
    assert capped["AAA"] == 0.5
    assert float(capped.sum()) < 1.0


def test_promotion_gate_uses_holdout_only_as_a_veto():
    baseline = {
        "name": "baseline_12_1",
        "wf_sharpe": 0.4,
        "holdout_total_return": -0.10,
        "holdout_max_drawdown": -0.20,
    }
    degraded = {
        "name": "vol_scaled",
        "wf_sharpe": 0.9,
        "holdout_total_return": -0.25,
        "holdout_max_drawdown": -0.40,
    }
    decision = promotion_decision([baseline, degraded])
    assert decision["default"] == "baseline_12_1"
    assert decision["walk_forward_leader"] == "vol_scaled"
    improved = dict(degraded, holdout_total_return=-0.05, holdout_max_drawdown=-0.10)
    passed = promotion_decision([baseline, improved])
    assert passed["default"] == "vol_scaled"


def test_regime_filter_is_cash_when_spy_is_below_its_average():
    index = pd.bdate_range("2020-01-02", periods=320)
    rising = pd.Series(np.linspace(50, 150, len(index)), index=index)
    falling = pd.Series(np.linspace(150, 50, len(index)), index=index)
    flat = pd.Series(100.0, index=index)
    volume = pd.Series(2_000_000.0, index=index)
    frames = {
        "AAA": pd.DataFrame({"Open": rising, "High": rising + 1, "Low": rising - 1, "Close": rising, "Volume": volume}),
        "BBB": pd.DataFrame({"Open": flat, "High": flat + 1, "Low": flat - 1, "Close": flat, "Volume": volume}),
        "SPY": pd.DataFrame({"Open": falling, "High": falling, "Low": falling, "Close": falling, "Volume": volume}),
    }
    panel = panel_from_frames(frames)
    member = pd.DataFrame(True, index=panel.index, columns=["AAA", "BBB"])
    dates = pd.DatetimeIndex([index[-2]])
    baseline, _ = build_variant_weights(
        panel.closes[["AAA", "BBB"]],
        panel.volumes[["AAA", "BBB"]],
        dates,
        member,
        {"AAA": "Information Technology", "BBB": "Financials"},
        "baseline_12_1",
        panel.closes["SPY"],
    )
    regime, _ = build_variant_weights(
        panel.closes[["AAA", "BBB"]],
        panel.volumes[["AAA", "BBB"]],
        dates,
        member,
        {"AAA": "Information Technology", "BBB": "Financials"},
        "regime_filter",
        panel.closes["SPY"],
    )
    assert set(baseline["ticker"]) == {"AAA"}
    assert regime.empty
    residual, residual_stats = build_variant_weights(
        panel.closes[["AAA", "BBB"]],
        panel.volumes[["AAA", "BBB"]],
        dates,
        member,
        {"AAA": "Information Technology", "BBB": "Financials"},
        "residual",
        panel.closes["SPY"],
        panel.closes[["SPY"]].rename(columns={"SPY": "XLK"}),
    )
    assert residual_stats["weight_rows"] >= 1
    strategy = WeightBookStrategy(baseline, name="baseline_12_1")
    weights = strategy.target_weights(dates[0], panel)
    assert abs(float(weights["AAA"]) - 1.0) < 1e-9


def test_short_history_chart_and_daily_report(tmp_path: Path):
    index = pd.bdate_range("2024-01-02", periods=40)
    close = pd.Series(np.linspace(20, 30, len(index)), index=index)
    frame = pd.DataFrame(
        {"Open": close, "High": close + 0.5, "Low": close - 0.5, "Close": close, "Volume": 1000.0},
        index=index,
    )
    levels = chart_levels(frame)
    assert levels["sma200_available"] is False
    png = render_chart(frame, tmp_path / "NEW.png", "NEW")
    assert png.exists() and png.stat().st_size > 0

    long_index = pd.bdate_range("2023-01-02", periods=280)
    trend = pd.Series(np.linspace(80, 160, len(long_index)), index=long_index)
    quiet = pd.Series(100.0, index=long_index)
    volume = pd.Series(1_500_000.0, index=long_index)
    names = {
        "AAA": trend,
        "BBB": quiet,
        "SPY": trend,
        "XLK": trend,
    }
    panel = panel_from_frames(
        {
            ticker: pd.DataFrame(
                {"Open": series, "High": series + 1, "Low": series - 1, "Close": series, "Volume": volume}
            )
            for ticker, series in names.items()
        }
    )
    member = pd.DataFrame(True, index=panel.index, columns=panel.tickers)
    path = write_daily_report(
        panel,
        member,
        {"AAA": "Information Technology", "BBB": "Financials"},
        tmp_path / "reports",
    )
    text = path.read_text()
    assert "Market regime" in text
    assert "SPY" in text
    assert "does not send orders" in text


def test_bootstrap_interval_and_deflated_sharpe_are_finite():
    rng = np.random.default_rng(0)
    returns = pd.Series(rng.normal(0.0004, 0.01, 252))
    interval = block_bootstrap_ci(returns, "sharpe", block=21, n_boot=200, seed=0)
    assert np.isfinite(interval["observed"])
    assert interval["low"] < interval["high"]
    note = deflated_sharpe(returns, n_trials=7)
    assert note["n_trials"] == 7
    assert np.isfinite(note["deflated_z"])
