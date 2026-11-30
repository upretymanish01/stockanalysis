"""Desk-signal rules, high/low bars, and a holding period chosen without the holdout."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtest.engine import BacktestConfig, run_backtest
from src.backtest.panel import panel_from_frames
from src.backtest.strategies import DeskSignalStrategy, select_desk_hold_days
from src.research.features import DESK_FEATURE_COLUMNS, price_features


def _panel(closes, highs, lows, volumes):
    index = pd.bdate_range("2021-01-04", periods=len(closes))
    close = pd.Series(closes, index=index, dtype=float)
    frame = pd.DataFrame(
        {
            "Open": close,
            "High": pd.Series(highs, index=index, dtype=float),
            "Low": pd.Series(lows, index=index, dtype=float),
            "Close": close,
            "Volume": pd.Series(volumes, index=index, dtype=float),
        },
        index=index,
    )
    spy = frame.copy()
    return panel_from_frames({"AAA": frame, "SPY": spy})


def test_panel_keeps_high_and_low():
    panel = _panel([10, 11, 12], [10.5, 11.5, 12.5], [9.5, 10.5, 11.5], [100, 100, 100])
    assert panel.highs["AAA"].iloc[-1] == pytest.approx(12.5)
    assert panel.lows["AAA"].iloc[-1] == pytest.approx(11.5)
    view = panel.through(panel.index[1])
    assert len(view.highs) == 2


def test_desk_enters_on_breakout_and_exits_after_n_days():
    n = 160
    close = np.full(n, 50.0)
    high = close + 0.4
    low = close - 0.4
    volume = np.full(n, 100.0)
    # Earlier wide bars keep a small later breakout out of the top ATR decile.
    for spike in (20, 40, 60, 80, 100):
        high[spike] = close[spike] + 8
        low[spike] = close[spike] - 8
    close[130:] = 52.0
    high[130:] = 52.3
    low[130:] = 51.7
    volume[130] = 400
    panel = _panel(close, high, low, volume)
    strategy = DeskSignalStrategy(["AAA"], hold_days=5, name="desk")
    result = run_backtest(panel, strategy, BacktestConfig(rebalance="daily", commission_bps=0, slippage_bps=0))
    buys = [row for row in result.decision_log if row["gross"] > 0]
    assert buys, "expected at least one entry"
    # The time stop clears the book within a few sessions of the entry.
    entry = buys[0]["decision"]
    later = [row for row in result.decision_log if row["decision"] > entry + pd.Timedelta(days=20)]
    assert later
    assert any(row["gross"] == 0 for row in later)


def test_high_atr_blocks_a_new_entry():
    n = 160
    close = np.linspace(50, 80, n)
    high = close + 0.1
    low = close - 0.1
    volume = np.full(n, 100.0)
    volume[-1] = 400
    high[-1] = close[-1] + 30
    low[-1] = close[-1] - 30
    panel = _panel(close, high, low, volume)
    strategy = DeskSignalStrategy(["AAA"], hold_days=20)
    history = panel.through(panel.index[-1])
    weights = strategy.target_weights(panel.index[-1], history)
    assert weights.empty


def test_desk_features_do_not_use_future_bars():
    index = pd.bdate_range("2020-01-02", periods=160)
    rng = np.random.default_rng(0)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(index)))), index=index)
    high = close * 1.01
    low = close * 0.99
    volume = pd.Series(1_000_000.0, index=index)
    bench = close * 1.0
    full = price_features(close, volume, bench, high, low)
    cut = 140
    part = price_features(close.iloc[: cut + 1], volume.iloc[: cut + 1], bench.iloc[: cut + 1], high.iloc[: cut + 1], low.iloc[: cut + 1])
    for column in DESK_FEATURE_COLUMNS:
        assert full[column].iloc[cut] == pytest.approx(part[column].iloc[-1], nan_ok=True)


def test_hold_days_selection_ignores_prices_after_the_cutoff():
    index = pd.bdate_range("2019-01-02", periods=220)
    rng = np.random.default_rng(1)
    close = 40 * np.exp(np.cumsum(rng.normal(0.001, 0.01, len(index))))
    frame = pd.DataFrame(
        {"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": 1_000_000.0},
        index=index,
    )
    panel = panel_from_frames({"AAA": frame, "SPY": frame.copy()})
    cutoff = index[180]

    def always(_ticker, _when):
        return True

    choice, _rows = select_desk_hold_days(panel, ["AAA"], always, cutoff, grid=(5, 8))
    poisoned = panel.copy()
    poisoned.closes.iloc[181:] *= 3
    poisoned.highs.iloc[181:] *= 3
    poisoned.lows.iloc[181:] *= 3
    poisoned.opens.iloc[181:] *= 3
    again, _ = select_desk_hold_days(poisoned, ["AAA"], always, cutoff, grid=(5, 8))
    assert choice == again
