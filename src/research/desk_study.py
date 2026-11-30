"""Costed desk-signal test on the point-in-time sector subset.

The holding period is chosen by training Sharpe on sessions before the
126-session holdout. The holdout itself is not used to pick it.
"""

from __future__ import annotations

import pandas as pd

from ..backtest.engine import BacktestConfig, run_backtest
from ..backtest.metrics import compute_metrics
from ..backtest.strategies import (
    DESK_HOLD_GRID,
    BuyAndHold,
    DeskSignalStrategy,
    MembershipConstrained,
    MomentumStrategy,
    precompute_desk_signals,
    select_desk_hold_days,
)
from .pit_study import load_sector_panel
from .splits import holdout_start


def run_desk_study(start: str = "2016-01-01", end: str = "2026-11-21", holdout_days: int = 126) -> dict:
    panel, membership, intervals, _filings, skipped, _filing_report = load_sector_panel(start, end)
    from ..universe.sp500 import SECTORS_TECH_FINANCE_HEALTH
    sector = intervals[intervals["sector"].isin(SECTORS_TECH_FINANCE_HEALTH)]
    tickers = sorted(set(sector["yahoo_ticker"].astype(str)) & set(panel.tickers))
    cutoff = holdout_start(panel.index, holdout_days)
    train_end = panel.index[panel.index < cutoff][-1]
    hold_days, training = select_desk_hold_days(
        panel, tickers, membership.is_member, train_end, grid=DESK_HOLD_GRID
    )
    desk = MembershipConstrained(
        DeskSignalStrategy(
            tickers,
            hold_days=hold_days,
            name="desk_signal",
            signals=precompute_desk_signals(panel, tickers),
        ),
        membership.is_member,
        name="desk_signal",
    )
    momentum = MembershipConstrained(
        MomentumStrategy(tickers, top_n=20, sizing="equal", name="momentum_pit_top20"),
        membership.is_member,
        name="momentum_pit_top20",
    )
    config_daily = BacktestConfig(rebalance="daily", commission_bps=1.0, slippage_bps=5.0, trade_start=cutoff)
    config_monthly = BacktestConfig(rebalance="monthly", commission_bps=1.0, slippage_bps=5.0, trade_start=cutoff)
    results = [
        ("desk_signal", run_backtest(panel, desk, config_daily, sample="holdout")),
        ("momentum_pit_top20", run_backtest(panel, momentum, config_monthly, sample="holdout")),
        ("buy_hold_SPY", run_backtest(panel, BuyAndHold("SPY"), config_daily, sample="holdout")),
        ("buy_hold_XLK", run_backtest(panel, BuyAndHold("XLK"), config_daily, sample="holdout")),
    ]
    rows = []
    for name, result in results:
        metrics = dict(result.metrics)
        metrics["strategy"] = name
        metrics["sample"] = "holdout"
        rows.append(metrics)
    return {
        "source": "RohOnChain X post, 3 Nov 2026. The post published no backtest.",
        "hold_days_selected": hold_days,
        "hold_days_grid": list(DESK_HOLD_GRID),
        "training": training,
        "train_end": str(pd.Timestamp(train_end).date()),
        "holdout_start": str(pd.Timestamp(cutoff).date()),
        "price_fetch_skipped": skipped,
        "results": rows,
        "notes": [
            "N was chosen by Sharpe on data through the session before the holdout.",
            "The desk signal is evaluated daily because the rule is a daily breakout. Momentum stays on its monthly rebalance.",
            "Costs are 1 bp commission and 5 bp slippage. Names must be point-in-time index members.",
            "This holdout is the performance record. The training Sharpes are only the selection score.",
        ],
    }
