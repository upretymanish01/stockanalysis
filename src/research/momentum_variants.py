"""Momentum variants tested one at a time against the 12-1 baseline.

The baseline already skips the most recent month. The sector-neutral variant
keeps that skip and only changes the ranking. Variants are not stacked.
A variant replaces the default only through ``promotion_decision``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..backtest.engine import BacktestConfig, decision_dates, run_backtest
from ..backtest.metrics import compute_metrics
from ..backtest.panel import PricePanel
from ..backtest.strategies import WeightBookStrategy
from .stats import (
    bootstrap_return_intervals,
    deflated_sharpe,
    fold_sharpes,
    promotion_decision,
    regime_performance,
)

# The 2026-12-04 full-index run promoted this. Walk-forward Sharpe beat the
# 12-1 baseline and the holdout loss was smaller. It still lost to SPY.
DEFAULT_VARIANT = "volume_confirm"

VARIANTS = (
    "baseline_12_1",
    "vol_scaled",
    "residual",
    "regime_filter",
    "volume_confirm",
    "high_52w",
    "sector_neutral",
)

GICS_TO_ETF = {
    "Information Technology": "XLK",
    "Financials": "XLF",
    "Health Care": "XLV",
    "Energy": "XLE",
    "Utilities": "XLU",
    "Consumer Staples": "XLP",
    "Consumer Discretionary": "XLY",
    "Industrials": "XLI",
    "Materials": "XLB",
    "Real Estate": "XLRE",
    "Communication Services": "XLC",
}

LOOKBACK = 252
SKIP = 21
TREND = 200
TOP_N = 20
ADV_PARTICIPATION = 0.01
CAPITAL = 100_000.0


def apply_adv_cap(
    weights: pd.Series,
    dollar_adv: pd.Series,
    capital: float = CAPITAL,
    participation: float = ADV_PARTICIPATION,
) -> tuple[pd.Series, int]:
    """Cap each weight at ``participation`` of dollar ADV. Do not scale the rest up."""
    if weights.empty:
        return weights, 0
    cap = participation * dollar_adv.reindex(weights.index) / float(capital)
    allowed = weights.where(cap.notna(), 0.0)
    capped = allowed.clip(upper=cap.fillna(0.0))
    capped = capped[capped > 0]
    bound = int(((weights.reindex(capped.index) - capped) > 1e-12).sum())
    bound += int((weights.index.difference(capped.index)).size)
    return capped, bound


def build_variant_weights(
    closes: pd.DataFrame,
    volumes: pd.DataFrame,
    decision: pd.DatetimeIndex,
    member: pd.DataFrame,
    sectors: dict[str, str],
    variant: str,
    spy: pd.Series,
    sector_etfs: pd.DataFrame | None = None,
    top_n: int = TOP_N,
    capital: float = CAPITAL,
    participation: float = ADV_PARTICIPATION,
) -> tuple[pd.DataFrame, dict]:
    """Month-end weights for one variant. Membership is a boolean frame."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}")
    etfs = sector_etfs if sector_etfs is not None else pd.DataFrame(index=closes.index)
    mom = closes.shift(SKIP) / closes.shift(LOOKBACK) - 1.0
    trend = closes.rolling(TREND).mean()
    vol = closes.pct_change().rolling(63).std()
    high_252 = closes.rolling(LOOKBACK).max()
    prior_avg_volume = volumes.shift(1).rolling(20).mean()
    dollar_adv = (closes * volumes).rolling(20).mean()
    direction = np.sign(closes.diff())
    obv = (direction.fillna(0.0) * volumes.fillna(0.0)).cumsum()
    obv_rising = obv.diff(20) > 0
    up_volume = volumes.where(closes.diff() > 0, 0.0).rolling(20).sum()
    down_volume = volumes.where(closes.diff() < 0, 0.0).rolling(20).sum()
    volume_ratio = up_volume / down_volume.replace(0, np.nan)
    breakout_volume = volumes >= (1.5 * prior_avg_volume)
    spy_trend = spy.rolling(TREND).mean()
    residual = _residual_scores(closes, spy, etfs, sectors, decision) if variant == "residual" else None

    rows = []
    bindings = 0
    decisions = 0
    for stamp in decision:
        if stamp not in closes.index:
            continue
        decisions += 1
        if variant == "regime_filter":
            spy_now = spy.reindex([stamp]).iloc[0] if stamp in spy.index else np.nan
            spy_sma = spy_trend.reindex([stamp]).iloc[0] if stamp in spy_trend.index else np.nan
            if not (np.isfinite(spy_now) and np.isfinite(spy_sma) and spy_now >= spy_sma):
                continue
        score = _score_row(
            variant, stamp, closes, mom, trend, vol, high_252, residual, sectors, member
        )
        if variant == "volume_confirm":
            confirm = (
                obv_rising.loc[stamp].fillna(False)
                & (volume_ratio.loc[stamp] > 1.0)
                & breakout_volume.loc[stamp].fillna(False)
            )
            score = score.where(confirm.reindex(score.index).fillna(False))
        eligible = score.dropna().sort_values(ascending=False).head(top_n)
        if eligible.empty:
            continue
        if variant == "vol_scaled":
            raw = (eligible / vol.loc[stamp].reindex(eligible.index)).replace([np.inf, -np.inf], np.nan).dropna()
            raw = raw[raw > 0]
            if raw.empty:
                continue
            weights = raw / float(raw.sum())
        else:
            weights = pd.Series(1.0 / len(eligible), index=eligible.index)
        weights, bound = apply_adv_cap(
            weights, dollar_adv.loc[stamp], capital=capital, participation=participation
        )
        bindings += bound
        for ticker, weight in weights.items():
            rows.append({"date": stamp, "ticker": str(ticker), "weight": float(weight)})
    book = pd.DataFrame(rows, columns=["date", "ticker", "weight"])
    return book, {"decisions": decisions, "adv_bindings": bindings, "weight_rows": int(len(book))}


def run_variant_study(
    panel: PricePanel,
    member: pd.DataFrame,
    sectors: dict[str, str],
    holdout_start: pd.Timestamp,
    spy: str = "SPY",
    top_n: int = TOP_N,
    capital: float = CAPITAL,
) -> dict:
    """Backtest every variant, then apply the gate once on the holdout."""
    names = [ticker for ticker in panel.tickers if ticker != spy and ticker not in GICS_TO_ETF.values()]
    closes = panel.closes[names]
    volumes = panel.volumes[names]
    sector_etfs = panel.closes[[col for col in GICS_TO_ETF.values() if col in panel.closes.columns]]
    config = BacktestConfig(rebalance="monthly", commission_bps=1.0, slippage_bps=5.0)
    dates = decision_dates(panel.index, "monthly", warmup=LOOKBACK)
    candidates = []
    books = {}
    for variant in VARIANTS:
        weights, stats = build_variant_weights(
            closes,
            volumes,
            dates,
            member.reindex(index=closes.index, columns=names).fillna(False),
            sectors,
            variant,
            panel.closes[spy],
            sector_etfs,
            top_n=top_n,
            capital=capital,
        )
        strategy = WeightBookStrategy(weights, name=variant)
        strategy.warmup = LOOKBACK
        result = run_backtest(panel, strategy, config, sample="out_of_sample")
        summary = _summarize(result.equity, holdout_start, result.metrics)
        summary["name"] = variant
        summary["adv"] = stats
        summary["total_costs"] = result.total_costs
        summary["returns"] = result.returns
        candidates.append(summary)
        books[variant] = summary
    decision = promotion_decision(candidates, baseline_name="baseline_12_1")
    chosen = books[decision["default"]]
    pre = chosen["pre_holdout_returns"]
    published = []
    for row in candidates:
        regimes = regime_performance(row["returns"], panel.closes[spy])
        clean = {k: v for k, v in row.items() if k not in {"pre_holdout_returns", "returns"}}
        clean["regimes"] = regimes
        published.append(clean)
    return {
        "variants": published,
        "promotion": decision,
        "default_variant": DEFAULT_VARIANT,
        "promoted_this_run": decision["default"] != "baseline_12_1",
        "multiple_testing": deflated_sharpe(pd.Series(pre), n_trials=len(VARIANTS)),
        "n_variants_including_baseline": len(VARIANTS),
        "costs": {"commission_bps": 1.0, "slippage_bps": 5.0, "adv_participation": ADV_PARTICIPATION, "capital": capital},
    }


def _summarize(equity: pd.Series, holdout_start: pd.Timestamp, full_metrics: dict) -> dict:
    cutoff = pd.Timestamp(holdout_start)
    pre_curve = equity.loc[equity.index < cutoff]
    post_curve = equity.loc[equity.index >= cutoff]
    pre = pre_curve.pct_change().dropna()
    folds = fold_sharpes(pre, fold=126)
    finite = [value for value in folds if np.isfinite(value)]
    holdout_metrics = compute_metrics(post_curve, float("nan"), float("nan"), 0) if len(post_curve) > 2 else {}
    return {
        "wf_sharpe": float(np.mean(finite)) if finite else float("nan"),
        "n_folds": len(finite),
        "holdout_total_return": float(holdout_metrics.get("total_return", float("nan"))),
        "holdout_max_drawdown": float(holdout_metrics.get("max_drawdown", float("nan"))),
        "holdout_sharpe": float(holdout_metrics.get("sharpe", float("nan"))),
        "holdout_cagr": float(holdout_metrics.get("cagr", float("nan"))),
        "full": full_metrics,
        "bootstrap_pre_holdout": bootstrap_return_intervals(pre, n_boot=400, seed=0),
        "bootstrap_holdout": bootstrap_return_intervals(post_curve.pct_change().dropna(), n_boot=400, seed=1),
        "pre_holdout_returns": pre,
    }


def _score_row(variant, stamp, closes, mom, trend, vol, high_252, residual, sectors, member):
    latest = closes.loc[stamp]
    momentum = mom.loc[stamp]
    above = latest > trend.loc[stamp]
    in_index = member.loc[stamp].reindex(latest.index).fillna(False).astype(bool)
    base = momentum.where(in_index & above & (momentum > 0))
    if variant in {"baseline_12_1", "vol_scaled", "regime_filter"}:
        return base
    if variant == "residual":
        score = residual.loc[stamp] if residual is not None and stamp in residual.index else momentum
        return score.where(in_index & above & score.notna() & (score > 0))
    if variant == "volume_confirm":
        return base
    if variant == "high_52w":
        proximity = latest / high_252.loc[stamp]
        return proximity.where(in_index & above & (proximity >= 0.95))
    if variant == "sector_neutral":
        mask = in_index.reindex(momentum.index).fillna(False)
        frame = pd.DataFrame(
            {"score": momentum, "sector": pd.Series(sectors).reindex(momentum.index)},
            index=momentum.index,
        )
        frame = frame.loc[mask.to_numpy()].dropna(subset=["score"])
        if frame.empty:
            return pd.Series(dtype=float)
        frame["score"] = frame["score"] - frame.groupby("sector")["score"].transform("median")
        out = frame["score"]
        return out.where(above.reindex(out.index).fillna(False) & (out > 0))
    raise ValueError(variant)


def _residual_scores(closes, spy, etfs, sectors, decision) -> pd.DataFrame:
    rets = closes.pct_change()
    spy_ret = spy.pct_change()
    rows = []
    index = []
    for stamp in decision:
        if stamp not in closes.index:
            continue
        loc = closes.index.get_loc(stamp)
        if isinstance(loc, slice) or not isinstance(loc, (int, np.integer)):
            continue
        loc = int(loc)
        if loc < LOOKBACK:
            continue
        window = rets.iloc[loc - LOOKBACK : loc - SKIP + 1]
        factor = spy_ret.reindex(window.index)
        beta_m = _beta(window, factor)
        residual = _subtract_factor(window, factor, beta_m)
        for sector, etf in GICS_TO_ETF.items():
            names = [ticker for ticker, owned in sectors.items() if owned == sector and ticker in residual.columns]
            if not names or etf not in etfs.columns:
                continue
            sector_ret = etfs[etf].pct_change().reindex(window.index)
            beta_s = _beta(residual[names], sector_ret)
            residual.loc[:, names] = _subtract_factor(residual[names], sector_ret, beta_s)
        rows.append(residual.sum(min_count=max(20, len(window) // 2)))
        index.append(stamp)
    if not rows:
        return pd.DataFrame(index=pd.DatetimeIndex([]), columns=closes.columns)
    return pd.DataFrame(rows, index=pd.DatetimeIndex(index))


def _subtract_factor(returns: pd.DataFrame, factor: pd.Series, beta: pd.Series) -> pd.DataFrame:
    """Daily residual. ``factor`` is indexed by date and ``beta`` by ticker."""
    beta = beta.reindex(returns.columns).astype(float).fillna(0.0)
    aligned = factor.reindex(returns.index).astype(float)
    product = pd.DataFrame(
        np.outer(aligned.fillna(0.0).to_numpy(), beta.to_numpy()),
        index=returns.index,
        columns=returns.columns,
    )
    product = product.where(aligned.notna(), np.nan)
    return returns - product


def _beta(returns: pd.DataFrame, factor: pd.Series) -> pd.Series:
    aligned = returns.copy()
    factor = factor.reindex(aligned.index).astype(float)
    valid = factor.notna()
    factor = factor[valid]
    aligned = aligned.loc[valid]
    if len(factor) < 20:
        return pd.Series(0.0, index=returns.columns)
    centered = factor - float(factor.mean())
    var = float((centered ** 2).mean())
    if var <= 0:
        return pd.Series(0.0, index=returns.columns)
    demeaned = aligned.sub(aligned.mean())
    cov = demeaned.mul(centered, axis=0).mean()
    return cov / var


def attach_regime(report: dict, strategy_returns: pd.Series, spy_close: pd.Series) -> dict:
    report = dict(report)
    report["regimes"] = regime_performance(strategy_returns, spy_close)
    return report
