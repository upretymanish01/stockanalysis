"""Bootstrap intervals, regime splits, and the promotion gate.

The gate ranks variants on walk-forward folds that end before the holdout.
The holdout is applied once, as a veto, after that ranking. It is not used
to pick the winner among variants that all pass.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

TRADING_DAYS = 252
HOLDOUT_START = "2026-05-26"


def _sharpe(returns: np.ndarray) -> float:
    if len(returns) < 2:
        return float("nan")
    std = float(np.std(returns, ddof=1))
    if std == 0:
        return float("nan")
    return float(np.mean(returns) / std * math.sqrt(TRADING_DAYS))


def _cagr(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return float("nan")
    growth = float(np.prod(1.0 + returns))
    if growth <= 0:
        return float("nan")
    years = len(returns) / TRADING_DAYS
    if years <= 0:
        return float("nan")
    return float(growth ** (1.0 / years) - 1.0)


def _hit_rate(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return float("nan")
    return float(np.mean(returns > 0))


def _max_drawdown(returns: np.ndarray) -> float:
    if len(returns) == 0:
        return float("nan")
    equity = np.cumprod(1.0 + returns)
    peak = np.maximum.accumulate(equity)
    return float(np.min(equity / peak - 1.0))


def block_bootstrap_ci(
    returns: pd.Series,
    statistic: str,
    block: int = 21,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Circular block bootstrap. Blocks keep short-run dependence."""
    values = pd.Series(returns, dtype=float).dropna().to_numpy()
    observed = _STATISTIC[statistic](values)
    if len(values) < block or n_boot < 1:
        return {"statistic": statistic, "observed": observed, "low": float("nan"), "high": float("nan"), "n": int(len(values))}
    rng = np.random.default_rng(seed)
    n = len(values)
    n_blocks = int(math.ceil(n / block))
    draws = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        sample = np.concatenate([values[np.arange(s, s + block) % n] for s in starts])[:n]
        draws[i] = _STATISTIC[statistic](sample)
    finite = draws[np.isfinite(draws)]
    if len(finite) == 0:
        low = high = float("nan")
    else:
        low = float(np.quantile(finite, alpha / 2))
        high = float(np.quantile(finite, 1 - alpha / 2))
    return {
        "statistic": statistic,
        "observed": observed,
        "low": low,
        "high": high,
        "n": int(n),
        "n_boot": int(n_boot),
        "block": int(block),
    }


_STATISTIC = {"cagr": _cagr, "sharpe": _sharpe, "hit_rate": _hit_rate}


def bootstrap_return_intervals(returns: pd.Series, block: int = 21, n_boot: int = 1000, seed: int = 0) -> dict:
    return {
        name: block_bootstrap_ci(returns, name, block=block, n_boot=n_boot, seed=seed)
        for name in ("cagr", "sharpe", "hit_rate")
    }


def bootstrap_mean_ci(values: pd.Series, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Bootstrap a mean, used for a series of daily rank ICs."""
    sample = pd.Series(values, dtype=float).dropna().to_numpy()
    observed = float(np.mean(sample)) if len(sample) else float("nan")
    if len(sample) < 2:
        return {"observed": observed, "low": float("nan"), "high": float("nan"), "n": int(len(sample))}
    rng = np.random.default_rng(seed)
    draws = np.array([float(np.mean(rng.choice(sample, size=len(sample), replace=True))) for _ in range(n_boot)])
    return {
        "observed": observed,
        "low": float(np.quantile(draws, alpha / 2)),
        "high": float(np.quantile(draws, 1 - alpha / 2)),
        "n": int(len(sample)),
    }


def fold_sharpes(returns: pd.Series, fold: int = 126) -> list[float]:
    """Non-overlapping fold Sharpes in the order of the series."""
    values = pd.Series(returns, dtype=float).dropna()
    scores = []
    for start in range(0, len(values) - fold + 1, fold):
        scores.append(_sharpe(values.iloc[start : start + fold].to_numpy()))
    return scores


def regime_masks(spy_close: pd.Series) -> dict[str, pd.Series]:
    """Bull/bear from the 200-day average, high/low vol from the median 21-day vol."""
    close = spy_close.dropna().astype(float)
    sma = close.rolling(200).mean()
    vol = close.pct_change().rolling(21).std()
    median_vol = float(vol.dropna().median()) if vol.notna().any() else float("nan")
    bull = close > sma
    return {
        "bull": bull.fillna(False),
        "bear": (close <= sma).fillna(False),
        "high_vol": (vol >= median_vol).fillna(False),
        "low_vol": (vol < median_vol).fillna(False),
        "vol_median": median_vol,
    }


def regime_performance(returns: pd.Series, spy_close: pd.Series) -> dict:
    masks = regime_masks(spy_close)
    out = {}
    aligned = pd.Series(returns, dtype=float).dropna()
    for name in ("bull", "bear", "high_vol", "low_vol"):
        mask = masks[name].reindex(aligned.index).fillna(False)
        subset = aligned[mask]
        out[name] = {
            "n": int(len(subset)),
            "total_return": float(np.prod(1.0 + subset.to_numpy()) - 1.0) if len(subset) else float("nan"),
            "sharpe": _sharpe(subset.to_numpy()) if len(subset) else float("nan"),
            "hit_rate": _hit_rate(subset.to_numpy()) if len(subset) else float("nan"),
        }
    return out


def expected_max_sharpe(n_trials: int) -> float:
    """Approximate expected maximum Sharpe under a zero-true-Sharpe null.

    For N independent trials the expected maximum of standard normals is about
    sqrt(2 log N). This is a multiple-testing haircut, not a proof.
    """
    if n_trials < 2:
        return 0.0
    return float(math.sqrt(2.0 * math.log(n_trials)))


def deflated_sharpe(returns: pd.Series, n_trials: int) -> dict:
    """Multiple-testing haircut on an annualized Sharpe.

    ``sqrt(2 log N)`` is the expected maximum of N standard normals. The
    annualized Sharpe estimator has a standard error of about ``sqrt(252 / T)``
    when the true Sharpe is near zero, so the expected maximum annualized
    Sharpe under the null is that standard error times ``sqrt(2 log N)``.
    ``deflated_z`` is the selected Sharpe minus that haircut, divided by the
    standard error. It is not a holdout result.
    """
    values = pd.Series(returns, dtype=float).dropna().to_numpy()
    sr = _sharpe(values)
    n = len(values)
    if n < 3 or not np.isfinite(sr):
        return {
            "sharpe": sr,
            "n_trials": int(n_trials),
            "deflated_z": float("nan"),
            "expected_max_sharpe": float("nan"),
        }
    standard_error = math.sqrt(TRADING_DAYS / (n - 1))
    sr0 = standard_error * expected_max_sharpe(max(n_trials, 2))
    return {
        "sharpe": sr,
        "n_trials": int(n_trials),
        "n_obs": int(n),
        "sharpe_standard_error": standard_error,
        "expected_max_sharpe": sr0,
        "deflated_z": float((sr - sr0) / standard_error),
        "note": "deflated_z uses the pre-holdout sample of the selected variant. A value near zero means the Sharpe does not clear the multiple-testing haircut.",
    }


def promotion_decision(candidates: list[dict], baseline_name: str = "baseline_12_1") -> dict:
    """Choose a default only from walk-forward Sharpe, then veto on the holdout.

    Each candidate dict needs name, wf_sharpe, holdout_total_return, holdout_max_drawdown.
    The holdout is not used to rank. It only rejects a variant that would make
    the holdout worse than the baseline.
    """
    baseline = next(row for row in candidates if row["name"] == baseline_name)
    challengers = [row for row in candidates if row["name"] != baseline_name]
    eligible = [
        row for row in challengers
        if np.isfinite(row["wf_sharpe"]) and row["wf_sharpe"] > baseline["wf_sharpe"]
    ]
    eligible.sort(key=lambda row: row["wf_sharpe"], reverse=True)
    chosen = baseline_name
    reason = "no variant beat the baseline walk-forward Sharpe"
    if eligible:
        winner = eligible[0]
        holdout_ok = (
            winner["holdout_total_return"] >= baseline["holdout_total_return"]
            and winner["holdout_max_drawdown"] >= baseline["holdout_max_drawdown"]
        )
        if holdout_ok:
            chosen = winner["name"]
            reason = "highest walk-forward Sharpe among variants that also did not degrade the holdout"
        else:
            reason = (
                f"{winner['name']} led on walk-forward Sharpe but degraded the holdout, so the baseline stays"
            )
    return {
        "default": chosen,
        "reason": reason,
        "n_variants_tested": len(challengers),
        "n_beat_walk_forward": len(eligible),
        "walk_forward_leader": eligible[0]["name"] if eligible else baseline_name,
    }
