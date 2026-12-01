"""Quant Evaluation: performance statistics and luck-adjusted significance."""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

from .backtest import BacktestResult
from .config import TRADING_DAYS

_NORMAL = NormalDist()
_EULER_GAMMA = 0.5772156649015329


def sharpe(returns: pd.Series | np.ndarray) -> float:
    values = np.asarray(returns, dtype=float)
    if len(values) < 2:
        return 0.0
    std = values.std(ddof=1)
    if not np.isfinite(std) or std < 1e-12:
        return 0.0
    return float(values.mean() / std * math.sqrt(TRADING_DAYS))


def max_drawdown(returns: pd.Series) -> float:
    """Largest peak-to-trough loss, as a positive fraction."""
    if len(returns) == 0:
        return 0.0
    equity = (1.0 + returns).cumprod()
    peak = equity.cummax().clip(lower=1.0)
    return float(-(equity / peak - 1.0).min())


def summarize(result: BacktestResult, benchmark: pd.Series | None = None) -> dict:
    """Headline statistics for one backtest window."""
    returns = result.returns
    n = len(returns)
    if n == 0:
        return {"n_days": 0}
    years = n / TRADING_DAYS
    total = float((1.0 + returns).prod() - 1.0)
    cagr = (1.0 + total) ** (1.0 / years) - 1.0 if total > -1.0 and years > 0 else -1.0
    vol = float(returns.std(ddof=1) * math.sqrt(TRADING_DAYS)) if n > 1 else 0.0
    downside = returns[returns < 0]
    downside_vol = float(math.sqrt((downside**2).sum() / n) * math.sqrt(TRADING_DAYS)) if n else 0.0
    drawdown = max_drawdown(returns)
    stats = {
        "n_days": int(n),
        "total_return": total,
        "cagr": float(cagr),
        "volatility": vol,
        "sharpe": sharpe(returns),
        "sortino": float(returns.mean() * TRADING_DAYS / downside_vol) if downside_vol > 1e-12 else 0.0,
        "max_drawdown": drawdown,
        "calmar": float(cagr / drawdown) if drawdown > 1e-12 else 0.0,
        "exposure": float(result.exposure.mean()),
        "annual_turnover": float(result.turnover.mean() * TRADING_DAYS),
        "n_trades": int(result.n_trades),
        "pct_days_halted": float(result.halted.mean()),
        "skew": float(returns.skew()) if n > 2 else 0.0,
        "kurtosis": float(returns.kurt() + 3.0) if n > 3 else 3.0,
    }
    if benchmark is not None:
        bench = benchmark.reindex(returns.index).fillna(0.0)
        bench_total = float((1.0 + bench).prod() - 1.0)
        bench_cagr = (1.0 + bench_total) ** (1.0 / years) - 1.0 if years > 0 else 0.0
        variance = float(bench.var(ddof=1)) if n > 1 else 0.0
        beta = float(returns.cov(bench) / variance) if variance > 1e-12 else 0.0
        active = returns - bench
        stats.update({
            "benchmark_cagr": float(bench_cagr),
            "benchmark_sharpe": sharpe(bench),
            "benchmark_max_drawdown": max_drawdown(bench),
            "beta": beta,
            "alpha": float((returns.mean() - beta * bench.mean()) * TRADING_DAYS),
            "correlation": float(returns.corr(bench)) if variance > 1e-12 and vol > 1e-12 else 0.0,
            "information_ratio": sharpe(active),
        })
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in stats.items()}


def probabilistic_sharpe(annual_sharpe: float, n_days: int, skew: float, kurtosis: float, threshold_annual: float = 0.0) -> float:
    """Probability the true Sharpe exceeds a threshold (Bailey and Lopez de Prado)."""
    if n_days < 3:
        return 0.0
    sr = annual_sharpe / math.sqrt(TRADING_DAYS)
    target = threshold_annual / math.sqrt(TRADING_DAYS)
    variance = 1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr * sr
    if variance <= 0:
        return 0.0
    return float(_NORMAL.cdf((sr - target) * math.sqrt(n_days - 1) / math.sqrt(variance)))


def expected_max_sharpe(n_trials: int, n_days: int) -> float:
    """Annualised Sharpe the best of n worthless strategies would show by luck alone."""
    if n_trials < 2 or n_days < 3:
        return 0.0
    spread = math.sqrt(1.0 / (n_days - 1))
    quantile = (1.0 - _EULER_GAMMA) * _NORMAL.inv_cdf(1.0 - 1.0 / n_trials) + _EULER_GAMMA * _NORMAL.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return float(spread * quantile * math.sqrt(TRADING_DAYS))


def deflated_sharpe(annual_sharpe: float, n_days: int, skew: float, kurtosis: float, n_trials: int) -> float:
    """Probability the Sharpe is real after accounting for how many strategies were tried."""
    return probabilistic_sharpe(annual_sharpe, n_days, skew, kurtosis, expected_max_sharpe(n_trials, n_days))


def bootstrap_sharpe_quantile(returns: pd.Series, samples: int, block: int, quantile: float, seed: int) -> float:
    """Lower quantile of the Sharpe ratio under a block bootstrap of daily returns."""
    values = returns.to_numpy(dtype=float)
    n = len(values)
    if n < block * 2:
        return 0.0
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block)
    starts = rng.integers(0, n - block + 1, size=(samples, n_blocks))
    index = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(samples, -1)[:, :n]
    resampled = values[index]
    std = resampled.std(axis=1, ddof=1)
    ratios = np.where(std > 1e-12, resampled.mean(axis=1) / np.where(std > 1e-12, std, 1.0), 0.0) * math.sqrt(TRADING_DAYS)
    return float(np.quantile(ratios, quantile))
