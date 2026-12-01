"""The specialists' tools: market, quant and risk analysis computed from data.

These are plain calculations. The agents interpret them; they never replace
them. Everything here runs on the training period only, so nothing derived from
it can leak the holdout into the research loop.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from .backtest import BacktestResult, buy_and_hold, run_backtest
from .config import TRADING_DAYS, Settings
from .data import MarketData
from .metrics import expected_max_sharpe, max_drawdown, sharpe
from .spec import StrategySpec, style_of


def _r(value, digits: int = 3):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return round(float(value), digits)


def _annual(returns: pd.Series) -> float:
    return float(returns.mean() * TRADING_DAYS) if len(returns) else 0.0


def uptrend(data: MarketData, symbol: str, window: int = 200) -> pd.Series:
    """True on days the symbol closed above its long moving average the day before."""
    close = data.close[symbol]
    return (close > close.rolling(window, min_periods=window).mean()).shift(1, fill_value=False)


# ---- Market Analyst -------------------------------------------------------

def market_brief(data: MarketData, benchmark: str) -> dict:
    """Trends, volatility and regimes across the universe, as of the last training day."""
    close = data.close
    returns = close.pct_change(fill_method=None)
    sma = close.rolling(200, min_periods=200).mean()
    vol = returns.rolling(60, min_periods=60).std() * np.sqrt(TRADING_DAYS)
    last = close.index[-1]

    assets = []
    for symbol in data.symbols:
        history = vol[symbol].dropna()
        series = close[symbol].dropna()
        if len(series) < 260 or history.empty:
            continue
        assets.append({
            "symbol": symbol,
            "trend": "up" if close.at[last, symbol] > sma.at[last, symbol] else "down",
            "return_3m": _r(series.iloc[-1] / series.iloc[-64] - 1),
            "return_12m": _r(series.iloc[-1] / series.iloc[-253] - 1),
            "volatility_60d": _r(history.iloc[-1]),
            "volatility_percentile": _r((history <= history.iloc[-1]).mean(), 2),
            "buy_and_hold_sharpe": _r(sharpe(returns[symbol].dropna()), 2),
            "max_drawdown": _r(max_drawdown(returns[symbol].dropna())),
        })

    regime = uptrend(data, benchmark)
    bench = returns[benchmark].fillna(0.0)
    switches = int((regime != regime.shift(1)).sum() - 1)
    run = int((regime[::-1] == regime.iloc[-1]).cummin().sum())
    bench_vol = bench.rolling(20, min_periods=20).std() * np.sqrt(TRADING_DAYS)

    above = (close > sma).where(sma.notna())
    recent = returns.iloc[-250:].corr().to_numpy()
    full = returns.corr().to_numpy()
    off_diagonal = ~np.eye(len(data.symbols), dtype=bool)

    return {
        "as_of": str(last.date()),
        "history_start": str(close.index[0].date()),
        "benchmark": {
            "symbol": benchmark,
            "regime_now": "uptrend" if bool(regime.iloc[-1]) else "downtrend",
            "days_in_current_regime": run,
            "share_of_days_in_uptrend": _r(regime.mean(), 2),
            "regime_switches": switches,
            "annual_return_in_uptrends": _r(_annual(bench[regime])),
            "annual_return_in_downtrends": _r(_annual(bench[~regime])),
            "volatility_in_uptrends": _r(bench[regime].std() * np.sqrt(TRADING_DAYS)),
            "volatility_in_downtrends": _r(bench[~regime].std() * np.sqrt(TRADING_DAYS)),
            "volatility_20d_now": _r(bench_vol.iloc[-1]),
            "volatility_20d_percentile": _r((bench_vol.dropna() <= bench_vol.iloc[-1]).mean(), 2),
        },
        "breadth": {
            "share_of_assets_in_uptrend_now": _r(above.iloc[-1].mean(), 2),
            "average_share_in_uptrend": _r(above.mean(axis=1).mean(), 2),
        },
        "correlation": {
            "average_pairwise_full_history": _r(np.nanmean(full[off_diagonal]), 2),
            "average_pairwise_last_250_days": _r(np.nanmean(recent[off_diagonal]), 2),
        },
        "dispersion_of_12m_returns": _r(np.std([a["return_12m"] for a in assets if a["return_12m"] is not None])),
        "assets": assets,
    }


# ---- Risk Reviewer --------------------------------------------------------

def drawdown_episodes(returns: pd.Series, top: int = 3) -> list[dict]:
    """The deepest peak-to-recovery episodes."""
    equity = (1.0 + returns).cumprod()
    peak = equity.cummax().clip(lower=1.0)
    underwater = equity / peak - 1.0
    in_drawdown = underwater < 0
    groups = (in_drawdown != in_drawdown.shift(1, fill_value=False)).cumsum()[in_drawdown]
    episodes = []
    for _, chunk in underwater[in_drawdown].groupby(groups):
        trough = chunk.idxmin()
        recovered = chunk.index[-1] != underwater.index[-1]
        episodes.append({
            "start": str(chunk.index[0].date()),
            "trough": str(trough.date()),
            "recovered": str(chunk.index[-1].date()) if recovered else None,
            "depth": _r(-chunk.min()),
            "trading_days": int(len(chunk)),
        })
    return sorted(episodes, key=lambda e: e["depth"], reverse=True)[:top]


def risk_review(spec: StrategySpec, data: MarketData, settings: Settings, result: BacktestResult | None = None) -> dict:
    """Where and how a strategy loses money, on the training period."""
    result = result or run_backtest(spec, data, settings.costs, settings.risk, settings.benchmark)
    returns = result.returns
    bench = buy_and_hold(data, settings.benchmark)
    up = uptrend(data, settings.benchmark)
    bench_vol = bench.rolling(20, min_periods=20).std().shift(1)
    calm = bench_vol <= bench_vol.median()
    turbulent = bench_vol > bench_vol.median()

    def bucket(mask: pd.Series) -> dict:
        part = returns[mask]
        return {"share_of_days": _r(mask.mean(), 2), "annual_return": _r(_annual(part)), "sharpe": _r(sharpe(part), 2)}

    down_days = bench < 0
    variance = float(bench[down_days].var(ddof=1)) if down_days.sum() > 2 else 0.0
    downside_beta = float(returns[down_days].cov(bench[down_days]) / variance) if variance > 1e-12 else 0.0
    monthly = (1.0 + returns).groupby([returns.index.year, returns.index.month]).prod() - 1.0
    equity = (1.0 + returns).cumprod()
    under_water = float((equity < equity.cummax().clip(lower=1.0) - 1e-12).mean())

    held = result.weights
    weight_days = held.sum()
    total = float(weight_days.sum())
    top_names = [{"symbol": s, "share_of_exposure": _r(w / total, 2)} for s, w in weight_days.nlargest(3).items()] if total > 0 else []
    episodes = drawdown_episodes(returns)
    tail = float(returns.quantile(0.05))
    correlation = float(returns.corr(bench)) if returns.std() > 1e-12 else 0.0

    review = {
        "sharpe": _r(sharpe(returns), 2),
        "benchmark_sharpe": _r(sharpe(bench), 2),
        "annual_turnover": _r(result.turnover.mean() * TRADING_DAYS, 1),
        "drawdown_episodes": episodes,
        "share_of_days_under_water": _r(under_water, 2),
        "when_benchmark_in_uptrend": bucket(up),
        "when_benchmark_in_downtrend": bucket(~up),
        "when_market_calm": bucket(calm),
        "when_market_turbulent": bucket(turbulent),
        "worst_day": _r(returns.min()),
        "worst_month": _r(monthly.min()),
        "daily_var_95": _r(-tail),
        "daily_cvar_95": _r(-returns[returns <= tail].mean()),
        "correlation_with_benchmark": _r(correlation, 2),
        "downside_beta": _r(downside_beta, 2),
        "average_exposure": _r(result.exposure.mean(), 2),
        "average_positions": _r((held > 0).sum(axis=1).mean(), 1),
        "top_holdings": top_names,
        "share_of_days_halted_by_circuit_breaker": _r(result.halted.mean(), 3),
    }
    review["flags"] = _risk_flags(review, settings)
    return review


def _risk_flags(review: dict, settings: Settings) -> list[str]:
    """Rule-based weaknesses. Blunt on purpose: these are prompts for a closer look."""
    flags = []
    down, up = review["when_benchmark_in_downtrend"], review["when_benchmark_in_uptrend"]
    calm, rough = review["when_market_calm"], review["when_market_turbulent"]
    if down["sharpe"] is not None and down["sharpe"] < 0 and (down["share_of_days"] or 0) >= 0.05:
        flags.append(f"loses money when the benchmark is in a downtrend (Sharpe {down['sharpe']:.2f} on {down['share_of_days']:.0%} of days; {up['sharpe']:.2f} in uptrends)")
    if rough["sharpe"] is not None and calm["sharpe"] is not None and rough["sharpe"] < 0.4 * calm["sharpe"]:
        flags.append(f"the edge fades in turbulent markets (Sharpe {rough['sharpe']:.2f} versus {calm['sharpe']:.2f} in calm ones)")
    if review["sharpe"] is not None and review["benchmark_sharpe"] is not None and review["sharpe"] < review["benchmark_sharpe"]:
        flags.append(f"risk-adjusted return is below buy-and-hold (Sharpe {review['sharpe']:.2f} versus {review['benchmark_sharpe']:.2f})")
    if (review["correlation_with_benchmark"] or 0) > 0.8:
        flags.append(f"mostly benchmark exposure (correlation {review['correlation_with_benchmark']:.2f}); little independent edge")
    if (review["downside_beta"] or 0) > 0.6:
        flags.append(f"falls with the market: downside beta {review['downside_beta']:.2f}")
    if review["top_holdings"] and review["top_holdings"][0]["share_of_exposure"] > 0.35:
        top = review["top_holdings"][0]
        flags.append(f"concentrated: {top['symbol']} is {top['share_of_exposure']:.0%} of all exposure")
    if review["drawdown_episodes"]:
        worst = review["drawdown_episodes"][0]
        if worst["trading_days"] > 2 * TRADING_DAYS:
            flags.append(f"slow to recover: the worst drawdown ({worst['depth']:.0%}) lasted {worst['trading_days']} trading days")
        if worst["depth"] > 0.8 * settings.risk.drawdown_halt:
            flags.append(f"worst drawdown {worst['depth']:.0%} came close to the {settings.risk.drawdown_halt:.0%} halt limit")
    if (review["share_of_days_halted_by_circuit_breaker"] or 0) > 0.01:
        flags.append(f"relied on the circuit breaker: flat on {review['share_of_days_halted_by_circuit_breaker']:.1%} of days after breaching the drawdown limit")
    if (review["annual_turnover"] or 0) > 25:
        flags.append(f"high turnover ({review['annual_turnover']:.0f}x a year) makes results sensitive to execution costs")
    return flags


# ---- Quant Analyst --------------------------------------------------------

def quant_review(experiments: list[dict], all_trials: int, data: MarketData, settings: Settings) -> dict:
    """Statistics across one run's experiments (in-sample numbers and pass/fail only)."""
    by_style: dict[str, Counter] = defaultdict(Counter)
    sharpes = []
    for item in experiments:
        style = style_of(item["spec"])
        gate = item["failed_gate"]
        outcome = "validated" if item["status"] != "rejected" else ("holdout" if gate and gate.startswith("holdout") else "in_sample")
        by_style[style]["tested"] += 1
        by_style[style][outcome] += 1
        sharpes.append(item["train"].get("sharpe") or 0.0)

    passed = [i for i in experiments if i["status"] != "rejected"]
    overlap = None
    if len(passed) >= 2:
        series = {i["id"]: run_backtest(i["spec"], data, settings.costs, settings.risk, settings.benchmark).returns for i in passed[:12]}
        matrix = pd.DataFrame(series).corr()
        values = matrix.to_numpy()[~np.eye(len(matrix), dtype=bool)]
        pairs = [(a, b, matrix.at[a, b]) for i, a in enumerate(matrix.index) for b in matrix.columns[i + 1:]]
        eigen = np.linalg.eigvalsh(matrix.to_numpy())
        overlap = {
            "strategies_compared": len(matrix),
            "average_pairwise_correlation": _r(values.mean(), 2),
            "effective_independent_strategies": _r(eigen.sum() ** 2 / (eigen ** 2).sum(), 1),
            "near_duplicate_pairs": [{"a": int(a), "b": int(b), "correlation": _r(c, 2)} for a, b, c in pairs if c > 0.9][:10],
        }

    n_days = experiments[0]["train"].get("n_days", 0) if experiments else 0
    gates = Counter(("holdout" if i["failed_gate"] in ("holdout_sharpe", "holdout_drawdown") else i["failed_gate"]) for i in experiments if i["status"] == "rejected")
    return {
        "tested_this_run": len(experiments),
        "passed_every_gate": len(passed),
        "trials_on_this_dataset": all_trials,
        "luck_hurdle_sharpe": _r(expected_max_sharpe(max(all_trials, 1), n_days), 2) if n_days else None,
        "in_sample_sharpe": {
            "best": _r(max(sharpes), 2) if sharpes else None,
            "median": _r(float(np.median(sharpes)), 2) if sharpes else None,
            "share_above_screening_bar": _r(float(np.mean([s >= settings.validation.min_sharpe for s in sharpes])), 2) if sharpes else None,
        },
        "by_style": {style: dict(counts) for style, counts in sorted(by_style.items())},
        "rejections_by_gate": dict(gates),
        "overlap_among_passed": overlap,
    }
