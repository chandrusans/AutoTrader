"""Performance Monitoring: is a paper strategy behaving like its backtest said it would?

The verdict is stored in the registry, where the research agent reads it at the
start of the next round. That is the feedback loop.
"""

from __future__ import annotations

import math

import pandas as pd

from .config import TRADING_DAYS, Settings
from .metrics import max_drawdown, sharpe
from .registry import Registry

MIN_DAYS = 10


def review(registry: Registry, deployment_id: int, settings: Settings) -> dict:
    """Compare live paper results with backtest expectations and record a verdict.

    Verdicts: too_early, on_track, watch, degraded. A degraded strategy is
    paused; a person decides whether to resume or stop it.
    """
    deployment = registry.deployment(deployment_id)
    experiment = registry.get(deployment["experiment_id"])
    expected = experiment["train"]
    curve = registry.equity_curve(deployment_id)

    report: dict = {"deployment_id": deployment_id, "strategy": experiment["name"], "days": len(curve), "findings": []}
    if len(curve) < MIN_DAYS:
        report["findings"].append(f"only {len(curve)} days of paper trading; need {MIN_DAYS} before judging")
        registry.add_monitor_report(deployment_id, "too_early", report)
        return {"verdict": "too_early", **report}

    equity = pd.Series([deployment["initial_equity"], *[row["equity"] for row in curve]], dtype=float)
    returns = equity.pct_change().dropna()
    n = len(returns)

    expected_vol = float(expected.get("volatility") or 0.0)
    expected_daily = float(expected.get("sharpe") or 0.0) * expected_vol / TRADING_DAYS
    daily_vol = expected_vol / math.sqrt(TRADING_DAYS)
    shortfall_z = (float(returns.sum()) - n * expected_daily) / (daily_vol * math.sqrt(n)) if daily_vol > 0 else 0.0
    realised_vol = float(returns.std(ddof=1) * math.sqrt(TRADING_DAYS)) if n > 1 else 0.0
    drawdown = max_drawdown(returns)
    expected_drawdown = float(expected.get("max_drawdown") or 0.0)

    report.update({
        "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1.0),
        "realised_sharpe": sharpe(returns),
        "expected_sharpe": expected.get("sharpe"),
        "realised_volatility": realised_vol,
        "expected_volatility": expected_vol,
        "max_drawdown": drawdown,
        "backtest_max_drawdown": expected_drawdown,
        "shortfall_z": shortfall_z,
        "average_exposure": float(pd.Series([row["exposure"] for row in curve]).mean()),
        "expected_exposure": expected.get("exposure"),
    })

    degraded, watch = [], []
    if shortfall_z <= -2.5:
        degraded.append(f"returns are {abs(shortfall_z):.1f} standard deviations below what the backtest implies")
    elif shortfall_z <= -1.5:
        watch.append(f"returns are {abs(shortfall_z):.1f} standard deviations below what the backtest implies")
    if expected_drawdown > 0 and drawdown >= 1.25 * expected_drawdown:
        degraded.append(f"drawdown {drawdown:.1%} is beyond the worst the backtest saw ({expected_drawdown:.1%})")
    elif expected_drawdown > 0 and drawdown >= 0.75 * expected_drawdown:
        watch.append(f"drawdown {drawdown:.1%} is approaching the backtest's worst ({expected_drawdown:.1%})")
    if expected_vol > 0 and realised_vol > 1.75 * expected_vol:
        watch.append(f"volatility {realised_vol:.1%} is well above the backtest's {expected_vol:.1%}")
    if deployment["status"] == "paused":
        watch.append(f"deployment is paused: {deployment['status_reason']}")

    verdict = "degraded" if degraded else "watch" if watch else "on_track"
    report["findings"] = degraded + watch or ["performance is within the range the backtest implies"]
    registry.add_monitor_report(deployment_id, verdict, report)
    if verdict == "degraded" and deployment["status"] == "active":
        registry.set_deployment_status(deployment_id, "paused", "monitoring: " + "; ".join(degraded))
    return {"verdict": verdict, **report}
