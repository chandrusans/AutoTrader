"""Risk Engine: exposure limits, volatility targeting, circuit breaker, pre-trade checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import TRADING_DAYS, RiskConfig, kill_switch_path
from .data import MarketData


def apply_limits(weights: pd.DataFrame, data: MarketData, risk: RiskConfig) -> pd.DataFrame:
    """Clip target weights to the risk limits. Long-only, never adds exposure."""
    limited = weights.clip(lower=0.0, upper=risk.max_position_weight)
    gross = limited.sum(axis=1)
    over = gross > risk.max_gross_exposure
    if over.any():
        scale = pd.Series(1.0, index=limited.index)
        scale[over] = risk.max_gross_exposure / gross[over]
        limited = limited.mul(scale, axis=0)
    if risk.vol_target is not None:
        limited = limited.mul(_vol_scale(limited, data, risk), axis=0)
    return limited


def _vol_scale(weights: pd.DataFrame, data: MarketData, risk: RiskConfig) -> pd.Series:
    """Scale-down factor from trailing realised volatility, known at each close."""
    asset_returns = data.close.pct_change(fill_method=None).fillna(0.0)
    portfolio = (weights.shift(1).fillna(0.0) * asset_returns).sum(axis=1)
    realised = portfolio.rolling(risk.vol_lookback, min_periods=risk.vol_lookback).std() * np.sqrt(TRADING_DAYS)
    scale = (risk.vol_target / realised.replace(0.0, np.nan)).clip(upper=1.0)
    return scale.fillna(1.0)


def circuit_breaker(net: pd.Series, exposure: pd.Series, risk: RiskConfig, cost_rate: float) -> tuple[pd.Series, pd.Series]:
    """Go flat for a cool-off period once drawdown from the peak exceeds the limit.

    Returns the adjusted daily returns and a boolean series marking halted days.
    Liquidation and re-entry are charged at the cost rate on the exposure held.
    """
    values = net.to_numpy(dtype=float)
    held = exposure.to_numpy(dtype=float)
    out = np.zeros_like(values)
    halted = np.zeros(len(values), dtype=bool)
    equity, peak, remaining = 1.0, 1.0, 0
    for t, value in enumerate(values):
        if remaining > 0:
            halted[t] = True
            remaining -= 1
            if remaining == 0:
                out[t] = -cost_rate * held[t]   # buying back in
                equity *= 1.0 + out[t]
                peak = equity                   # start measuring afresh
            continue
        out[t] = value
        equity *= 1.0 + value
        peak = max(peak, equity)
        if equity / peak - 1.0 <= -risk.drawdown_halt:
            out[t] -= cost_rate * held[t]       # selling out
            equity *= 1.0 - cost_rate * held[t]
            remaining = risk.halt_cooloff_days
    return pd.Series(out, index=net.index), pd.Series(halted, index=net.index)


@dataclass(frozen=True)
class Order:
    symbol: str
    weight_change: float   # signed fraction of equity
    target_weight: float


def pre_trade_violations(orders: list[Order], risk: RiskConfig) -> list[str]:
    """Reasons to refuse a batch of paper orders. Empty means it may go."""
    problems: list[str] = []
    if kill_switch_path().exists():
        problems.append(f"kill switch is on ({kill_switch_path()})")
    for order in orders:
        if order.target_weight < -1e-9:
            problems.append(f"{order.symbol}: short positions are not allowed")
        if order.target_weight > risk.max_position_weight + 1e-9:
            problems.append(f"{order.symbol}: target {order.target_weight:.1%} exceeds position limit {risk.max_position_weight:.0%}")
        if abs(order.weight_change) > risk.max_order_weight + 1e-9:
            problems.append(f"{order.symbol}: order of {abs(order.weight_change):.1%} exceeds order limit {risk.max_order_weight:.0%}")
    gross = sum(max(o.target_weight, 0.0) for o in orders)
    if gross > risk.max_gross_exposure + 1e-9:
        problems.append(f"gross exposure {gross:.1%} exceeds limit {risk.max_gross_exposure:.0%}")
    return problems
