"""Backtest Engine: daily simulation with next-open execution and trading costs.

Timeline for a decision made at the close of day t:
  day t+1 open   trade to the new target weights (costs charged on turnover)
  day t+1 close  the new weights earn the open-to-close return
  day t+2 open   they earn the close-to-open gap, then the next trade happens

Weights are treated as rebalanced to target each day; drift between rebalances
is not modelled, which slightly understates turnover for buy-and-hold periods.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .config import CostConfig, RiskConfig
from .data import MarketData
from .risk import apply_limits, circuit_breaker
from .signals import target_weights
from .spec import StrategySpec


@dataclass(frozen=True)
class BacktestResult:
    returns: pd.Series        # net daily return
    gross: pd.Series          # before costs and circuit breaker
    turnover: pd.Series       # fraction of equity traded each day
    weights: pd.DataFrame     # weights held into each day's close
    halted: pd.Series         # True on days the circuit breaker kept the book flat
    n_trades: int

    @property
    def exposure(self) -> pd.Series:
        return self.weights.sum(axis=1).where(~self.halted, 0.0)

    @property
    def equity(self) -> pd.Series:
        return (1.0 + self.returns).cumprod()

    def slice(self, start=None, end=None) -> "BacktestResult":
        held = self.weights.loc[start:end]
        entries = ((held > 0) & (held.shift(1).fillna(0.0) <= 0)).to_numpy().sum()
        return BacktestResult(
            self.returns.loc[start:end], self.gross.loc[start:end], self.turnover.loc[start:end],
            held, self.halted.loc[start:end], int(entries),
        )


def simulate(data: MarketData, targets: pd.DataFrame, costs: CostConfig, risk: RiskConfig | None = None) -> BacktestResult:
    """Run target weights (decided at each close) through the execution model."""
    targets = targets.reindex(index=data.dates, columns=data.symbols).fillna(0.0)
    held = targets.shift(1).fillna(0.0)          # held from the open of day t
    carried = targets.shift(2).fillna(0.0)       # held overnight into day t

    overnight = (data.open / data.close.shift(1) - 1.0).fillna(0.0)
    intraday = (data.close / data.open - 1.0).fillna(0.0)
    gross = (1.0 + (carried * overnight).sum(axis=1)) * (1.0 + (held * intraday).sum(axis=1)) - 1.0

    turnover = (held - carried).abs().sum(axis=1)
    net = gross - turnover * costs.rate
    halted = pd.Series(False, index=data.dates)
    if risk is not None:
        net, halted = circuit_breaker(net, held.sum(axis=1), risk, costs.rate)

    entries = ((held > 0) & (carried <= 0)).to_numpy().sum()
    return BacktestResult(net, gross, turnover, held, halted, int(entries))


def run_backtest(
    spec: StrategySpec,
    data: MarketData,
    costs: CostConfig,
    risk: RiskConfig,
    benchmark: str | None = None,
) -> BacktestResult:
    targets = apply_limits(target_weights(spec, data, benchmark), data, risk)
    return simulate(data, targets, costs, risk)


def buy_and_hold(data: MarketData, symbol: str) -> pd.Series:
    """Close-to-close return of holding one symbol, as a reference line."""
    return data.close[symbol].pct_change(fill_method=None).fillna(0.0)
