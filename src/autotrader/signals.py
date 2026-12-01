"""Strategy Engine, part 2: turn a spec into target weights.

``target_weights(...).loc[t]`` is the portfolio decided at the close of day t,
using nothing after t. The backtest and the paper trader both execute it at the
next day's open.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import MarketData
from .indicators import IndicatorCache
from .spec import Condition, StrategySpec


def _condition(cond: Condition, cache: IndicatorCache) -> pd.DataFrame:
    left, right = cache.get(cond.left), cache.get(cond.right)
    if cond.op == ">":
        return left > right
    if cond.op == "<":
        return left < right
    if cond.op == "crosses_above":
        return (left > right) & (left.shift(1) <= right.shift(1))
    if cond.op == "crosses_below":
        return (left < right) & (left.shift(1) >= right.shift(1))
    raise ValueError(f"unknown operator {cond.op!r}")


def rebalance_days(dates: pd.DatetimeIndex, frequency: str) -> np.ndarray:
    """First trading day of each period. Known on the day itself, so no look-ahead."""
    if frequency == "daily":
        return np.ones(len(dates), dtype=bool)
    if frequency == "weekly":
        period = dates.isocalendar().week.to_numpy() + 100 * dates.isocalendar().year.to_numpy()
    elif frequency == "monthly":
        period = dates.month.to_numpy() + 100 * dates.year.to_numpy()
    else:
        raise ValueError(f"unknown rebalance frequency {frequency!r}")
    mask = np.ones(len(dates), dtype=bool)
    mask[1:] = period[1:] != period[:-1]
    return mask


def candidate_states(spec: StrategySpec, data: MarketData, cache: IndicatorCache | None = None) -> pd.DataFrame:
    """True where a symbol is in its long state at the close of each day."""
    cache = cache or IndicatorCache(data)
    close = data.close.to_numpy()
    n_days, n_sym = close.shape

    entry_ok = np.ones((n_days, n_sym), dtype=bool)
    for cond in spec.entry:
        entry_ok &= _condition(cond, cache).to_numpy(dtype=bool)
    if spec.exit:
        exit_hit = np.zeros((n_days, n_sym), dtype=bool)
        for cond in spec.exit:
            exit_hit |= _condition(cond, cache).to_numpy(dtype=bool)
    else:
        exit_hit = ~entry_ok

    holding = np.zeros(n_sym, dtype=bool)
    armed = np.ones(n_sym, dtype=bool)
    entry_price = np.full(n_sym, np.nan)
    held_days = np.zeros(n_sym, dtype=int)
    states = np.zeros((n_days, n_sym), dtype=bool)

    for t in range(n_days):
        price = close[t]
        valid = ~np.isnan(price)

        leaving = holding & (exit_hit[t] | ~valid)
        if spec.stop_loss_pct is not None:
            with np.errstate(invalid="ignore"):
                leaving |= holding & (price <= entry_price * (1.0 - spec.stop_loss_pct))
        if spec.max_holding_days is not None:
            leaving |= holding & (held_days >= spec.max_holding_days)
        holding &= ~leaving
        armed &= ~leaving              # one trade per signal episode
        armed |= ~entry_ok[t]          # re-armed once the entry condition resets

        entering = ~holding & ~leaving & armed & entry_ok[t] & valid
        holding |= entering
        entry_price[entering] = price[entering]
        held_days[entering] = 0
        held_days[holding] += 1
        states[t] = holding

    return pd.DataFrame(states, index=data.dates, columns=data.symbols)


def target_weights(spec: StrategySpec, data: MarketData, benchmark: str | None = None) -> pd.DataFrame:
    cache = IndicatorCache(data)
    states = candidate_states(spec, data, cache).to_numpy()
    n_days, n_sym = states.shape
    rebalance = rebalance_days(data.dates, spec.rebalance)

    rank_values = None
    if spec.ranking is not None:
        rank_values = cache.get(spec.ranking.by).to_numpy(dtype=float)
        if spec.ranking.descending:
            rank_values = -rank_values

    regime_ok = np.ones(n_days, dtype=bool)
    if spec.regime_filter is not None:
        if benchmark is None or benchmark not in data.symbols:
            raise ValueError("a regime filter needs the benchmark symbol in the data")
        regime_ok = _condition(spec.regime_filter, cache)[benchmark].to_numpy(dtype=bool)

    weights = np.zeros((n_days, n_sym))
    selected = np.zeros(n_sym, dtype=bool)
    for t in range(n_days):
        if rebalance[t]:
            candidates = states[t].copy()
            if rank_values is not None:
                candidates &= ~np.isnan(rank_values[t])
                index = np.flatnonzero(candidates)
                order = index[np.argsort(rank_values[t][index], kind="stable")]
                selected = np.zeros(n_sym, dtype=bool)
                selected[order[: spec.max_positions]] = True
            else:
                selected = candidates
        else:
            selected = selected & states[t]
        count = int(selected.sum())
        if count and regime_ok[t]:
            weights[t, selected] = 1.0 / max(count, spec.max_positions)

    return pd.DataFrame(weights, index=data.dates, columns=data.symbols)
