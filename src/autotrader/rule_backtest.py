"""Backtest engine for rule strategies: trades, costs, equity and the key metrics.

The trades come from ``rule_runtime.simulate``, the event-driven logic every
strategy was reviewed against. This module adds what a backtest needs on top:
trading costs, an equity curve, and the numbers a strategy is judged by.

Equity moves when a trade closes (positions are not marked to market while
open), so drawdown here is the closed-trade drawdown.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import rule_runtime as rt
from .calendars import bar_length
from .dataset import ResearchDataset
from .rule_engine import run_rules
from .rulespec import RuleSpec


@dataclass(frozen=True)
class FxCosts:
    """What a round trip costs, in basis points of notional.

    The price data is one side of the quote, so the spread is paid once per
    round trip. Defaults are deliberately on the expensive side for a major
    pair: about 0.9 pip of spread, a typical ECN commission, and a little
    slippage on each fill.
    """

    spread_bps: float = 0.8
    commission_bps_per_side: float = 0.3
    slippage_bps_per_side: float = 0.1

    @property
    def round_trip_bps(self) -> float:
        return self.spread_bps + 2.0 * (self.commission_bps_per_side + self.slippage_bps_per_side)

    def scaled(self, multiple: float) -> "FxCosts":
        return FxCosts(self.spread_bps * multiple, self.commission_bps_per_side * multiple, self.slippage_bps_per_side * multiple)


def _r(value, digits: int = 4):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return round(float(value), digits)


def t_stat(values) -> float | None:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 3 or x.std(ddof=1) == 0:
        return None
    return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x))))


def profit_factor(pnl) -> float | None:
    """Gross profit divided by gross loss. None when there are no losing trades to divide by."""
    x = np.asarray(pnl, dtype=float)
    losses = -x[x < 0].sum()
    return float(x[x > 0].sum() / losses) if losses > 0 else None


def drawdown(equity: np.ndarray) -> float:
    """Largest peak-to-trough decline of an equity path that starts at 1, as a positive fraction."""
    if len(equity) == 0:
        return 0.0
    path = np.concatenate([[1.0], equity])
    return float((1.0 - path / np.maximum.accumulate(path)).max())


@dataclass
class RuleBacktest:
    spec: RuleSpec
    trades: pd.DataFrame          # one row per trade, with net_bps, pnl (fraction of equity) and equity after it
    metrics: dict
    costs: FxCosts
    days: int                     # trading days in the window
    bars: int

    def summary(self) -> dict:
        keys = ("net_return", "profit_factor", "max_drawdown", "expectancy_bps", "expectancy_r", "t_stat", "trades", "win_rate")
        return {k: self.metrics.get(k) for k in keys}


def price_trades(trades: pd.DataFrame, costs: FxCosts) -> pd.DataFrame:
    """Apply costs and compound: adds net_bps, pnl and equity columns."""
    priced = trades.copy()
    priced["net_bps"] = priced["return_bps"] - costs.round_trip_bps
    priced["pnl"] = priced["size"] * priced["net_bps"] / 1e4
    priced["equity"] = (1.0 + priced["pnl"]).cumprod()
    return priced


def measure(trades: pd.DataFrame, days: int, bars: int, step_minutes: int, costs: FxCosts) -> dict:
    """The key evaluation metrics for a priced trade list."""
    n = len(trades)
    if n == 0:
        return {"trades": 0, "net_return": 0.0, "profit_factor": None, "max_drawdown": 0.0, "expectancy_bps": None,
                "expectancy_r": None, "t_stat": None, "win_rate": None, "trading_days": int(days)}
    pnl, net = trades["pnl"].to_numpy(), trades["net_bps"].to_numpy()
    equity = trades["equity"].to_numpy()
    years = max(days / 252.0, 1e-9)
    wins, losses = net[net > 0], net[net <= 0]

    london = trades["exit_time"].dt.tz_convert(rt.LOCAL_ZONE)
    daily = pd.Series(pnl, index=london.dt.normalize()).groupby(level=0).sum()
    daily_all = np.concatenate([daily.to_numpy(), np.zeros(max(days - len(daily), 0))])     # days with no trade earn nothing
    volatility = float(daily_all.std(ddof=1) * math.sqrt(252)) if len(daily_all) > 1 else 0.0
    monthly = pd.Series(pnl, index=london.dt.strftime("%Y-%m")).groupby(level=0).sum()

    gross_profit = pnl[pnl > 0].sum()
    top5 = float(np.sort(pnl[pnl > 0])[-5:].sum() / gross_profit) if gross_profit > 0 else None     # winners only
    longs, shorts = trades[trades["direction"] > 0], trades[trades["direction"] < 0]
    gross_equity = float((1.0 + trades["size"] * trades["return_bps"] / 1e4).prod())

    return {
        # the six on the scorecard
        "net_return": _r(equity[-1] - 1.0),
        "profit_factor": _r(profit_factor(pnl), 3),
        "max_drawdown": _r(drawdown(equity)),
        "expectancy_bps": _r(net.mean(), 3),
        "trades": int(n),
        "exposure": {
            "average_position_size": _r(trades["size"].mean(), 3),
            "largest_position_size": _r(trades["size"].max(), 3),
            "share_of_time_in_market": _r(float(trades["bars_held"].sum()) / bars if bars else 0.0, 3),
            "annual_volatility": _r(volatility),
            "worst_trade_pct_of_equity": _r(pnl.min()),
            "worst_day_pct_of_equity": _r(daily.min()),
            "share_of_profit_from_top_5_trades": _r(top5, 3),
            "best_month_share_of_net_profit": _r(monthly.max() / pnl.sum(), 3) if pnl.sum() > 0 else None,
        },
        # supporting numbers
        "expectancy_r": _r((net / trades["risk_bps"].to_numpy()).mean(), 3),
        "t_stat": _r(t_stat(net), 2),
        "win_rate": _r(len(wins) / n, 3),
        "average_win_bps": _r(wins.mean(), 2) if len(wins) else None,
        "average_loss_bps": _r(losses.mean(), 2) if len(losses) else None,
        "annual_return": _r((equity[-1]) ** (1.0 / years) - 1.0) if equity[-1] > 0 else -1.0,
        "sharpe": _r(daily_all.mean() / daily_all.std(ddof=1) * math.sqrt(252), 2) if len(daily_all) > 1 and daily_all.std(ddof=1) > 0 else None,
        "gross_return": _r(gross_equity - 1.0),
        "cost_per_trade_bps": _r(costs.round_trip_bps, 2),
        "gross_expectancy_bps": _r(trades["return_bps"].mean(), 3),
        "gross_t_stat": _r(t_stat(trades["return_bps"]), 2),
        "trades_per_year": _r(n / years, 1),
        "average_bars_held": _r(trades["bars_held"].mean(), 1),
        "long_trades": int(len(longs)), "short_trades": int(len(shorts)),
        "long_expectancy_bps": _r(longs["net_bps"].mean(), 3) if len(longs) else None,
        "short_expectancy_bps": _r(shorts["net_bps"].mean(), 3) if len(shorts) else None,
        "exit_reasons": {k: int(v) for k, v in trades["exit_reason"].value_counts().items()},
        "trading_days": int(days), "first_trade": str(trades["entry_time"].iloc[0])[:10], "last_trade": str(trades["exit_time"].iloc[-1])[:10],
    }


def backtest_rules(spec: RuleSpec, dataset: ResearchDataset, costs: FxCosts = FxCosts(), from_day=None) -> RuleBacktest:
    """Run a strategy over a dataset window and score it net of costs.

    With ``from_day``, the strategy still runs over the whole window (so its
    indicators are warmed up) but only trades opened on or after that London
    day are scored: this is how unseen data is tested.
    """
    bars = rt.prepare(dataset.bars)
    raw = run_rules(spec, bars)
    days, n_bars = dataset.trading_days(), len(bars)
    if from_day is not None:
        opened = bars.loc[raw["entry_time"], "day"].to_numpy() >= pd.Timestamp(from_day) if len(raw) else np.array([], dtype=bool)
        raw = raw[opened].reset_index(drop=True)
        later = dataset.days.loc[pd.Timestamp(from_day):]
        days, n_bars = int(((later["weekday"] < 5) & ~later["thin"]).sum()), int((bars["day"] >= pd.Timestamp(from_day)).sum())
    trades = price_trades(raw, costs)
    if len(trades):
        at_entry = bars.loc[trades["entry_time"]]
        trades["day"] = at_entry["day"].to_numpy()
        trades["vol_regime"] = at_entry["vol_regime"].to_numpy()
        trades["session"] = at_entry["session"].to_numpy() if "session" in bars else "unknown"
        trades["trend"] = at_entry["trend"].to_numpy() if "trend" in bars else "unknown"
    step = int(bar_length(spec.timeframe).total_seconds() // 60)
    return RuleBacktest(spec, trades, measure(trades, days, n_bars, step, costs), costs, days, n_bars)


def reprice(result: RuleBacktest, costs: FxCosts) -> dict:
    """The same trades under different costs: for stress tests, no need to re-simulate."""
    trades = price_trades(result.trades.drop(columns=["net_bps", "pnl", "equity"]), costs)
    step = int(bar_length(result.spec.timeframe).total_seconds() // 60)
    return measure(trades, result.days, result.bars, step, costs)


# ---- where the money is made and lost ---------------------------------------

def _bucket(trades: pd.DataFrame) -> dict:
    net = trades["net_bps"].to_numpy()
    return {"trades": int(len(trades)), "expectancy_bps": _r(net.mean(), 2) if len(net) else None,
            "t_stat": _r(t_stat(net), 2), "profit_factor": _r(profit_factor(trades["pnl"]), 2),
            "pnl_pct_of_equity": _r(float(trades["pnl"].sum()) * 100, 2)}


def breakdowns(trades: pd.DataFrame) -> dict:
    """Results split by the conditions a trade was taken in."""
    if len(trades) == 0:
        return {}
    london = trades["entry_time"].dt.tz_convert(rt.LOCAL_ZONE)
    groups = {
        "volatility_regime": trades["vol_regime"],
        "session": trades["session"],
        "trend": trades["trend"],
        "direction": trades["direction"].map({1: "long", -1: "short"}),
        "year": london.dt.year.astype(str),
        "exit_reason": trades["exit_reason"],
    }
    return {name: {str(key): _bucket(group) for key, group in trades.groupby(labels.to_numpy(), sort=True)} for name, labels in groups.items()}


def weak_periods(split: dict, min_trades: int = 20) -> list[dict]:
    """Conditions where a strategy loses while it makes money in another, worst first.

    A condition only counts as a weak period if the strategy works somewhere
    else along the same dimension. If it loses in every regime, the regimes
    are not the problem; ``loses_everywhere`` reports that instead.
    """
    weak = []
    for dimension, buckets in split.items():
        sized = {label: stats for label, stats in buckets.items() if stats["trades"] >= min_trades and label != "unknown"}
        if dimension == "exit_reason" or len(sized) < 2 or not any((s["expectancy_bps"] or 0) > 0 for s in sized.values()):
            continue
        for label, stats in sized.items():
            if (stats["expectancy_bps"] or 0) < 0:
                weak.append({"dimension": dimension, "condition": label, **stats})
    return sorted(weak, key=lambda w: w["pnl_pct_of_equity"])


def loses_everywhere(split: dict, min_trades: int = 20) -> list[str]:
    """Dimensions along which every condition with enough trades has negative expectancy."""
    out = []
    for dimension, buckets in split.items():
        sized = [stats for label, stats in buckets.items() if stats["trades"] >= min_trades and label != "unknown"]
        if dimension != "exit_reason" and len(sized) >= 2 and all((s["expectancy_bps"] or 0) < 0 for s in sized):
            out.append(dimension)
    return out


def fold_expectancies(trades: pd.DataFrame, folds: int = 5) -> list[float | None]:
    """Net expectancy in consecutive stretches of the trade history."""
    if len(trades) < folds * 5:
        return []
    return [_r(chunk.mean(), 2) for chunk in np.array_split(trades["net_bps"].to_numpy(dtype=float), folds)]
