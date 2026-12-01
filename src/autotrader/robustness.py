"""Walk-forward and Monte Carlo: two more ways a backtest can turn out to be fragile.

Walk-forward repeats validation across periods: at each step the best nearby
parameter setting is chosen on everything before that step, then traded on the
next stretch it has not seen. It tests the process, not one lucky split.

Monte Carlo asks how much of the result is the particular order and selection
of trades that happened: resampled histories, worse execution, and the same
exits attached to random entries.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import rule_runtime as rt
from .config import DeployConfig
from .dataset import ResearchDataset
from .experiments import neighbour_moves
from .rule_backtest import FxCosts, RuleBacktest, backtest_rules, drawdown, profit_factor, t_stat
from .rule_engine import signals
from .rulespec import RuleSpec


def _r(value, digits: int = 4):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return round(float(value), digits)


def _gate(name: str, passed: bool, value, needed, detail: str) -> dict:
    return {"name": name, "passed": bool(passed), "value": value, "needed": needed, "detail": detail}


# ---- 03 walk-forward ---------------------------------------------------------

def walk_forward(spec: RuleSpec, dataset: ResearchDataset, costs: FxCosts, cfg: DeployConfig) -> dict:
    """Fit on the past, trade the next stretch, roll forward, repeat."""
    settings = [("as written", spec)] + [(f"{label} x{factor:g}", neighbour) for label, factor, neighbour in neighbour_moves(spec)]
    runs = {label: backtest_rules(candidate, dataset, costs).trades for label, candidate in settings}
    days = dataset.days.index[(dataset.days["weekday"] < 5) & ~dataset.days["thin"]]
    edges = [days[int(round(i * (len(days) - 1) / cfg.wf_folds))] for i in range(cfg.wf_folds + 1)]

    folds, chosen_trades, base_trades = [], [], []
    for k in range(1, cfg.wf_folds):
        start, end = edges[k], edges[k + 1]
        last = k == cfg.wf_folds - 1
        fitted = {}
        for label, trades in runs.items():
            past = trades[trades["day"] < start] if len(trades) else trades
            if len(past) >= cfg.wf_min_train_trades:
                fitted[label] = float(past["net_bps"].mean())
        pick = max(fitted, key=fitted.get) if fitted else "as written"

        def window(label: str) -> pd.DataFrame:
            trades = runs[label]
            if not len(trades):
                return trades
            return trades[(trades["day"] >= start) & ((trades["day"] <= end) if last else (trades["day"] < end))]

        tested, plain = window(pick), window("as written")
        chosen_trades.append(tested)
        base_trades.append(plain)
        folds.append({
            "fold": k, "from": str(start.date()), "to": str(end.date()), "setting_chosen": pick,
            "fitted_expectancy_bps": _r(fitted.get(pick), 3), "trades": int(len(tested)),
            "expectancy_bps": _r(tested["net_bps"].mean(), 3) if len(tested) else None,
            "as_written_expectancy_bps": _r(plain["net_bps"].mean(), 3) if len(plain) else None,
        })

    def total(parts: list[pd.DataFrame]) -> dict:
        joined = pd.concat([p for p in parts if len(p)]) if any(len(p) for p in parts) else pd.DataFrame(columns=["net_bps", "pnl"])
        if not len(joined):
            return {"trades": 0, "expectancy_bps": None, "t_stat": None, "profit_factor": None, "net_return": 0.0}
        return {"trades": int(len(joined)), "expectancy_bps": _r(joined["net_bps"].mean(), 3), "t_stat": _r(t_stat(joined["net_bps"]), 2),
                "profit_factor": _r(profit_factor(joined["pnl"]), 3), "net_return": _r(float((1.0 + joined["pnl"]).prod() - 1.0))}

    rolled, plain = total(chosen_trades), total(base_trades)
    scored = [f for f in folds if f["expectancy_bps"] is not None]
    positive = float(np.mean([f["expectancy_bps"] > 0 for f in scored])) if scored else 0.0
    promised = [f["fitted_expectancy_bps"] for f in scored if f["fitted_expectancy_bps"] is not None]
    efficiency = (rolled["expectancy_bps"] / np.mean(promised)) if promised and np.mean(promised) > 0 and rolled["expectancy_bps"] is not None else None
    gates = [
        _gate("periods_tested", len(scored) >= cfg.wf_folds - 2, len(scored), cfg.wf_folds - 2, "walk-forward periods with trades to score"),
        _gate("profitable_periods", positive >= cfg.wf_min_positive_folds, _r(positive, 2), cfg.wf_min_positive_folds, "share of periods with positive expectancy on data not used to fit them"),
        _gate("expectancy", (rolled["expectancy_bps"] or 0) > 0, rolled["expectancy_bps"], 0.0, "expectancy across all walk-forward periods, in bps"),
        _gate("efficiency", efficiency is not None and efficiency >= cfg.wf_min_efficiency, _r(efficiency, 2), cfg.wf_min_efficiency, "walk-forward expectancy as a share of what fitting promised"),
    ]
    return {"passed": all(g["passed"] for g in gates), "gates": gates, "folds": folds, "settings_considered": len(settings),
            "walk_forward": rolled, "as_written": plain, "efficiency": _r(efficiency, 2),
            "times_the_written_setting_was_chosen": sum(f["setting_chosen"] == "as written" for f in folds)}


# ---- 04 Monte Carlo ------------------------------------------------------------

def _paths(pnl: np.ndarray, index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Final return and worst drawdown of each resampled history."""
    equity = np.cumprod(1.0 + pnl[index], axis=1)
    peak = np.maximum(np.maximum.accumulate(equity, axis=1), 1.0)
    return equity[:, -1] - 1.0, (1.0 - equity / peak).max(axis=1)


def monte_carlo(result: RuleBacktest, dataset: ResearchDataset, cfg: DeployConfig, seed: int = 0) -> dict:
    """Resampled histories, worse execution, and random entries with the same exits."""
    trades = result.trades
    n = len(trades)
    if n < 30:
        return {"passed": False, "gates": [_gate("trades", False, n, 30, "trades needed for resampling to mean anything")]}
    rng = np.random.default_rng(seed)
    pnl, size = trades["pnl"].to_numpy(dtype=float), trades["size"].to_numpy(dtype=float)

    # Resampling: the same trades in a different order and mix.
    final, worst = _paths(pnl, rng.integers(0, n, (cfg.mc_runs, n)))
    resampled = {"net_return_p5": _r(np.quantile(final, 0.05)), "net_return_median": _r(np.median(final)), "net_return_p95": _r(np.quantile(final, 0.95)),
                 "drawdown_median": _r(np.median(worst)), "drawdown_p95": _r(np.quantile(worst, 0.95)), "probability_of_loss": _r(float((final < 0).mean()), 3),
                 "observed_drawdown": _r(drawdown(trades["equity"].to_numpy()))}

    # Execution stress: some trades missed, every fill a little worse.
    kept = rng.random((cfg.mc_runs, n)) >= cfg.mc_missed_trade_rate
    slip = rng.uniform(0.0, cfg.mc_extra_slippage_bps, (cfg.mc_runs, n)) / 1e4 * size[None, :]
    stressed = np.prod(1.0 + np.where(kept, pnl[None, :] - slip, 0.0), axis=1) - 1.0
    stress = {"missed_trade_rate": cfg.mc_missed_trade_rate, "extra_slippage_bps_up_to": cfg.mc_extra_slippage_bps,
              "net_return_p5": _r(np.quantile(stressed, 0.05)), "net_return_median": _r(np.median(stressed)), "probability_of_loss": _r(float((stressed < 0).mean()), 3)}

    # Random entries: is the entry rule doing anything the exits and risk rules would not do on their own?
    spec = result.spec
    bars = rt.prepare(dataset.bars)
    _, _, long_exit, short_exit = signals(spec, bars)
    params = spec.params()
    eligible = ((bars["minute"] >= params["entry_start"]) & (bars["minute"] < params["entry_end"]) & ~bars["thin"].astype(bool)).to_numpy()
    if params["vol_regime"] != "any":
        eligible &= (bars["vol_regime"] == params["vol_regime"]).to_numpy()
    rate = min(1.0, 3.0 * n / max(int(eligible.sum()), 1))
    random_expectancy, random_counts = [], []
    for _ in range(cfg.mc_random_entry_runs):
        draw = rng.random(len(bars))
        go_long = eligible & (draw < rate / 2) if spec.direction in ("long", "both") else np.zeros(len(bars), dtype=bool)
        go_short = eligible & (draw > 1 - rate / 2) if spec.direction in ("short", "both") else np.zeros(len(bars), dtype=bool)
        random_trades = rt.simulate(bars, go_long, go_short, long_exit, short_exit, params)
        if len(random_trades) >= 10:
            random_expectancy.append(float(random_trades["return_bps"].mean()))
            random_counts.append(len(random_trades))
    actual = float(trades["return_bps"].mean())
    percentile = float(np.mean(np.array(random_expectancy) < actual)) if random_expectancy else None
    entries = {"runs": len(random_expectancy), "strategy_gross_expectancy_bps": _r(actual, 3),
               "random_median_bps": _r(np.median(random_expectancy), 3) if random_expectancy else None,
               "random_best_bps": _r(np.max(random_expectancy), 3) if random_expectancy else None,
               "share_of_random_versions_beaten": _r(percentile, 2), "random_trades_typical": int(np.median(random_counts)) if random_counts else 0}

    gates = [
        _gate("resampled_profit", resampled["net_return_p5"] > 0, resampled["net_return_p5"], 0.0, "net return in the worst 5% of resampled histories"),
        _gate("resampled_drawdown", resampled["drawdown_p95"] <= cfg.mc_max_drawdown_p95, resampled["drawdown_p95"], cfg.mc_max_drawdown_p95, "drawdown in the worst 5% of resampled histories"),
        _gate("execution_stress", stress["net_return_median"] > 0 and stress["probability_of_loss"] <= 0.2, stress["net_return_median"], 0.0,
              f"median net return with {cfg.mc_missed_trade_rate:.0%} of trades missed and up to {cfg.mc_extra_slippage_bps:g} bps extra slippage"),
        _gate("entry_skill", percentile is not None and percentile >= cfg.mc_min_random_percentile, _r(percentile, 2), cfg.mc_min_random_percentile,
              "share of random-entry versions (same exits and stops) the strategy beats"),
    ]
    return {"passed": all(g["passed"] for g in gates), "gates": gates, "runs": cfg.mc_runs, "trades": n,
            "resampled": resampled, "execution_stress": stress, "random_entries": entries}
