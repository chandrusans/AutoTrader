"""Strategy Validation: the gates between a backtest and a human approval.

Everything except the last gate runs on the training period only. The holdout
period is touched once per strategy, and only after every in-sample gate has
passed, so the research loop cannot tune itself against it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .backtest import BacktestResult, buy_and_hold, run_backtest
from .config import Settings
from .data import MarketData
from .metrics import bootstrap_sharpe_quantile, deflated_sharpe, expected_max_sharpe, sharpe, summarize
from .spec import WINDOWED, StrategySpec


@dataclass(frozen=True)
class Gate:
    name: str
    passed: bool
    value: float
    threshold: float
    detail: str


@dataclass
class Evaluation:
    spec: StrategySpec
    status: str                       # "validated" or "rejected"
    failed_gate: str | None
    train: dict
    gates: list[Gate] = field(default_factory=list)
    holdout: dict | None = None

    def gates_as_dicts(self) -> list[dict]:
        return [asdict(g) for g in self.gates]


def split_point(data: MarketData, holdout_fraction: float) -> pd.Timestamp:
    """Last date of the training period."""
    n_train = int(round(len(data) * (1.0 - holdout_fraction)))
    n_train = min(max(n_train, 1), len(data) - 1)
    return data.dates[n_train - 1]


def perturb(spec: StrategySpec, rng: np.random.Generator, jitter: float) -> StrategySpec:
    """The same strategy with every lookback window nudged by up to +/- jitter."""

    def walk(node):
        if isinstance(node, dict):
            if node.get("name") in WINDOWED and "window" in node:
                scaled = int(round(node["window"] * rng.uniform(1.0 - jitter, 1.0 + jitter)))
                node = {**node, "window": int(min(max(scaled, 2), 400))}
            return {key: walk(value) for key, value in node.items()}
        if isinstance(node, list):
            return [walk(item) for item in node]
        return node

    return StrategySpec.model_validate(walk(spec.model_dump(mode="json")))


def _fold_sharpes(result: BacktestResult, n_folds: int) -> list[float]:
    chunks = np.array_split(result.returns.to_numpy(dtype=float), n_folds)
    return [sharpe(chunk) for chunk in chunks if len(chunk) > 1]


def evaluate(
    spec: StrategySpec,
    data: MarketData,
    settings: Settings,
    n_trials: int,
    closed_family: str | None = None,
) -> Evaluation:
    """Backtest a spec on the training period and run it through every gate.

    ``closed_family`` names an earlier strategy of the same family that failed
    the holdout. When set, this spec is not shown the holdout at all: retrying
    variants until one passes would turn the holdout into training data.
    """
    cfg = settings.validation
    split = split_point(data, cfg.holdout_fraction)
    train_data = data.window(end=split)
    seed = int(spec.spec_hash(), 16) % (2**32)
    gates: list[Gate] = []

    def finish(status: str, train: dict, holdout: dict | None = None) -> Evaluation:
        failed = next((g.name for g in gates if not g.passed), None)
        return Evaluation(spec, status, failed, train, gates, holdout)

    def backtest(candidate: StrategySpec, costs=settings.costs, on: MarketData = train_data) -> BacktestResult:
        return run_backtest(candidate, on, costs, settings.risk, settings.benchmark)

    base = backtest(spec)
    train = summarize(base, buy_and_hold(train_data, settings.benchmark))
    train["first_date"], train["last_date"] = str(train_data.dates[0].date()), str(split.date())

    # 1. Screening: is it worth looking at all?
    screens = [
        ("sharpe", train["sharpe"] >= cfg.min_sharpe, train["sharpe"], cfg.min_sharpe, "in-sample Sharpe ratio"),
        ("drawdown", train["max_drawdown"] <= cfg.max_drawdown, train["max_drawdown"], cfg.max_drawdown, "in-sample maximum drawdown"),
        ("activity", train["n_trades"] >= cfg.min_trades, float(train["n_trades"]), float(cfg.min_trades), "number of trades; too few to judge"),
        ("exposure", train["exposure"] >= cfg.min_exposure, train["exposure"], cfg.min_exposure, "average fraction of capital invested"),
    ]
    gates += [Gate(*screen) for screen in screens]
    if not all(g.passed for g in gates):
        return finish("rejected", train)

    # 2. Consistency: does it work in most sub-periods, or in one lucky stretch?
    folds = _fold_sharpes(base, cfg.n_folds)
    positive = float(np.mean([s > 0 for s in folds])) if folds else 0.0
    gates.append(Gate("consistency", positive >= cfg.min_fold_pass_fraction, positive, cfg.min_fold_pass_fraction,
                      "share of consecutive sub-periods with positive Sharpe: " + ", ".join(f"{s:.2f}" for s in folds)))

    # 3. Parameter robustness: do nearby parameter values still work?
    rng = np.random.default_rng(seed)
    floor = cfg.perturbation_keep_fraction * train["sharpe"]
    nearby = [sharpe(backtest(perturb(spec, rng, cfg.perturbation_jitter)).returns) for _ in range(cfg.n_perturbations)]
    kept = float(np.mean([s >= floor for s in nearby])) if nearby else 0.0
    gates.append(Gate("robustness", kept >= cfg.min_perturbation_pass_fraction, kept, cfg.min_perturbation_pass_fraction,
                      f"share of jittered-parameter variants keeping Sharpe >= {floor:.2f}: " + ", ".join(f"{s:.2f}" for s in nearby)))

    # 4. Cost stress: does the edge survive much worse execution?
    stressed = sharpe(backtest(spec, costs=settings.costs.scaled(cfg.cost_stress_multiple)).returns)
    gates.append(Gate("cost_stress", stressed > 0.0, stressed, 0.0, f"Sharpe with trading costs multiplied by {cfg.cost_stress_multiple:g}"))

    # 5. Sampling uncertainty: is the Sharpe positive across resampled histories?
    low = bootstrap_sharpe_quantile(base.returns, cfg.bootstrap_samples, cfg.bootstrap_block, cfg.bootstrap_quantile, seed)
    gates.append(Gate("bootstrap", low > 0.0, low, 0.0, f"{cfg.bootstrap_quantile:.0%} quantile of block-bootstrapped Sharpe"))

    # 6. Luck: is it better than the best of this many random tries would look?
    luck = deflated_sharpe(train["sharpe"], train["n_days"], train["skew"], train["kurtosis"], n_trials)
    hurdle = expected_max_sharpe(n_trials, train["n_days"])
    gates.append(Gate("luck", luck >= cfg.min_deflated_sharpe, luck, cfg.min_deflated_sharpe,
                      f"deflated Sharpe probability after {n_trials} trials (luck alone would reach Sharpe {hurdle:.2f})"))

    if not all(g.passed for g in gates):
        return finish("rejected", train)

    # 7. Holdout: data the research loop has never seen. One look per family.
    if closed_family:
        gates.append(Gate("holdout_family", False, 0.0, 1.0,
                          f"a close relative ('{closed_family}') already failed the holdout, so this family gets no second look"))
        return finish("rejected", train)
    full = backtest(spec, on=data)
    start = data.dates[data.dates > split][0]
    holdout = summarize(full.slice(start=start), buy_and_hold(data, settings.benchmark).loc[start:])
    holdout["first_date"], holdout["last_date"] = str(start.date()), str(data.dates[-1].date())
    gates.append(Gate("holdout_sharpe", holdout["sharpe"] >= cfg.min_holdout_sharpe, holdout["sharpe"], cfg.min_holdout_sharpe, "out-of-sample Sharpe ratio"))
    gates.append(Gate("holdout_drawdown", holdout["max_drawdown"] <= cfg.max_drawdown, holdout["max_drawdown"], cfg.max_drawdown, "out-of-sample maximum drawdown"))
    return finish("validated" if all(g.passed for g in gates) else "rejected", train, holdout)
