"""Systematic experiments: what happens after a strategy is backtested.

    01 Compare strategy variations     different filters, exits and stops on the same idea
    02 Rank candidates                 on several metrics at once, not on return alone
    03 Identify weak periods           the conditions each strategy loses in
    04 Detect possible overfitting     parameter sensitivity, one good stretch, luck
    05 Recommend the next experiments  from what the evidence shows

Everything runs on the training days. A strategy is only called a candidate
if it passes every gate; the ranking orders the rest by how close they came,
so rank 1 can still be a strategy that does not qualify.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist
from typing import Callable

import numpy as np
from pydantic import ValidationError

from . import agents as roles
from .config import EvaluationConfig, Settings, home
from .dataset import ResearchDataset, build_dataset
from .develop import StrategyBook
from .llm import StructuredLLM
from .pipeline import load_validated
from .review import ReviewReport, check_risk_conditions, check_strategy, review_code
from .rule_backtest import FxCosts, RuleBacktest, backtest_rules, breakdowns, fold_expectancies, loses_everywhere, reprice, weak_periods
from .rule_engine import render_rules
from .rulespec import BANDS, ONE_WINDOW, RuleSpec
from .store import BarStore, Catalog

_NORMAL = NormalDist()


# ---- 01 variations --------------------------------------------------------------

def variations(base: RuleSpec) -> list[tuple[str, str, RuleSpec]]:
    """Named changes to one strategy: (tag, what changed, new spec). Each alters a single thing."""
    out: list[tuple[str, str, RuleSpec]] = []
    payload = base.model_dump(mode="json")

    def add(tag: str, change: str, **updates) -> None:
        candidate = json.loads(json.dumps(payload))
        for key, value in updates.items():
            if key.startswith("risk."):
                candidate["risk"][key[5:]] = value
            else:
                candidate[key] = value
        candidate["name"] = f"{base.name} ({tag})"[:70]
        try:
            spec = RuleSpec.model_validate(candidate)
        except ValidationError:
            return
        if spec.spec_hash() != base.spec_hash():
            out.append((tag, change, spec))

    if base.vol_regime == "any":
        add("high-vol filter", "trades only on days entering in the high-volatility regime", vol_regime="high")
        add("low-vol filter", "trades only on days entering in the low-volatility regime", vol_regime="low")
    else:
        add("no vol filter", "trades in every volatility regime", vol_regime="any")

    stop = payload["risk"]["stop"]
    if stop["type"] in ("atr", "percent"):
        add("wider stop", "stop 50% further away", **{"risk.stop": {**stop, "value": round(stop["value"] * 1.5, 6)}})
        add("tighter stop", "stop a third closer", **{"risk.stop": {**stop, "value": round(stop["value"] / 1.5, 6)}})
    trail = stop["value"] if stop["type"] == "atr" else 2.0
    if payload["risk"].get("trail_atr") is None:
        add("trail exit", f"the fixed target is replaced by a {trail:g} ATR trailing stop", **{"risk.target": None, "risk.trail_atr": trail})
    target = payload["risk"].get("target")
    if target and target["type"] == "r":
        add("3R target", "target three times the stop distance", **{"risk.target": {"type": "r", "value": 3.0}})
        add("1R target", "target equal to the stop distance", **{"risk.target": {"type": "r", "value": 1.0}})
    if target and (payload["risk"].get("time_exit") or payload["risk"].get("max_bars")):
        add("no target", "no profit target: positions run to the time exit or bar limit", **{"risk.target": None})

    uses_ema = any(o.name == "ema" for o in base.operands())
    if not uses_ema and len(base.long_entry) < 5 and len(base.short_entry) < 5:
        with_trend = {"left": {"name": "ema", "window": 50, "value": 0.0}, "op": ">", "right": {"name": "ema", "window": 200, "value": 0.0}}
        against = {**with_trend, "op": "<"}
        add("trend filter", "longs only when EMA 50 is above EMA 200, shorts only when below",
            long_entry=payload["long_entry"] + ([with_trend] if payload["long_entry"] else []),
            short_entry=payload["short_entry"] + ([against] if payload["short_entry"] else []))
    return out


# ---- 04 parameter sensitivity ---------------------------------------------------

def neighbours(spec: RuleSpec) -> list[tuple[str, RuleSpec]]:
    """The same strategy with one number at a time moved about 20% either way."""
    payload = spec.model_dump(mode="json")
    found: list[tuple[str, RuleSpec]] = []

    def emit(label: str, mutated: dict) -> None:
        try:
            neighbour = RuleSpec.model_validate(mutated)
        except ValidationError:
            return
        if neighbour.spec_hash() != spec.spec_hash():
            found.append((label, neighbour))

    def rewrite(node, match, change):
        if isinstance(node, dict):
            if "name" in node and "window" in node and match(node):
                return change(dict(node))
            return {k: rewrite(v, match, change) for k, v in node.items()}
        if isinstance(node, list):
            return [rewrite(v, match, change) for v in node]
        return node

    conditions = {k: payload[k] for k in ("long_entry", "short_entry", "long_exit", "short_exit")}
    windows = sorted({(o.name, o.window) for o in spec.operands() if o.name in ONE_WINDOW + BANDS})
    for name, window in windows:
        for factor in (0.8, 1.25):
            moved = max(2, int(round(window * factor)))
            changed = rewrite(conditions, lambda n: n["name"] == name and n["window"] == window, lambda n: {**n, "window": moved})
            emit(f"{name}({window}) window", {**payload, **changed})
    for value in sorted({o.value for o in spec.operands() if o.name == "const" and o.value != 0}):
        for factor in (0.85, 1.15):
            changed = rewrite(conditions, lambda n: n["name"] == "const" and n["value"] == value, lambda n: {**n, "value": round(n["value"] * factor, 6)})
            emit(f"threshold {value:g}", {**payload, **changed})
    for value in sorted({o.value for o in spec.operands() if o.name in BANDS}):
        for factor in (0.85, 1.15):
            changed = rewrite(conditions, lambda n: n["name"] in BANDS and n["value"] == value, lambda n: {**n, "value": round(n["value"] * factor, 6)})
            emit("band width", {**payload, **changed})

    risk = payload["risk"]
    for factor in (0.8, 1.25):
        if risk["stop"]["type"] in ("atr", "percent"):
            emit("stop distance", {**payload, "risk": {**risk, "stop": {**risk["stop"], "value": round(risk["stop"]["value"] * factor, 6)}}})
        if risk.get("target"):
            emit("target distance", {**payload, "risk": {**risk, "target": {**risk["target"], "value": round(risk["target"]["value"] * factor, 6)}}})
        if risk.get("trail_atr") is not None:
            emit("trailing distance", {**payload, "risk": {**risk, "trail_atr": round(risk["trail_atr"] * factor, 6)}})
        if risk.get("max_bars"):
            emit("bar limit", {**payload, "risk": {**risk, "max_bars": max(1, int(round(risk["max_bars"] * factor)))}})
    return found


def sensitivity(spec: RuleSpec, base: RuleBacktest, dataset: ResearchDataset, costs: FxCosts) -> dict:
    """How the result moves when each parameter is nudged. A real edge survives small changes."""
    base_value = base.metrics.get("expectancy_bps") or 0.0
    rows = []
    for label, neighbour in neighbours(spec):
        value = backtest_rules(neighbour, dataset, costs).metrics.get("expectancy_bps")
        if value is not None:
            rows.append((label, float(value)))
    if not rows:
        return {"neighbours": 0, "note": "no tunable parameters"}
    values = np.array([v for _, v in rows])
    by_parameter: dict[str, float] = {}
    for label, value in rows:
        by_parameter[label] = max(by_parameter.get(label, 0.0), abs(value - base_value))
    holding = float(np.mean(values >= 0.5 * base_value)) if base_value > 0 else None
    return {
        "neighbours": int(len(rows)),
        "base_expectancy_bps": round(base_value, 3),
        "median_expectancy_bps": round(float(np.median(values)), 3),
        "worst_expectancy_bps": round(float(values.min()), 3),
        "best_expectancy_bps": round(float(values.max()), 3),
        "share_positive": round(float(np.mean(values > 0)), 2),
        "share_holding": round(holding, 2) if holding is not None else None,
        "most_sensitive": max(by_parameter, key=by_parameter.get),
        "largest_swing_bps": round(max(by_parameter.values()), 3),
        "by_parameter_swing_bps": {k: round(v, 3) for k, v in sorted(by_parameter.items(), key=lambda kv: -kv[1])},
        "fragile": bool(base_value > 0 and holding is not None and holding < 0.6),
    }


# ---- gates and ranking ----------------------------------------------------------

def significance_hurdle(compared: int, cfg: EvaluationConfig) -> float:
    """t-statistic needed so that the best of ``compared`` strategies is unlikely to be luck (Bonferroni)."""
    adjusted = _NORMAL.inv_cdf(1.0 - cfg.family_error_rate / max(compared, 1))
    return float(max(cfg.min_t_stat, adjusted))


@dataclass
class Candidate:
    spec: RuleSpec
    strategy_id: int | None
    change: str | None                # what differs from its base, for a variation
    base_id: int | None
    backtest: RuleBacktest
    split: dict = field(default_factory=dict)
    weak: list = field(default_factory=list)
    everywhere: list = field(default_factory=list)   # dimensions along which it loses in every condition
    folds: list = field(default_factory=list)
    stressed_expectancy: float | None = None
    sensitivity: dict | None = None
    gates: list[dict] = field(default_factory=list)
    score: float = 0.0
    rank: int = 0

    @property
    def metrics(self) -> dict:
        return self.backtest.metrics

    @property
    def verdict(self) -> str:
        return "candidate" if self.gates and all(g["passed"] for g in self.gates) else "not a candidate"

    def row(self) -> dict:
        """What the quant analyst sees."""
        return {"id": self.strategy_id, "name": self.spec.name, "family": self.spec.family, "rank": self.rank, "verdict": self.verdict,
                "change_from_base": self.change, "base_id": self.base_id, "metrics": self.metrics, "gates": self.gates,
                "weak_periods": self.weak, "loses_in_every_condition_of": self.everywhere, "by_condition": {k: v for k, v in self.split.items() if k != "exit_reason"},
                "folds": self.folds, "expectancy_at_stressed_costs_bps": self.stressed_expectancy, "sensitivity": self.sensitivity}


def apply_gates(candidate: Candidate, hurdle: float, cfg: EvaluationConfig) -> None:
    m = candidate.metrics
    gate = lambda name, passed, value, needed, detail: candidate.gates.append(
        {"name": name, "passed": bool(passed), "value": value, "needed": needed, "detail": detail})
    candidate.gates = []
    expectancy, t = m.get("expectancy_bps"), m.get("t_stat")
    gate("trades", m["trades"] >= cfg.min_trades, m["trades"], cfg.min_trades, "enough trades to judge")
    gate("expectancy", (expectancy or 0) > 0, expectancy, 0.0, "average profit per trade after costs, in bps")
    gate("significance", t is not None and t >= hurdle, t, round(hurdle, 2), "t-statistic of the expectancy against the luck hurdle for this many strategies")
    pf = m.get("profit_factor")
    gate("profit_factor", pf is not None and pf >= cfg.min_profit_factor, pf, cfg.min_profit_factor, "gross profit over gross loss")
    gate("drawdown", m["max_drawdown"] <= cfg.max_drawdown, m["max_drawdown"], cfg.max_drawdown, "largest closed-trade decline")
    positive = [f for f in candidate.folds if f is not None]
    share = float(np.mean([f > 0 for f in positive])) if positive else 0.0
    gate("consistency", share >= cfg.min_positive_folds, round(share, 2), cfg.min_positive_folds, f"share of {cfg.folds} consecutive stretches with positive expectancy")
    gate("cost_stress", (candidate.stressed_expectancy or 0) > 0, candidate.stressed_expectancy, 0.0, f"expectancy with costs multiplied by {cfg.cost_stress_multiple:g}")
    sens = candidate.sensitivity
    holding = sens.get("share_holding") if sens else None
    gate("robustness", holding is not None and holding >= cfg.min_neighbours_holding, holding, cfg.min_neighbours_holding,
         "share of nearby parameter settings that keep at least half the expectancy" if sens else "not computed: there is no positive expectancy to protect")


def rank_candidates(candidates: list[Candidate]) -> list[Candidate]:
    """Order by evidence: strategies passing every gate first, then by gates passed, then by a multi-metric score."""
    def percentile(values: list[float | None], higher_is_better: bool = True) -> list[float]:
        clean = np.array([np.nan if v is None else float(v) for v in values])
        if not higher_is_better:
            clean = -clean
        clean = np.where(np.isnan(clean), -np.inf, clean)
        order = clean.argsort().argsort().astype(float)
        return list(order / max(len(clean) - 1, 1))

    columns = [
        percentile([c.metrics.get("net_return") for c in candidates]),
        percentile([c.metrics.get("profit_factor") for c in candidates]),
        percentile([c.metrics.get("max_drawdown") for c in candidates], higher_is_better=False),
        percentile([c.metrics.get("expectancy_r") for c in candidates]),
        percentile([c.metrics.get("t_stat") for c in candidates]),
        percentile([float(np.mean([f > 0 for f in c.folds])) if c.folds else None for c in candidates]),
        percentile([c.stressed_expectancy for c in candidates]),
    ]
    for position, candidate in enumerate(candidates):
        candidate.score = round(float(np.mean([column[position] for column in columns])), 3)
    ordered = sorted(candidates, key=lambda c: (c.verdict == "candidate", sum(g["passed"] for g in c.gates), c.score), reverse=True)
    for position, candidate in enumerate(ordered, 1):
        candidate.rank = position
    return ordered


# ---- the runner -----------------------------------------------------------------

@dataclass
class ExperimentResult:
    symbol: str
    timeframe: str
    candidates: list[Candidate]          # in rank order
    evaluation: roles.QuantEvaluation
    costs: FxCosts
    hurdle: float
    dataset: dict
    dropped: list[str] = field(default_factory=list)
    credits: dict[str, str] = field(default_factory=dict)
    report_path: Path | None = None

    def selected(self) -> list[Candidate]:
        return [c for c in self.candidates if c.verdict == "candidate"]


def _evaluate(candidate: Candidate, dataset: ResearchDataset, costs: FxCosts, cfg: EvaluationConfig) -> None:
    trades = candidate.backtest.trades
    candidate.split = breakdowns(trades)
    candidate.weak = weak_periods(candidate.split)
    candidate.everywhere = loses_everywhere(candidate.split)
    candidate.folds = fold_expectancies(trades, cfg.folds)
    candidate.stressed_expectancy = reprice(candidate.backtest, costs.scaled(cfg.cost_stress_multiple)).get("expectancy_bps") if len(trades) else None


def run_experiments(ids: list[int], vary: bool, store: BarStore, catalog: Catalog, book: StrategyBook, settings: Settings,
                    costs: FxCosts = FxCosts(), llm: StructuredLLM | None = None, log: Callable[[str], None] = print) -> ExperimentResult:
    cfg = settings.evaluation
    bases = [book.get(strategy_id) for strategy_id in ids]
    rejected = [f"#{b['id']} {b['name']}" for b in bases if b["status"] == "rejected"]
    if rejected:
        raise ValueError("these strategies were rejected in review and cannot be backtested: " + ", ".join(rejected))
    markets = {(b["symbol"], b["timeframe"]) for b in bases}
    if len(markets) != 1:
        raise ValueError("strategies in one comparison must share a symbol and timeframe; run the others separately")
    symbol, timeframe = markets.pop()

    bars, entry = load_validated(symbol, store, catalog)
    train, holdout = build_dataset(bars, symbol, timeframe).split(settings.validation.holdout_fraction)
    described = {**train.describe(), "holdout_days": holdout.trading_days(), "source": entry["source"], "quality": entry["verdict"]}
    log(f"Backtesting on {symbol} {timeframe}: {described['days']} training days to {described['last_day']}; {described['holdout_days']} later days untouched")
    log(f"Costs: {costs.round_trip_bps:g} bps a round trip (spread {costs.spread_bps:g}, commission {2 * costs.commission_bps_per_side:g}, slippage {2 * costs.slippage_bps_per_side:g})")

    candidates = [Candidate(b["spec"], b["id"], None, None, backtest_rules(b["spec"], train, costs)) for b in bases]
    seen = {b["spec"].spec_hash() for b in bases}            # two bases can lead to the same variation; test it once
    dropped: list[str] = []
    if vary:
        log("\n01 Compare strategy variations")
        for base in bases:
            for tag, change, spec in variations(base["spec"]):
                if spec.spec_hash() in seen:
                    continue
                seen.add(spec.spec_hash())
                review = ReviewReport(risk=check_risk_conditions(spec, settings.rule_limits))
                source = render_rules(spec)
                review.code = review_code(source)
                review.behaviour, trades = check_strategy(spec, source, train.bars, settings.rule_limits)
                review.trades, review.logic_by, review.logic_notes = int(len(trades)), "not run", "A variation for comparison; it does not claim to restate the original hypothesis."
                hard = [c for c in review.all_checks() if c.status == "fail" and c.name != "activity"]
                if hard or len(trades) == 0:
                    dropped.append(f"{spec.name}: " + ("; ".join(f"{c.name}: {c.detail}" for c in hard) or "took no trades"))
                    log(f"   dropped {spec.name}: failed review")
                    continue
                strategy_id = book.save(spec, base["hypothesis"], "backtest_ready", review, [f"Variation of #{base['id']} {base['name']}: {change}."])
                candidates.append(Candidate(spec, strategy_id, change, base["id"], backtest_rules(spec, train, costs)))
                log(f"   #{strategy_id} {tag}: {change}")

    for candidate in candidates:
        _evaluate(candidate, train, costs, cfg)
    hurdle = significance_hurdle(len(candidates), cfg)

    log("\n04 Detect possible overfitting")
    for candidate in candidates:
        apply_gates(candidate, hurdle, cfg)
    provisional = rank_candidates(candidates)
    examine = {id(c) for c in provisional[:3]} | {id(c) for c in candidates if (c.metrics.get("expectancy_bps") or 0) > 0}
    for candidate in candidates:
        if id(candidate) in examine and candidate.metrics["trades"] > 0:
            candidate.sensitivity = sensitivity(candidate.spec, candidate.backtest, train, costs)
            sens = candidate.sensitivity
            if sens.get("neighbours"):
                log(f"   #{candidate.strategy_id} {candidate.spec.name}: {sens['neighbours']} nearby settings, expectancy {sens['worst_expectancy_bps']:+.2f} to "
                    f"{sens['best_expectancy_bps']:+.2f} bps (base {sens['base_expectancy_bps']:+.2f}); most sensitive to {sens['most_sensitive']}")
        apply_gates(candidate, hurdle, cfg)
    log(f"   luck hurdle for {len(candidates)} strategies compared at once: t = {hurdle:.2f}")

    log("\n02 Rank candidates on multiple metrics")
    ranked = rank_candidates(candidates)
    for candidate in ranked:
        m = candidate.metrics
        failed = [g["name"] for g in candidate.gates if not g["passed"]]
        log(f"   {candidate.rank}. #{candidate.strategy_id} {candidate.spec.name[:62]:<62} net {m['net_return']:+7.2%}  PF {m['profit_factor'] if m['profit_factor'] is not None else '-':<5}  "
            f"DD {m['max_drawdown']:6.2%}  exp {(m['expectancy_bps'] or 0):+6.2f} bps  n {m['trades']:<5} "
            + ("CANDIDATE" if not failed else "fails " + ", ".join(failed)))

    log("\n03 Identify weak performance periods")
    for candidate in ranked[:3]:
        for weak in candidate.weak[:3]:
            log(f"   #{candidate.strategy_id}: {weak['dimension'].replace('_', ' ')} = {weak['condition']}: {weak['expectancy_bps']:+.2f} bps over {weak['trades']} trades")
        if not candidate.weak and candidate.everywhere:
            log(f"   #{candidate.strategy_id}: loses in every condition of " + ", ".join(d.replace("_", " ") for d in candidate.everywhere) + ": there is no period where it works")
        elif not candidate.weak:
            log(f"   #{candidate.strategy_id}: no condition with 20 or more trades has negative expectancy")

    log("\n05 Recommend the next research experiments")
    batch = {"symbol": symbol, "timeframe": timeframe, "training_days": described["days"], "round_trip_cost_bps": costs.round_trip_bps,
             "t_hurdle": round(hurdle, 2), "strategies_compared": len(ranked), "gate_thresholds": settings.to_dict()["evaluation"],
             "strategies": [c.row() for c in ranked]}
    credits = {"Backtest Engine": "event-driven rule runtime with costs"}
    evaluation, credits["Quant Analyst"] = roles.QUANT_EVALUATOR.run(llm, batch, lambda: roles.evaluation_by_rules(batch), log)
    log(f"   {evaluation.selection}")
    for item in evaluation.next_experiments:
        log(f"   - {item}")

    for candidate in ranked:
        if candidate.strategy_id is not None:
            book.set_status(candidate.strategy_id, "candidate" if candidate.verdict == "candidate" else "no_edge",
                            {"rank": candidate.rank, "of": len(ranked), "verdict": candidate.verdict, "metrics": candidate.metrics, "gates": candidate.gates})
    return ExperimentResult(symbol, timeframe, ranked, evaluation, costs, hurdle, described, dropped, credits)


# ---- the report -----------------------------------------------------------------

def _pct(value, digits: int = 1) -> str:
    return "-" if value is None else f"{value:+.{digits}%}"


def _num(value, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def render_experiment_report(result: ExperimentResult) -> str:
    ranked, selected, evaluation = result.candidates, result.selected(), result.evaluation
    cost = result.costs
    lines = [f"# Backtest and evaluation: {result.symbol} {result.timeframe}", "",
             f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · {len(ranked)} strategies · {result.dataset['days']} training days, "
             f"{result.dataset['first_day']} to {result.dataset['last_day']} ({result.dataset['source']} data, quality {result.dataset['quality']}) · "
             f"{result.dataset['holdout_days']} later days untouched · costs {cost.round_trip_bps:g} bps a round trip", "",
             f"**Result:** " + (f"{len(selected)} of {len(ranked)} strategies qualify as candidates." if selected else f"none of the {len(ranked)} strategies qualifies as a candidate."), "",
             evaluation.summary, "",
             "> In-sample results on historical data, net of assumed costs. Not financial advice, and not evidence a strategy will make money.", "",
             "## 1. Ranking", "",
             "Ordered by evidence: strategies passing every gate first, then by gates passed, then by a score across return, profit factor, "
             "drawdown, expectancy, significance, consistency and cost stress. Rank is not a recommendation.", "",
             "| Rank | Strategy | Net return | Profit factor | Max drawdown | Expectancy, bps | t | Trades | Verdict |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c in ranked:
        m = c.metrics
        failed = [g["name"].replace("_", " ") for g in c.gates if not g["passed"]]
        verdict = "**candidate**" if not failed else "fails " + ", ".join(failed)
        lines.append(f"| {c.rank} | #{c.strategy_id} {c.spec.name} | {_pct(m['net_return'])} | {_num(m['profit_factor'])} | {_pct(-m['max_drawdown'])} | "
                     f"{_num(m['expectancy_bps'])} | {_num(m['t_stat'])} | {m['trades']} | {verdict} |")
    lines += ["", f"**Selection:** {evaluation.selection}", ""]

    varied = [c for c in ranked if c.base_id is not None]
    if varied:
        by_id = {c.strategy_id: c for c in ranked}
        lines += ["## 2. Variations compared", "",
                  "Each variation changes one thing about its base strategy.", "",
                  "| Strategy | What changed | Expectancy, bps | Change vs base | Profit factor | Trades |", "| --- | --- | --- | --- | --- | --- |"]
        for base_id in dict.fromkeys(c.base_id for c in varied):
            base = by_id.get(base_id)
            if base:
                lines.append(f"| #{base.strategy_id} {base.spec.name} | base | {_num(base.metrics['expectancy_bps'])} | - | {_num(base.metrics['profit_factor'])} | {base.metrics['trades']} |")
            for c in sorted((v for v in varied if v.base_id == base_id), key=lambda v: -(v.metrics.get("expectancy_bps") or -1e9)):
                delta = (c.metrics.get("expectancy_bps") or 0) - ((base.metrics.get("expectancy_bps") or 0) if base else 0)
                lines.append(f"| #{c.strategy_id} | {c.change} | {_num(c.metrics['expectancy_bps'])} | {delta:+.2f} | {_num(c.metrics['profit_factor'])} | {c.metrics['trades']} |")
        if result.dropped:
            lines += ["", "Dropped before backtesting: " + "; ".join(result.dropped) + "."]
        lines.append("")

    lines += ["## 3. Key metrics", ""]
    for c in ranked[:3]:
        m, exposure = c.metrics, c.metrics.get("exposure", {})
        lines += [f"### Rank {c.rank}: #{c.strategy_id} {c.spec.name}", "",
                  "| Metric | Value | |", "| --- | --- | --- |",
                  f"| Net return | {_pct(m['net_return'], 2)} | {_pct(m.get('annual_return'), 2)} a year; {_pct(m.get('gross_return'), 2)} before costs |",
                  f"| Profit factor | {_num(m['profit_factor'])} | win rate {_pct(m.get('win_rate'), 0).lstrip('+')}, average win {_num(m.get('average_win_bps'))} bps, average loss {_num(m.get('average_loss_bps'))} bps |",
                  f"| Maximum drawdown | {_pct(-m['max_drawdown'], 2)} | on closed trades |",
                  f"| Expectancy | {_num(m['expectancy_bps'])} bps a trade | {_num(m.get('expectancy_r'), 3)} R; {_num(m.get('gross_expectancy_bps'))} bps before costs; t = {_num(m['t_stat'])} |",
                  f"| Trade count | {m['trades']} | {_num(m.get('trades_per_year'), 0)} a year; {m.get('long_trades', 0)} long, {m.get('short_trades', 0)} short |"]
        if exposure:
            lines.append(f"| Risk exposure | {_num(exposure.get('average_position_size'))}x equity average position | in the market {_pct(exposure.get('share_of_time_in_market'), 0).lstrip('+')} of the time; "
                         f"annual volatility {_pct(exposure.get('annual_volatility'), 1).lstrip('+')}; worst trade {_pct(exposure.get('worst_trade_pct_of_equity'), 2)}; "
                         f"top 5 trades are {_pct(exposure.get('share_of_profit_from_top_5_trades'), 0).lstrip('+')} of gross profit |")
        lines += ["", "| Gate | Result | Value | Needed | What it checks |", "| --- | --- | --- | --- | --- |"]
        lines += [f"| {g['name'].replace('_', ' ')} | {'pass' if g['passed'] else 'FAIL'} | {g['value'] if g['value'] is not None else '-'} | {g['needed']} | {g['detail']} |" for g in c.gates]
        lines.append("")

    lines += ["## 4. Weak performance periods", ""]
    lines += [f"- {item}" for item in evaluation.weaknesses] or ["No condition with enough trades to judge shows a loss."]
    lines += ["", "A condition is listed as weak only when the strategy makes money in another condition of the same kind. "
              "A strategy that loses in every regime has no weak period; it has no edge."]
    for c in ranked[:2]:
        for dimension in ("volatility_regime", "session", "direction", "year"):
            buckets = c.split.get(dimension, {})
            if len(buckets) < 2:
                continue
            lines += ["", f"#{c.strategy_id} by {dimension.replace('_', ' ')}:", "", "| Condition | Trades | Expectancy, bps | t | Profit factor | P&L, % of equity |", "| --- | --- | --- | --- | --- | --- |"]
            lines += [f"| {label} | {b['trades']} | {_num(b['expectancy_bps'])} | {_num(b['t_stat'])} | {_num(b['profit_factor'])} | {_num(b['pnl_pct_of_equity'])} |" for label, b in buckets.items()]
    lines.append("")

    lines += ["## 5. Overfitting checks", ""]
    lines += [f"- {item}" for item in evaluation.overfitting] or ["No signs of overfitting were found, which is not proof there is none."]
    lines += ["", f"Luck hurdle: with {len(ranked)} strategies compared at once, a t-statistic of {result.hurdle:.2f} is needed before the best one can be told from chance.", ""]
    examined = [c for c in ranked if c.sensitivity and c.sensitivity.get("neighbours")]
    if examined:
        lines += ["Parameter sensitivity (each parameter moved about 20% either way, one at a time):", "",
                  "| Strategy | Settings tried | Base, bps | Worst | Median | Best | Still positive | Most sensitive to |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for c in examined:
            s = c.sensitivity
            lines.append(f"| #{c.strategy_id} {c.spec.name} | {s['neighbours']} | {s['base_expectancy_bps']:+.2f} | {s['worst_expectancy_bps']:+.2f} | {s['median_expectancy_bps']:+.2f} | "
                         f"{s['best_expectancy_bps']:+.2f} | {s['share_positive']:.0%} | {s['most_sensitive']} ({s['largest_swing_bps']:.2f} bps swing) |")
        lines.append("")
    stretches = [c for c in ranked[:5] if c.folds]
    if stretches:
        lines += ["Expectancy in consecutive stretches of the history, bps:", "", "| Strategy | " + " | ".join(f"Stretch {n}" for n in range(1, len(stretches[0].folds) + 1)) + " | At doubled costs |",
                  "| --- | " + " | ".join("---" for _ in stretches[0].folds) + " | --- |"]
        lines += [f"| #{c.strategy_id} {c.spec.name} | " + " | ".join(_num(f) for f in c.folds) + f" | {_num(c.stressed_expectancy)} |" for c in stretches]
        lines.append("")

    lines += ["## 6. Next experiments", ""]
    lines += [f"- {item}" for item in evaluation.next_experiments] or ["None proposed."]
    lines += ["", "---", "", "| Step | Done by |", "| --- | --- |"]
    lines += [f"| {role} | {source} |" for role, source in result.credits.items()]
    lines += ["", f"Costs assumed: spread {cost.spread_bps:g} bps once per round trip, commission {cost.commission_bps_per_side:g} bps and slippage "
              f"{cost.slippage_bps_per_side:g} bps per side. Positions are sized by risk to the stop and capped by the strategy's leverage limit; "
              "equity changes when a trade closes."]
    return "\n".join(lines) + "\n"


def save_experiment_report(result: ExperimentResult, directory: Path | None = None) -> Path:
    directory = directory or (home() / "reports")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"backtest-{result.symbol}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}.md"
    path.write_text(render_experiment_report(result))
    result.report_path = path
    return path
