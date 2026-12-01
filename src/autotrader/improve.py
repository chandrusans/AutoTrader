"""The self-improvement loop: research, develop, test, evaluate, improve, revalidate.

    01 Research     new hypotheses, each from a specific discovery in the results
    02 Develop      the modified rules are reviewed and compiled like any strategy
    03 Test         a fresh backtest on the training days
    04 Evaluate     gates, weak periods, parameter nudges; compared with the version it came from
    05 Improve      the best version so far becomes the starting point for the next round
    06 Revalidate   the best candidate, if there is one, is tested once on unseen data

Two rules keep the loop honest. Every version ever tried on a market raises the
significance bar for all of them, so improving by trial and error makes passing
harder, not easier. And a line of strategies gets one look at the unseen data:
whatever the result, it is not improved against that data again.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from pydantic import ValidationError

from . import agents as roles
from .config import Settings, home
from .develop import StrategyBook
from .experiments import (TREND_LONG, TREND_SHORT, Candidate, assess, derive, load_market, log_ranking, record_standing,
                          review_variant, with_conditions)
from .llm import LLMError, StructuredLLM, to_api_schema
from .rule_backtest import FxCosts, backtest_rules
from .rulespec import RuleSpec, clock, describe_rules
from .store import BarStore, Catalog

AREAS = {"entry": "Entry conditions", "exit": "Exit logic", "parameters": "Parameters", "market_filter": "Market filters", "risk": "Risk settings"}
MIN_GAP_BPS = 0.5                    # a difference between conditions smaller than this is not worth acting on
MIN_BUCKET = 30
SESSION_SPAN = {"asia": (0, 480), "london": (480, 780), "overlap": (780, 1020), "new_york": (1020, 1320)}


@dataclass
class Improvement:
    area: str
    tag: str
    discovery: str
    hypothesis: str
    spec: RuleSpec


def _hhmm(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def propose_by_rules(champion: Candidate, tried: set[str], avoid: set[str] = frozenset()) -> list[Improvement]:
    """Changes suggested by the evidence, strongest evidence first, then alternatives worth one test each.

    ``tried`` holds rules already tested; ``avoid`` holds changes that did not
    help when made earlier on this line, which are not made again on a descendant.
    """
    spec, metrics, split = champion.spec, champion.metrics, champion.split
    found: list[Improvement] = []

    def add(area: str, tag: str, discovery: str, hypothesis: str, new: RuleSpec | None = None, **updates) -> None:
        new = new or derive(spec, tag, **updates)
        if tag in avoid or new is None or new.spec_hash() in tried or any(i.spec.spec_hash() == new.spec_hash() for i in found):
            return
        found.append(Improvement(area, tag, discovery, hypothesis, new))

    def contrast(dimension: str):
        buckets = {k: v for k, v in split.get(dimension, {}).items() if v["trades"] >= MIN_BUCKET and k != "unknown" and v["expectancy_bps"] is not None}
        if len(buckets) < 2:
            return None
        best, worst = max(buckets, key=lambda k: buckets[k]["expectancy_bps"]), min(buckets, key=lambda k: buckets[k]["expectancy_bps"])
        if buckets[best]["expectancy_bps"] - buckets[worst]["expectancy_bps"] < MIN_GAP_BPS:
            return None
        return best, worst, buckets

    def numbers(label: str, bucket: dict) -> str:
        return f"{label} ({bucket['expectancy_bps']:+.2f} bps a trade over {bucket['trades']} trades)"

    # Market filters: regime-specific behaviour.
    found_gap = contrast("volatility_regime")
    if found_gap and spec.vol_regime == "any":
        best, worst, b = found_gap
        add("market_filter", f"{best}-vol only", f"It performs worse on {numbers(worst + '-volatility days', b[worst])} than on {numbers(best + '-volatility days', b[best])}.",
            f"Trading only on days that begin in the {best}-volatility regime removes the weaker trades without changing the rules.", vol_regime=best)
    found_gap = contrast("direction")
    if found_gap and spec.direction == "both":
        best, worst, b = found_gap
        add("market_filter", f"{best} only", f"The {numbers(worst + ' side', b[worst])} does worse than the {numbers(best + ' side', b[best])}.",
            f"The setup only works on the {best} side on this instrument, so the {worst} side is dropped.",
            direction=best, **({"short_entry": [], "short_exit": []} if best == "long" else {"long_entry": [], "long_exit": []}))
    found_gap = contrast("session")
    if found_gap:
        best, worst, b = found_gap
        start, end = clock(spec.entry_window.start), clock(spec.entry_window.end)
        weak_start, weak_end = SESSION_SPAN.get(worst, (None, None))
        window = None
        if weak_start is not None and weak_start <= start < weak_end < end:
            window = {"start": _hhmm(weak_end), "end": spec.entry_window.end}
        elif weak_start is not None and start < weak_start < end <= weak_end:
            window = {"start": spec.entry_window.start, "end": _hhmm(weak_start)}
        if window:
            add("market_filter", f"skip {worst.replace('_', ' ')}", f"Entries in the {numbers(worst.replace('_', ' ') + ' part of the day', b[worst])} do worse than in the {numbers(best.replace('_', ' ') + ' part', b[best])}.",
                f"Narrowing the entry window to {window['start']}-{window['end']} London time leaves out the hours where the setup fails.", entry_window=window)

    # Exit logic: what the exits did to the trades.
    reasons = split.get("exit_reason", {})
    target, risk = spec.risk.target, spec.risk
    ran_out = reasons.get("time") or reasons.get("max_bars")
    total = max(metrics.get("trades") or 0, 1)
    if target and (risk.time_exit or risk.max_bars) and ran_out and ran_out["trades"] >= 20 and (ran_out["expectancy_bps"] or 0) > 0:
        add("exit", "no target", f"Trades that ran to the {'time exit' if 'time' in reasons else 'bar limit'} averaged {ran_out['expectancy_bps']:+.2f} bps over {ran_out['trades']} trades, so the fixed target may be cutting winners short.",
            "Without a target, winning trades run until the scheduled exit and the average win grows.", **{"risk.target": None})
    stopped = reasons.get("stop", {}).get("trades", 0) / total
    stop = spec.model_dump(mode="json")["risk"]["stop"]
    if stop["type"] in ("atr", "percent") and stopped >= 0.55:
        add("risk", "wider stop", f"{stopped:.0%} of trades were stopped out before the move had time to develop.",
            "A stop half as far again survives ordinary noise, at the cost of a larger loss when it is hit.", **{"risk.stop": {**stop, "value": round(stop["value"] * 1.5, 6)}})
    elif stop["type"] in ("atr", "percent") and total >= MIN_BUCKET and stopped <= 0.2:
        add("risk", "tighter stop", f"Only {stopped:.0%} of trades reached the stop, so it is doing little while sizing every position.",
            "A stop a third closer cuts losing trades sooner and allows a larger position for the same risk.", **{"risk.stop": {**stop, "value": round(stop["value"] / 1.5, 6)}})

    # Parameters: only when the nudges point one way.
    base = metrics.get("expectancy_bps") or 0.0
    by_parameter: dict[str, dict[bool, dict]] = {}
    for result in champion.nudged:
        by_parameter.setdefault(result["parameter"], {})[result["factor"] > 1] = result
    for parameter, sides in by_parameter.items():
        if len(sides) != 2:
            continue
        better, other = (sides[True], sides[False]) if sides[True]["expectancy_bps"] >= sides[False]["expectancy_bps"] else (sides[False], sides[True])
        if better["expectancy_bps"] - base >= MIN_GAP_BPS and other["expectancy_bps"] <= base:
            way = "up" if better["factor"] > 1 else "down"
            tag = f"{parameter} {way}"
            moved = better["spec"].model_copy(update={"name": f"{spec.name.split(' (')[0]} ({tag})"[:70]})
            add("parameters", tag, f"Moving the {parameter} {way} by about 20% changed expectancy from {base:+.2f} to {better['expectancy_bps']:+.2f} bps, and moving it the other way gave {other['expectancy_bps']:+.2f}.",
                f"The {parameter} is set on the wrong side of its useful range; the result should keep improving in that direction, not just at one value.", new=moved)

    # Alternatives with no specific evidence behind them: one test each.
    if target and risk.trail_atr is None:
        hit = reasons.get("target", {}).get("trades", 0) / total
        trail = stop["value"] if stop["type"] == "atr" else 2.0
        add("exit", "trail exit", f"The fixed target was reached on {hit:.0%} of trades; the rest were stopped or closed on time.",
            "A trailing stop keeps part of a move on trades that never reach a fixed target.", **{"risk.target": None, "risk.trail_atr": trail})
    used = {o.name for o in spec.operands()}
    room = len(spec.long_entry) < 5 and len(spec.short_entry) < 5
    if "ema" not in used and room:
        add("market_filter", "trend filter", "The rules take trades with and against the prevailing trend alike.",
            "Taking longs only when EMA 50 is above EMA 200, and shorts only when below, removes counter-trend trades.", **with_conditions(spec, TREND_LONG, TREND_SHORT))
    if "adx" not in used and room:
        strong = {"left": {"name": "adx", "window": 14, "value": 0.0}, "op": ">", "right": {"name": "const", "window": 0, "value": 20.0}}
        add("entry", "ADX confirmation", "The entry rule fires whether or not the market is trending.",
            "Requiring ADX(14) above 20 keeps only entries made while a trend is in force.", **with_conditions(spec, strong, strong))
    if "roc" not in used and room:
        rising = {"left": {"name": "roc", "window": 4, "value": 0.0}, "op": ">", "right": {"name": "const", "window": 0, "value": 0.0}}
        add("entry", "momentum confirmation", "The entry rule does not check that price is already moving in the trade's direction.",
            "Requiring the last hour's move to agree with the trade filters out entries into a stalling market.", **with_conditions(spec, rising, {**rising, "op": "<"}))
    return found


def _propose(champion: Candidate, tried: set[str], lessons: list[dict], limit: int, settings: Settings, llm: StructuredLLM | None,
             log: Callable[[str], None]) -> tuple[list[Improvement], str]:
    unhelpful = {l["detail"].get("change") for l in lessons if l["outcome"] != "better"}      # learn from what did not work
    by_rules = lambda: propose_by_rules(champion, tried, unhelpful)[:limit]
    if llm is None:
        return by_rules(), "rules"
    payload = {"strategy": champion.row(), "rules": describe_rules(champion.spec), "spec": champion.spec.model_dump(mode="json"),
               "parameter_nudges": [{"parameter": r["parameter"], "factor": r["factor"], "expectancy_bps": r["expectancy_bps"]} for r in champion.nudged],
               "lessons_so_far": [{"area": l["area"], "discovery": l["discovery"], "hypothesis": l["hypothesis"], "outcome": l["outcome"], **l["detail"]} for l in lessons],
               "risk_limits": settings.to_dict()["rule_limits"], "proposals_wanted": limit}
    try:
        answer = llm.ask_json(roles.IMPROVER.system, json.dumps(payload, indent=1, default=str), to_api_schema(roles.ImprovementPlan), label="strategy researcher")
    except LLMError as error:
        log(f"   Strategy Researcher: model call failed ({error}); using the rule-based version")
        return by_rules(), "rules (model call failed)"
    if answer.get("analysis"):
        log(f"   {answer['analysis']}")
    proposals: list[Improvement] = []
    for raw in answer.get("proposals", []) if isinstance(answer.get("proposals"), list) else []:
        try:
            raw["strategy"] = {**raw["strategy"], "symbol": champion.spec.symbol, "timeframe": champion.spec.timeframe}
            item = roles.ProposedImprovement.model_validate(raw)
        except (ValidationError, KeyError, TypeError) as error:
            log(f"   discarded an invalid proposal: {str(error).splitlines()[0][:120]}")
            continue
        if item.strategy.spec_hash() not in tried and item.strategy.spec_hash() != champion.spec.spec_hash():
            proposals.append(Improvement(item.area, item.strategy.name[:40], item.discovery, item.hypothesis, item.strategy))
    return proposals[:limit], llm.model


def revalidate(candidate: Candidate, dataset, first_unseen_day: str, costs: FxCosts, settings: Settings) -> dict:
    """Test one strategy on the days nobody has looked at. Indicators warm up on earlier data; only trades opened on unseen days count."""
    cfg = settings.revalidation
    unseen = backtest_rules(candidate.spec, dataset, costs, from_day=first_unseen_day).metrics
    inside = candidate.metrics
    expectancy, before = unseen.get("expectancy_bps"), inside.get("expectancy_bps") or 0.0
    kept = (expectancy / before) if expectancy is not None and before > 0 else None
    gate = lambda name, passed, value, needed, detail: {"name": name, "passed": bool(passed), "value": value, "needed": needed, "detail": detail}
    gates = [
        gate("trades", unseen["trades"] >= cfg.min_trades, unseen["trades"], cfg.min_trades, "enough unseen trades to judge"),
        gate("expectancy", (expectancy or 0) > 0, expectancy, 0.0, "average profit per trade after costs on unseen data, in bps"),
        gate("significance", unseen.get("t_stat") is not None and unseen["t_stat"] >= cfg.min_t_stat, unseen.get("t_stat"), cfg.min_t_stat, "t-statistic of the unseen expectancy, judged on its own"),
        gate("profit_factor", unseen.get("profit_factor") is not None and unseen["profit_factor"] >= cfg.min_profit_factor, unseen.get("profit_factor"), cfg.min_profit_factor, "gross profit over gross loss on unseen data"),
        gate("drawdown", unseen["max_drawdown"] <= cfg.max_drawdown, unseen["max_drawdown"], cfg.max_drawdown, "largest closed-trade decline on unseen data"),
        gate("holds_up", kept is not None and kept >= cfg.min_share_of_in_sample, round(kept, 2) if kept is not None else None, cfg.min_share_of_in_sample, "unseen expectancy as a share of the in-sample figure"),
    ]
    return {"strategy_id": candidate.strategy_id, "name": candidate.spec.name, "first_unseen_day": first_unseen_day, "passed": all(g["passed"] for g in gates),
            "gates": gates, "unseen": unseen, "in_sample": {k: inside.get(k) for k in ("net_return", "profit_factor", "max_drawdown", "expectancy_bps", "t_stat", "trades")}}


@dataclass
class Version:
    """One step of the loop: a change, why it was made, and what it did."""
    iteration: int
    strategy_id: int
    parent_id: int
    improvement: Improvement
    before: dict
    after: dict
    outcome: str


@dataclass
class ImprovementResult:
    symbol: str
    timeframe: str
    root_id: int
    root_name: str
    ranked: list[Candidate]
    versions: list[Version]
    dropped: list[str]
    revalidation: dict | None
    hurdle: float
    compared: int
    dataset: dict
    costs: FxCosts
    stopped_because: str
    credits: dict[str, str] = field(default_factory=dict)
    report_path: Path | None = None

    def champion(self) -> Candidate:
        return self.ranked[0]


_KEEP = ("net_return", "profit_factor", "max_drawdown", "expectancy_bps", "t_stat", "trades")


def run_improvement(strategy_id: int, iterations: int, per_iteration: int, store: BarStore, catalog: Catalog, book: StrategyBook,
                    settings: Settings, costs: FxCosts = FxCosts(), llm: StructuredLLM | None = None, revalidate_best: bool = True,
                    log: Callable[[str], None] = print) -> ImprovementResult:
    start = book.get(strategy_id)
    if start["status"] == "rejected":
        raise ValueError(f"strategy {strategy_id} was rejected in review and cannot be improved")
    root_id = book.root_of(strategy_id)
    looked = book.holdout_look(root_id)
    if looked:
        raise ValueError(f"this line of strategies has already had its one look at the unseen data (strategy #{looked['strategy_id']}, "
                         f"{'passed' if looked['passed'] else 'failed'}); improving it further against that data would be overfitting")
    symbol, timeframe = start["symbol"], start["timeframe"]
    root = book.get(root_id)
    root_name = root["name"].split(" (")[0]

    dataset, train, _, described = load_market(symbol, timeframe, store, catalog, settings)
    log(f"Improving #{root_id} {root['name']} on {symbol} {timeframe}: {described['days']} training days to {described['last_day']}; "
        f"{described['holdout_days']} unseen days from {described['holdout_first_day']} kept for revalidation")
    log(f"Costs: {costs.round_trip_bps:g} bps a round trip")

    members = [row for row in book.lineage(root_id) if row["status"] != "rejected"]
    candidates = [Candidate(row["spec"], row["id"], (row["origin"] or {}).get("tag"), row["parent_id"], backtest_rules(row["spec"], train, costs)) for row in members]
    count = lambda: len(book.evaluated_ids(symbol, timeframe) | {c.strategy_id for c in candidates})
    log(f"\n03 Test and 04 Evaluate: {len(candidates)} version{'s' if len(candidates) != 1 else ''} in this line so far")
    ranked, hurdle = assess(candidates, train, costs, settings.evaluation, count())
    record_standing(book, ranked)
    log_ranking(ranked, log)

    versions: list[Version] = []
    dropped: list[str] = []
    credits = {"Backtest Engine": "event-driven rule runtime with costs"}
    stopped = f"completed {iterations} rounds"
    for iteration in range(1, iterations + 1):
        champion = ranked[0]
        if not champion.nudged and champion.metrics["trades"] > 0:
            from .experiments import neighbour_results
            champion.nudged = neighbour_results(champion.spec, train, costs)
        tried = {row["spec"].spec_hash() for row in book.lineage(root_id)} | {c.spec.spec_hash() for c in candidates}
        tried |= {row["spec"].spec_hash() for row in book.all("rejected")}
        log(f"\nRound {iteration}/{iterations}: 05 Improve, starting from #{champion.strategy_id} {champion.spec.name} "
            f"({(champion.metrics.get('expectancy_bps') or 0):+.2f} bps a trade)")
        proposals, credits["Strategy Researcher"] = _propose(champion, tried, book.lessons(root_id=root_id), per_iteration, settings, llm, log)
        if not proposals:
            log("   No further changes to try: every idea the evidence suggests has been tested.")
            stopped = f"ran out of ideas in round {iteration}"
            break

        fresh: list[tuple[Candidate, Improvement]] = []
        for proposal in proposals:
            log(f"   01 Research [{AREAS[proposal.area]}] {proposal.tag}")
            log(f"      discovery: {proposal.discovery}")
            log(f"      hypothesis: {proposal.hypothesis}")
            origin = {"area": proposal.area, "tag": proposal.tag, "discovery": proposal.discovery, "hypothesis": proposal.hypothesis, "iteration": iteration}
            existing = book.find(proposal.spec.spec_hash())
            if existing and existing["status"] == "rejected":
                log(f"      these rules were already rejected in review as #{existing['id']}; not repeated")
                dropped.append(f"{proposal.tag}: rejected in review earlier as #{existing['id']}")
                continue
            if existing:                                     # the same rules are already on file: use that record, do not duplicate it
                log(f"      02 Develop: these rules are already on file as #{existing['id']} {existing['name']}; using that record")
                if existing["root_id"] is None and existing["id"] != root_id:
                    book.set_lineage(existing["id"], champion.strategy_id, root_id, origin)
                candidate = Candidate(existing["spec"], existing["id"], proposal.tag, champion.strategy_id, backtest_rules(existing["spec"], train, costs))
                candidates.append(candidate)
                fresh.append((candidate, proposal))
                continue
            number = len(book.lineage(root_id)) + 1
            spec = proposal.spec.model_copy(update={"name": f"{root_name} v{number} ({proposal.tag})"[:70]})
            review, problems = review_variant(spec, train.bars, settings)                    # 02 Develop
            if problems:
                log(f"      02 Develop: failed review ({'; '.join(problems)[:160]})")
                dropped.append(f"{proposal.tag}: " + "; ".join(problems))
                continue
            new_id = book.save(spec, root["hypothesis"], "backtest_ready", review, [f"Version of #{champion.strategy_id}: {proposal.hypothesis}"])
            book.set_lineage(new_id, champion.strategy_id, root_id, origin)
            candidate = Candidate(spec, new_id, proposal.tag, champion.strategy_id, backtest_rules(spec, train, costs))   # 03 Test
            candidates.append(candidate)
            fresh.append((candidate, proposal))

        ranked, hurdle = assess(candidates, train, costs, settings.evaluation, count())      # 04 Evaluate
        record_standing(book, ranked)
        for candidate, proposal in fresh:
            before, after = champion.metrics, candidate.metrics
            change = (after.get("expectancy_bps") or 0) - (before.get("expectancy_bps") or 0)
            outcome = "better" if change >= settings.revalidation.min_change_bps else "worse" if change <= -settings.revalidation.min_change_bps else "no real change"
            detail = {"expectancy_before_bps": before.get("expectancy_bps"), "expectancy_after_bps": after.get("expectancy_bps"), "change_bps": round(change, 3),
                      "profit_factor_before": before.get("profit_factor"), "profit_factor_after": after.get("profit_factor"),
                      "trades_before": before.get("trades"), "trades_after": after.get("trades"), "verdict_after": candidate.verdict, "change": proposal.tag}
            book.add_lesson(symbol, timeframe, root_id, candidate.strategy_id, champion.strategy_id, proposal.area, proposal.discovery, proposal.hypothesis, outcome, detail)
            versions.append(Version(iteration, candidate.strategy_id, champion.strategy_id, proposal,
                                    {k: before.get(k) for k in _KEEP}, {k: after.get(k) for k in _KEEP}, outcome))
            log(f"      03 Test #{candidate.strategy_id}: {(before.get('expectancy_bps') or 0):+.2f} -> {(after.get('expectancy_bps') or 0):+.2f} bps a trade "
                f"({after.get('trades')} trades): {outcome.upper()}; {candidate.verdict}")
        log(f"   04 Evaluate: {count()} strategies tried on this market, luck hurdle now t = {hurdle:.2f}; best is #{ranked[0].strategy_id} {ranked[0].spec.name}")

    log("\nStanding after the loop:")
    log_ranking(ranked, log)

    outcome = None
    selected = [c for c in ranked if c.verdict == "candidate"]
    log("\n06 Revalidate on unseen data")
    if not selected:
        log("   No version passed the in-sample gates, so nothing is revalidated and the unseen data stays unseen.")
    elif not revalidate_best:
        log(f"   #{selected[0].strategy_id} {selected[0].spec.name} qualifies; revalidation was not requested, so the unseen data stays unseen.")
    else:
        best = selected[0]
        outcome = revalidate(best, dataset, described["holdout_first_day"], costs, settings)
        book.record_holdout_look(root_id, best.strategy_id, outcome["passed"], outcome)
        book.set_status(best.strategy_id, "validated" if outcome["passed"] else "failed_out_of_sample",
                        {"rank": best.rank, "of": len(ranked), "verdict": best.verdict, "metrics": best.metrics, "gates": best.gates})
        unseen = outcome["unseen"]
        log(f"   #{best.strategy_id} {best.spec.name}: {unseen['trades']} unseen trades from {described['holdout_first_day']}, "
            f"net {unseen['net_return']:+.2%}, profit factor {unseen['profit_factor']}, expectancy {(unseen['expectancy_bps'] or 0):+.2f} bps "
            f"(in-sample {(best.metrics.get('expectancy_bps') or 0):+.2f})")
        for gate in outcome["gates"]:
            log(f"   {'PASS' if gate['passed'] else 'FAIL'} {gate['name']}: {gate['value']} (needs {gate['needed']}) {gate['detail']}")
        log("   VALIDATED out-of-sample. This line has had its one look at the unseen data." if outcome["passed"]
            else "   FAILED out-of-sample. The in-sample result did not carry over; this line is closed.")
    return ImprovementResult(symbol, timeframe, root_id, root["name"], ranked, versions, dropped, outcome, hurdle, count(), described, costs, stopped, credits)


# ---- the report -----------------------------------------------------------------

def _pct(value, digits: int = 1) -> str:
    return "-" if value is None else f"{value:+.{digits}%}"


def _num(value, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def render_improvement_report(result: ImprovementResult) -> str:
    champion, versions = result.champion(), result.versions
    selected = [c for c in result.ranked if c.verdict == "candidate"]
    better = [v for v in versions if v.outcome == "better"]
    lines = [f"# Improvement loop: {result.root_name}", "",
             f"{result.symbol} · {result.timeframe} bars · {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · {result.dataset['days']} training days to "
             f"{result.dataset['last_day']} · {result.dataset['holdout_days']} unseen days from {result.dataset['holdout_first_day']} · costs {result.costs.round_trip_bps:g} bps a round trip", "",
             f"**Result:** {len(versions)} new version{'s' if len(versions) != 1 else ''} tested ({len(better)} better in-sample than the version it came from). "
             + (f"{len(selected)} version{'s' if len(selected) != 1 else ''} passed every in-sample gate. " if selected else "No version passed the in-sample gates. ")
             + ("The best was revalidated on unseen data and **" + ("passed" if result.revalidation["passed"] else "failed") + "**." if result.revalidation
                else "Nothing was revalidated, so the unseen data stays unseen."), "",
             "> In-sample improvement is expected whenever a change is chosen after looking at in-sample results. Only the unseen data shows whether it is real. Not financial advice.", "",
             "## 1. What was tried", ""]
    if versions:
        lines += ["| Round | Version | Area | Change | Expectancy before, bps | After | Trades | In-sample outcome |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        lines += [f"| {v.iteration} | #{v.strategy_id} from #{v.parent_id} | {AREAS[v.improvement.area]} | {v.improvement.tag} | {_num(v.before['expectancy_bps'])} | "
                  f"{_num(v.after['expectancy_bps'])} | {v.after['trades']} | {v.outcome} |" for v in versions]
        lines.append("")
        for v in versions:
            lines += [f"**#{v.strategy_id} {v.improvement.tag}** ({AREAS[v.improvement.area].lower()}, {v.outcome})", "",
                      f"- Discovery: {v.improvement.discovery}", f"- Hypothesis: {v.improvement.hypothesis}",
                      f"- Compared with #{v.parent_id}: expectancy {_num(v.before['expectancy_bps'])} to {_num(v.after['expectancy_bps'])} bps, profit factor "
                      f"{_num(v.before['profit_factor'])} to {_num(v.after['profit_factor'])}, net return {_pct(v.before['net_return'])} to {_pct(v.after['net_return'])}, "
                      f"trades {v.before['trades']} to {v.after['trades']}.", ""]
    else:
        lines += ["No new versions were tested.", ""]
    if result.dropped:
        lines += ["Not tested: " + "; ".join(result.dropped) + ".", ""]

    lines += ["## 2. Where the line stands", "",
              f"{result.compared} strategies have been tried on this market, so a t-statistic of {result.hurdle:.2f} is needed before one can be told from luck. "
              "Each new version raises that bar for all of them.", "",
              "| Rank | Version | Net return | Profit factor | Max drawdown | Expectancy, bps | t | Trades | Verdict |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c in result.ranked:
        m = c.metrics
        failed = [g["name"].replace("_", " ") for g in c.gates if not g["passed"]]
        lines.append(f"| {c.rank} | #{c.strategy_id} {c.spec.name} | {_pct(m['net_return'])} | {_num(m['profit_factor'])} | {_pct(-m['max_drawdown'])} | {_num(m['expectancy_bps'])} | "
                     f"{_num(m['t_stat'])} | {m['trades']} | " + ("**candidate**" if not failed else "fails " + ", ".join(failed)) + " |")
    lines += ["", f"### Best version: #{champion.strategy_id} {champion.spec.name}", ""] + [f"- {line}" for line in describe_rules(champion.spec)] + [""]

    lines += ["## 3. Revalidation on unseen data", ""]
    if result.revalidation:
        r = result.revalidation
        lines += [f"#{r['strategy_id']} {r['name']} was tested once on trades opened from {r['first_unseen_day']}: **{'passed' if r['passed'] else 'failed'}**.", "",
                  "| | In-sample | Unseen |", "| --- | --- | --- |",
                  f"| Net return | {_pct(r['in_sample']['net_return'], 2)} | {_pct(r['unseen']['net_return'], 2)} |",
                  f"| Profit factor | {_num(r['in_sample']['profit_factor'])} | {_num(r['unseen']['profit_factor'])} |",
                  f"| Maximum drawdown | {_pct(-(r['in_sample']['max_drawdown'] or 0), 2)} | {_pct(-(r['unseen']['max_drawdown'] or 0), 2)} |",
                  f"| Expectancy, bps | {_num(r['in_sample']['expectancy_bps'])} | {_num(r['unseen']['expectancy_bps'])} |",
                  f"| t | {_num(r['in_sample']['t_stat'])} | {_num(r['unseen']['t_stat'])} |",
                  f"| Trades | {r['in_sample']['trades']} | {r['unseen']['trades']} |", "",
                  "| Gate | Result | Value | Needed | What it checks |", "| --- | --- | --- | --- | --- |"]
        lines += [f"| {g['name'].replace('_', ' ')} | {'pass' if g['passed'] else 'FAIL'} | {g['value'] if g['value'] is not None else '-'} | {g['needed']} | {g['detail']} |" for g in r["gates"]]
        lines += ["", "This line of strategies has now had its one look at the unseen data. It will not be improved against that data again."
                  + (" Passing here is the condition for considering paper trading, not a promise of profit." if r["passed"] else ""), ""]
    else:
        lines += ["Nothing was revalidated. " + ("No version passed the in-sample gates, and a strategy that cannot pass on the data it was built on is not shown the unseen data."
                                                 if not selected else "A version qualifies, but revalidation was not requested."), ""]

    lines += ["## 4. What the loop learned", ""]
    if versions:
        for area, title in AREAS.items():
            tried = [v for v in versions if v.improvement.area == area]
            if tried:
                lines.append(f"- {title}: " + "; ".join(f"{v.improvement.tag} was {v.outcome} ({(v.after['expectancy_bps'] or 0) - (v.before['expectancy_bps'] or 0):+.2f} bps)" for v in tried) + ".")
        untried = [title for area, title in AREAS.items() if not any(v.improvement.area == area for v in versions)]
        if untried:
            lines.append(f"- Not explored this run: {', '.join(untried).lower()}.")
    else:
        lines.append("- Nothing new was learned: no versions were tested.")
    lines += ["", f"The loop stopped because it {result.stopped_because}. These lessons are stored and shown to the researcher the next time this line is improved.", "",
              "---", "", "| Step | Done by |", "| --- | --- |"] + [f"| {role} | {source} |" for role, source in result.credits.items()]
    return "\n".join(lines) + "\n"


def save_improvement_report(result: ImprovementResult, directory: Path | None = None) -> Path:
    directory = directory or (home() / "reports")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"improve-{result.symbol}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}.md"
    path.write_text(render_improvement_report(result))
    result.report_path = path
    return path
