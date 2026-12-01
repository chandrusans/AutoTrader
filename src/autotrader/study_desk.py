"""Market investigations: a question about a market, answered from validated data.

    1. Load and inspect the data (and refuse it if validation failed)
    2. Lead Orchestrator chooses the studies that answer the question
    3. Build the research dataset: bars, features, regimes
    4. Run the studies on the training days only
    5. Market Analyst answers the question from the results
    6. Write the research report

The holdout days are split off before any study runs, so a later strategy
built on these findings can still be tested on data nobody has looked at.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from . import agents as roles
from .config import Settings, home
from .dataset import ResearchDataset, build_dataset
from .llm import StructuredLLM
from .pipeline import load_validated
from .store import BarStore, Catalog
from .studies import STUDIES, run_studies


@dataclass
class StudyResult:
    question: str
    symbol: str
    timeframe: str
    entry: dict                       # catalog entry: source, range, cleaning log, quality report
    plan: roles.StudyPlan
    train: ResearchDataset
    holdout_days: int
    results: dict
    findings: roles.StudyFindings
    credits: dict[str, str] = field(default_factory=dict)
    usage: list[dict] = field(default_factory=list)
    report_path: Path | None = None


def _count_tests(node) -> int:
    if isinstance(node, dict):
        return int(node.get("t") is not None and "t" in node) + sum(_count_tests(v) for v in node.values())
    if isinstance(node, list):
        return sum(_count_tests(v) for v in node)
    return 0


def run_study(question: str, symbol: str, timeframe: str, store: BarStore, catalog: Catalog, settings: Settings,
              llm: StructuredLLM | None = None, log: Callable[[str], None] = print) -> StudyResult:
    credits: dict[str, str] = {}

    log(f"Loading {symbol.upper()} and checking data quality")
    bars, entry = load_validated(symbol, store, catalog)          # raises if validation failed
    quality = entry["quality"]
    log(f"  {entry['rows']:,} {entry['timeframe']} bars from {entry['source']}, {entry['first_ts'][:10]} to {entry['last_ts'][:10]}; data quality {quality.verdict.upper()}")
    for check in quality.problems():
        log(f"  {check.status.upper()} {check.name}: {check.detail}")

    log("Lead Orchestrator: choosing the studies")
    plan, credits["Lead Orchestrator"] = roles.LEAD_STUDY_PLAN.run(
        llm, {"question": question, "symbol": symbol.upper(), "timeframe": timeframe, "available_studies": roles.STUDY_MENU},
        lambda: roles.study_plan_by_rules(question, symbol.upper(), timeframe), log,
    )
    names = [name for name in STUDIES if name in plan.studies] or list(STUDIES)
    log(f"  {plan.interpretation}")
    for item in plan.unsupported:
        log(f"  not supported: {item}")

    log(f"Building the {timeframe} research dataset")
    dataset = build_dataset(bars, symbol, timeframe)
    train, holdout = dataset.split(settings.validation.holdout_fraction)
    described = train.describe()
    log(f"  {described['days']} training days ({described['first_day']} to {described['last_day']}); {holdout.trading_days()} later days held back unseen")

    log("Running studies: " + ", ".join(names))
    results = run_studies(train, names)
    credits["Studies"] = "calculation"

    log("Market Analyst: answering the question")
    meta = {**described, "holdout_days": holdout.trading_days(), "tests": _count_tests(results),
            "quality_problems": [f"{c.name}: {c.detail}" for c in quality.problems()]}
    findings, credits["Market Analyst"] = roles.MARKET_STUDY.run(
        llm, {"question": question, "dataset": meta, "data_quality": quality.to_dict(), "studies": results},
        lambda: roles.study_findings_by_rules(question, results, meta), log,
    )
    log(f"  {findings.answer}")
    return StudyResult(question, symbol.upper(), timeframe, entry, plan, train, holdout.trading_days(), results, findings,
                       credits, list(llm.usage) if llm is not None else [])


# ---- the report ----------------------------------------------------------------

def _cell(stats: dict | None, digits: int = 1) -> str:
    if not stats or stats.get("mean") is None:
        return "-"
    t = f" (t {stats['t']:.2f})" if stats.get("t") is not None else ""
    return f"{stats['mean']:+.{digits}f}{t}"


def _share(value) -> str:
    return "-" if value is None else f"{value:.0%}"


def render_study_report(result: StudyResult) -> str:
    entry, quality, plan, findings = result.entry, result.entry["quality"], result.plan, result.findings
    described = result.train.describe()
    lines: list[str] = []
    add = lines.append

    add(f"# Market study: {result.question}")
    add("")
    add(f"{result.symbol} · {result.timeframe} bars · {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · "
        f"studied {described['first_day']} to {described['last_day']} ({described['days']} trading days); the next {result.holdout_days} trading days are held back unseen")
    add("")
    add(f"**What was measured:** {plan.interpretation}")
    if plan.unsupported:
        add("")
        add("**Asked for but not measured:**")
        lines.extend(f"- {item}" for item in plan.unsupported)
    add("")
    add("> A description of past market behaviour, not a backtest and not financial advice.")
    add("")

    add("## Answer")
    add("")
    add(findings.answer)
    add("")

    add("## 1. Data quality")
    add("")
    add(f"Source: {entry['source']}. {entry['rows']:,} {entry['timeframe']} bars from {entry['first_ts'][:16]} to {entry['last_ts'][:16]} UTC. "
        f"Verdict: **{quality.verdict.upper()}**.")
    add("")
    add("| Check | Result | Evidence |")
    add("| --- | --- | --- |")
    for check in quality.checks:
        add(f"| {check.name.replace('_', ' ')} | {check.status} | {check.detail} |")
    cleaning = {k: v for k, v in entry["cleaning"].items() if k not in ("rows_in", "rows_out") and v}
    add("")
    add(f"Cleaning took {entry['cleaning']['rows_in']:,} raw rows to {entry['cleaning']['rows_out']:,} bars: "
        + (", ".join(f"{k.replace('_', ' ')} {v:,}" for k, v in cleaning.items()) or "no changes needed") + ".")
    if described["thin_days_excluded_from_studies"]:
        add(f"{described['thin_days_excluded_from_studies']} thin weekdays (holidays and half-sessions) are excluded from the studies.")
    add("")

    add("## 2. Findings")
    add("")
    lines.extend(f"- {item}" for item in findings.findings) if findings.findings else add("None.")
    add("")

    add("## 3. Evidence")
    breakout = result.results.get("breakout")
    if breakout and breakout.get("all_days", {}).get("breakouts"):
        add("")
        add("### Breakouts by volatility regime")
        add("")
        add(breakout["definition"])
        add("")
        add("| | Days | Breakouts | Follow-through, bps | After costs, bps | In range widths | Came back inside | Range width, bps |")
        add("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for label, key in (("High volatility", "high_volatility"), ("Low volatility", "low_volatility"), ("All days", "all_days"),
                           ("Upward only", "upward_breakouts"), ("Downward only", "downward_breakouts")):
            row = breakout[key]
            if not row.get("breakouts"):
                add(f"| {label} | {row.get('days_examined', 0)} | 0 | - | - | - | - | - |")
                continue
            add(f"| {label} | {row['days_examined']} | {row['breakouts']} | {_cell(row['follow_through_bps'])} | "
                f"{_cell(row['follow_through_after_costs_bps'])} | {_cell(row['follow_through_in_range_widths'], 2)} | "
                f"{_share(row['share_that_came_back_inside_the_range'])} | {row['average_range_width_bps']} |")
        gap = breakout["high_minus_low"]
        add("")
        add("| High minus low | Difference | 95% interval | t | p |")
        add("| --- | --- | --- | --- | --- |")
        for label, key in (("Follow-through, bps", "follow_through_bps"), ("Follow-through, range widths", "follow_through_in_range_widths"),
                           ("Share that came back inside", "came_back_inside")):
            test = gap.get(key) or {}
            if test.get("difference") is None:
                add(f"| {label} | - | - | - | - |")
            else:
                add(f"| {label} | {test['difference']:+.3g} | {test['ci_low']:+.3g} to {test['ci_high']:+.3g} | {test['t']:.2f} | {test['p']:.3f} |")
    session = result.results.get("session")
    if session:
        add("")
        add("### Parts of the trading day")
        add("")
        add(f"Non-overlapping segments: {session['segments']}.")
        add("")
        add("| Segment | Net move, bps | Range, bps | Move per bar, bps | Share of day's movement | Share of day's volume |")
        add("| --- | --- | --- | --- | --- | --- |")
        for name in ("asia", "london", "overlap", "new_york"):
            row = session[name]
            add(f"| {name.replace('_', ' ')} | {_cell(row['net_move_bps'])} | {row['average_range_bps']} | {row['average_move_per_bar_bps']} | "
                f"{_share(row['share_of_daily_price_movement'])} | {_share(row['share_of_daily_volume'])} |")
    momentum = result.results.get("momentum")
    if momentum:
        add("")
        add("### Does a move continue?")
        add("")
        add("| From one period into the next | Pairs | Correlation | t | Reading |")
        add("| --- | --- | --- | --- | --- |")
        for name, test in momentum.items():
            add(f"| {name.replace('_', ' ')} | {test['n']:,} | {test['correlation'] if test['correlation'] is not None else '-'} | "
                f"{test['t'] if test['t'] is not None else '-'} | {test['reading']} |")
    volatility = result.results.get("volatility")
    if volatility:
        add("")
        add("### Volatility")
        add("")
        hours = volatility["average_move_per_bar_bps_by_london_hour"]
        add(f"Average annualised volatility {volatility['average_annualised_volatility']:.1%}; daily range of readings "
            f"{volatility['lowest_and_highest_day'][0]:.1%} to {volatility['lowest_and_highest_day'][1]:.1%}. "
            f"Next-day correlation {volatility['clustering']['next_day']['correlation']}, five days on {volatility['clustering']['five_days_on']['correlation']}.")
        add("")
        add("| London hour | " + " | ".join(f"{h:02d}" for h in hours) + " |")
        add("| --- | " + " | ".join("---" for _ in hours) + " |")
        add("| Move per bar, bps | " + " | ".join(f"{v:.1f}" for v in hours.values()) + " |")
    regime = result.results.get("regime")
    if regime and "regime_now" in regime:
        add("")
        add("### Regime changes")
        add("")
        add(f"Volatility regime now: {regime['regime_now']} ({regime['days_in_current_regime']} days). {regime['regime_changes']} changes in the period; "
            f"average spell " + ", ".join(f"{name} {days:.0f} days" for name, days in regime["average_spell_days"].items()) + ". Recent changes: "
            + ", ".join(f"{c['date']} to {c['to']}" for c in regime["recent_changes"]) + ".")
    trend = result.results.get("trend")
    if trend:
        add("")
        add("### Trend")
        add("")
        add(f"Total move {trend['total_return']:+.1%}; above the 50-day average on {_share(trend['share_of_days_above_50d_average'])} of days; "
            f"20-day trend efficiency {trend['trend_efficiency_20d']}; longest run of same-direction days {trend['longest_run_of_same_direction_days']}.")
    add("")

    add("## 4. Hypotheses to test")
    add("")
    lines.extend(f"- {item}" for item in findings.hypotheses_to_test)
    add("")
    add("## 5. Reasons for caution")
    add("")
    lines.extend(f"- {item}" for item in findings.cautions)
    add("")
    add("---")
    add("")
    add("| Step | Done by |")
    add("| --- | --- |")
    add(f"| Data cleaning and validation | pipeline ({entry['source']}) |")
    for role, source in result.credits.items():
        add(f"| {role} | {source} |")
    add("")
    add("Tasks in the lead's plan:")
    add("")
    lines.extend(f"{n}. {task}" for n, task in enumerate(plan.tasks, 1))
    add("")
    return "\n".join(lines)


def save_study_report(result: StudyResult, directory: Path | None = None) -> Path:
    directory = directory or (home() / "reports")
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    path = directory / f"study-{result.symbol}-{result.timeframe}-{stamp}.md"
    path.write_text(render_study_report(result))
    result.report_path = path
    return path
