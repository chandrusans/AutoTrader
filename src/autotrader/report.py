"""The consolidated research report: one Markdown document per run.

Six sections, in the order a reader needs them: findings, strategy
specifications, Python code, backtest results, weaknesses, next experiments.

The report is for the person running the desk, so it shows holdout numbers.
The agents never read it; they get ``Registry.agent_view`` instead.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings, home
from .desk import DeskResult
from .spec import describe_spec, style_of


def _pct(value) -> str:
    return "-" if value is None else f"{value:.1%}"


def _num(value) -> str:
    return "-" if value is None else f"{value:.2f}"


def _outcome(item: dict) -> str:
    if item["status"] != "rejected":
        return "passed every gate"
    gate = item["failed_gate"]
    if gate == "holdout_family":
        return "family closed by the holdout"
    return "failed the holdout" if gate and gate.startswith("holdout") else f"failed '{gate}'"


def _compact_json(payload: dict) -> str:
    """Indented JSON with each operand kept on one line."""
    text = json.dumps(payload, indent=2)
    return re.sub(r'\{\s*"name": ("[a-z_]+"),\s*"window": (\d+),\s*"value": (-?[\d.e+-]+)\s*\}', r'{"name": \1, "window": \2, "value": \3}', text)


def _bullets(items: list[str], empty: str = "None.") -> list[str]:
    return [f"- {item}" for item in items] if items else [empty]


def render_report(result: DeskResult, settings: Settings, dataset: dict) -> str:
    plan, market, quant, risk, review = result.plan, result.market, result.quant, result.risk, result.review
    experiments, candidates = result.experiments, result.candidates
    train = experiments[0]["train"] if experiments else {}
    lines: list[str] = []
    add = lines.append

    add(f"# Research report: {result.objective}")
    add("")
    add(f"Run {result.run_id} · {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · "
        f"{dataset['provider']} data, {len(dataset['symbols'])} symbols · training period "
        f"{train.get('first_date', '?')} to {train.get('last_date', '?')}, the rest held out")
    add("")
    add(f"**What was researched:** {plan.interpretation}")
    if plan.unsupported:
        add("")
        add("**Asked for but not supported in this run:**")
        lines.extend(_bullets(plan.unsupported))
    add("")
    add("> Research output, not financial advice. Passing these tests does not mean a strategy will make money.")
    add("")

    add("## 1. Research findings")
    add("")
    lines.extend(_bullets(review.findings))
    add("")
    add(f"**Recommendation:** {review.recommendation}")
    add("")
    add("### Market conditions (Market Analyst)")
    add("")
    add(market.summary)
    add("")
    add(f"Current regime: {market.regime}.")
    if market.opportunities:
        add("")
        add("Suitable conditions:")
        lines.extend(_bullets(market.opportunities))
    if market.cautions:
        add("")
        add("Reasons for care:")
        lines.extend(_bullets(market.cautions))
    add("")
    add("### What the numbers support (Quant Analyst)")
    add("")
    add(quant.summary)
    add("")
    lines.extend(_bullets(quant.findings, ""))
    add("")

    add("## 2. Strategy specifications")
    add("")
    add(f"{len(experiments)} strategies were tested this run. Sharpe, return and drawdown are in-sample.")
    add("")
    add("| # | Strategy | Style | Outcome | Sharpe | Annual return | Max drawdown |")
    add("| --- | --- | --- | --- | --- | --- | --- |")
    for item in experiments:
        t = item["train"]
        add(f"| {item['id']} | {item['name']} | {style_of(item['spec']).replace('_', ' ')} | {_outcome(item)} | "
            f"{_num(t.get('sharpe'))} | {_pct(t.get('cagr'))} | {_pct(t.get('max_drawdown'))} |")
    add("")
    label = "Candidates" if any(c["status"] != "rejected" for c in candidates) else "Closest misses (none passed)"
    add(f"### {label}")
    for item in candidates:
        spec = item["spec"]
        add("")
        add(f"**#{item['id']} {item['name']}** ({_outcome(item)})")
        add("")
        add(f"- Hypothesis: {spec.hypothesis}")
        add(f"- Rules: {describe_spec(spec)}")
        add("")
        add("```json")
        add(_compact_json(spec.model_dump(mode="json", exclude={"name", "hypothesis"})))
        add("```")
    add("")

    add("## 3. Python code")
    add("")
    add("Compiled from the specifications above by the Coding Agent. The code is a direct translation of each spec "
        "(the test suite checks it produces the same portfolios as the engine); it is for reading and porting, and "
        "the desk itself runs the spec.")
    shown = candidates[:2]
    for item in shown:
        add("")
        add(f"### #{item['id']} {item['name']}")
        add("")
        add("```python")
        add(result.code[item["id"]].rstrip())
        add("```")
    if len(candidates) > len(shown):
        others = ", ".join(f"`autotrader code {c['id']}`" for c in candidates[len(shown):])
        add("")
        add(f"Code for the other candidates: {others}.")
    add("")

    add("## 4. Backtest results")
    add("")
    add("Holdout columns are data the research agents never saw. The benchmark is buying and holding "
        f"{settings.benchmark}.")
    add("")
    add("| # | Strategy | Sharpe in-sample | Sharpe holdout | Benchmark Sharpe holdout | Return holdout | Benchmark return holdout | Max drawdown holdout |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for item in candidates:
        t, h = item["train"], item["holdout"] or {}
        add(f"| {item['id']} | {item['name']} | {_num(t.get('sharpe'))} | {_num(h.get('sharpe'))} | {_num(h.get('benchmark_sharpe'))} | "
            f"{_pct(h.get('cagr'))} | {_pct(h.get('benchmark_cagr'))} | {_pct(h.get('max_drawdown'))} |")
    if candidates and not any(c["holdout"] for c in candidates):
        add("")
        add("No holdout results: the holdout is only run after every in-sample gate passes.")
    stats = result.quant_stats
    add("")
    add(f"In-sample benchmark: Sharpe {_num(train.get('benchmark_sharpe'))}, annual return {_pct(train.get('benchmark_cagr'))}, "
        f"max drawdown {_pct(train.get('benchmark_max_drawdown'))}.")
    if stats.get("rejections_by_gate"):
        add("")
        add("Rejections by gate: " + ", ".join(f"{gate} {count}" for gate, count in sorted(stats["rejections_by_gate"].items())) + ".")
    add(f"Holdout looks used on this dataset so far: {result.summary.get('holdout_looks_total', '?')}.")
    for item in candidates[:2]:
        add("")
        add(f"### Gates for #{item['id']} {item['name']}")
        add("")
        add("| Gate | Result | Value | Needed | What it measures |")
        add("| --- | --- | --- | --- | --- |")
        for gate in item["gates"]:
            add(f"| {gate['name']} | {'pass' if gate['passed'] else 'FAIL'} | {gate['value']:.3f} | {gate['threshold']:.3f} | {gate['detail']} |")
    add("")

    add("## 5. Weaknesses")
    add("")
    add(risk.summary)
    by_id = {c["id"]: c for c in candidates}
    for strategy in risk.strategies:
        item = by_id.get(strategy.experiment_id)
        add("")
        add(f"### #{strategy.experiment_id} {strategy.name}: {strategy.rating} risk")
        add("")
        lines.extend(_bullets(strategy.weaknesses))
        holdout = item["holdout"] if item else None
        if holdout:
            notes = []
            in_sample, out = item["train"].get("sharpe") or 0.0, holdout.get("sharpe") or 0.0
            if in_sample > 0 and out < 0.7 * in_sample:
                notes.append(f"Sharpe fell from {in_sample:.2f} in-sample to {out:.2f} in the holdout")
            if holdout.get("benchmark_sharpe") is not None and out < holdout["benchmark_sharpe"]:
                notes.append(f"trailed buy-and-hold in the holdout (Sharpe {out:.2f} versus {holdout['benchmark_sharpe']:.2f}, "
                             f"return {_pct(holdout.get('cagr'))} versus {_pct(holdout.get('benchmark_cagr'))})")
            for note in notes:
                add(f"- Holdout, visible to you only: {note}")
    if quant.statistical_cautions:
        add("")
        add("### Statistical cautions (Quant Analyst)")
        add("")
        lines.extend(_bullets(quant.statistical_cautions))
    add("")

    add("## 6. Next experiments")
    add("")
    lines.extend(_bullets(review.next_experiments, "None proposed."))
    add("")
    add("These are stored and given to the lead orchestrator when it plans the next run.")
    add("")

    add("---")
    add("")
    add("### Who did what")
    add("")
    add("| Role | Done by |")
    add("| --- | --- |")
    for role, source in result.credits.items():
        add(f"| {role} | {source} |")
    if result.usage:
        total_in = sum(u["input_tokens"] or 0 for u in result.usage)
        total_out = sum(u["output_tokens"] or 0 for u in result.usage)
        add("")
        add(f"Model usage: {len(result.usage)} calls, {total_in:,} input tokens, {total_out:,} output tokens.")
    add("")
    add("Tasks in the lead's plan:")
    add("")
    lines.extend(f"{n}. {task}" for n, task in enumerate(plan.tasks, 1))
    add("")
    return "\n".join(lines)


def save_report(result: DeskResult, settings: Settings, dataset: dict, directory: Path | None = None) -> Path:
    directory = directory or (home() / "reports")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"run-{result.run_id:04d}.md"
    path.write_text(render_report(result, settings, dataset))
    result.report_path = path
    return path
