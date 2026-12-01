"""From a trading idea to a backtest-ready strategy, in six stages.

    01 Trading hypothesis          the idea, stated as given
    02 Formal strategy rules       Strategy Researcher writes a precise RuleSpec
    03 Entry / exit / risk         the rules are checked against the desk's risk limits
    04 Python implementation       Coding Agent compiles the rules to a standalone module
    05 Code review and tests       the code is read, run and checked; the logic is reviewed
    06 Backtest-ready strategy     stored with its code, review and assumptions

A strategy that fails any stage is recorded as rejected with the reason. Nothing
here measures profit: that is the backtest's job, and it only runs on what
passes.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from pydantic import ValidationError

from . import agents as roles
from .config import Settings, home
from .dataset import build_dataset
from .families import formalize_by_rules
from .llm import LLMError, StructuredLLM, to_api_schema
from .pipeline import load_validated
from .review import ReviewReport, check_risk_conditions, review_code, check_strategy
from .rule_engine import render_rules
from .rulespec import RuleSpec, describe_rules
from .store import BarStore, Catalog

_SCHEMA = """
CREATE TABLE IF NOT EXISTS rule_strategies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL, symbol TEXT NOT NULL, timeframe TEXT NOT NULL, family TEXT NOT NULL,
    name TEXT NOT NULL, hypothesis TEXT NOT NULL, spec_hash TEXT NOT NULL UNIQUE, spec_json TEXT NOT NULL,
    status TEXT NOT NULL, review_json TEXT NOT NULL, assumptions_json TEXT NOT NULL, code_path TEXT
);
CREATE TABLE IF NOT EXISTS lessons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL, symbol TEXT NOT NULL, timeframe TEXT NOT NULL, root_id INTEGER NOT NULL,
    strategy_id INTEGER NOT NULL, parent_id INTEGER NOT NULL, area TEXT NOT NULL,
    discovery TEXT NOT NULL, hypothesis TEXT NOT NULL, outcome TEXT NOT NULL, detail_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS holdout_looks (
    root_id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL, strategy_id INTEGER NOT NULL, passed INTEGER NOT NULL, result_json TEXT NOT NULL
);
"""


class StrategyBook:
    """Every formal strategy written, with its review. Same database as the rest of the system."""

    def __init__(self, path: str | Path) -> None:
        self.db = sqlite3.connect(str(path))
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA)
        columns = {row["name"] for row in self.db.execute("PRAGMA table_info(rule_strategies)")}
        for column, kind in (("evaluation_json", "TEXT"), ("parent_id", "INTEGER"), ("root_id", "INTEGER"), ("origin_json", "TEXT")):
            if column not in columns:                           # added by later stages; older databases gain them here
                self.db.execute(f"ALTER TABLE rule_strategies ADD COLUMN {column} {kind}")
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def set_status(self, strategy_id: int, status: str, evaluation: dict | None = None) -> None:
        """Record where a strategy stands after backtesting, with the evidence."""
        self.db.execute("UPDATE rule_strategies SET status = ?, evaluation_json = ? WHERE id = ?",
                        (status, json.dumps(evaluation) if evaluation is not None else None, strategy_id))
        self.db.commit()

    def save(self, spec: RuleSpec, hypothesis: str, status: str, review: ReviewReport, assumptions: list[str]) -> int:
        existing = self.db.execute("SELECT id FROM rule_strategies WHERE spec_hash = ?", (spec.spec_hash(),)).fetchone()
        values = (datetime.now(timezone.utc).isoformat(timespec="seconds"), spec.symbol, spec.timeframe, spec.family, spec.name,
                  hypothesis, spec.model_dump_json(), status, json.dumps(review.to_dict()), json.dumps(assumptions))
        if existing:
            self.db.execute("UPDATE rule_strategies SET created_at = ?, symbol = ?, timeframe = ?, family = ?, name = ?, hypothesis = ?,"
                            " spec_json = ?, status = ?, review_json = ?, assumptions_json = ? WHERE id = ?", (*values, existing["id"]))
            strategy_id = int(existing["id"])
        else:
            cursor = self.db.execute("INSERT INTO rule_strategies (created_at, symbol, timeframe, family, name, hypothesis, spec_json, status,"
                                     " review_json, assumptions_json, spec_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (*values, spec.spec_hash()))
            strategy_id = int(cursor.lastrowid)
        self.db.commit()
        return strategy_id

    # ---- lineage: which strategy a version was derived from, and why ----

    def set_lineage(self, strategy_id: int, parent_id: int, root_id: int, origin: dict) -> None:
        self.db.execute("UPDATE rule_strategies SET parent_id = ?, root_id = ?, origin_json = ? WHERE id = ?",
                        (parent_id, root_id, json.dumps(origin), strategy_id))
        self.db.commit()

    def root_of(self, strategy_id: int) -> int:
        row = self.get(strategy_id)
        return int(row["root_id"] or row["id"])

    def lineage(self, root_id: int) -> list[dict]:
        """The original strategy and every version derived from it, oldest first."""
        rows = self.db.execute("SELECT * FROM rule_strategies WHERE id = ? OR root_id = ? ORDER BY id", (root_id, root_id)).fetchall()
        return [self._row(r) for r in rows]

    def find(self, spec_hash: str) -> dict | None:
        row = self.db.execute("SELECT * FROM rule_strategies WHERE spec_hash = ?", (spec_hash,)).fetchone()
        return self._row(row) if row else None

    def evaluated_ids(self, symbol: str, timeframe: str) -> set[int]:
        """Every strategy ever backtested on this market: the count the luck hurdle is based on."""
        rows = self.db.execute("SELECT id FROM rule_strategies WHERE symbol = ? AND timeframe = ? AND evaluation_json IS NOT NULL", (symbol, timeframe))
        return {int(r["id"]) for r in rows}

    # ---- lessons: what each change taught ----

    def add_lesson(self, symbol: str, timeframe: str, root_id: int, strategy_id: int, parent_id: int, area: str,
                   discovery: str, hypothesis: str, outcome: str, detail: dict) -> None:
        self.db.execute("INSERT INTO lessons (created_at, symbol, timeframe, root_id, strategy_id, parent_id, area, discovery, hypothesis, outcome, detail_json)"
                        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (datetime.now(timezone.utc).isoformat(timespec="seconds"), symbol, timeframe, root_id, strategy_id, parent_id, area,
                         discovery, hypothesis, outcome, json.dumps(detail)))
        self.db.commit()

    def lessons(self, symbol: str | None = None, timeframe: str | None = None, root_id: int | None = None) -> list[dict]:
        query, args = "SELECT * FROM lessons WHERE 1 = 1", []
        for column, value in (("symbol", symbol), ("timeframe", timeframe), ("root_id", root_id)):
            if value is not None:
                query, args = query + f" AND {column} = ?", args + [value]
        out = []
        for row in self.db.execute(query + " ORDER BY id", args):
            item = dict(row)
            item["detail"] = json.loads(item.pop("detail_json"))
            out.append(item)
        return out

    # ---- unseen data: one look per lineage ----

    def holdout_look(self, root_id: int) -> dict | None:
        row = self.db.execute("SELECT * FROM holdout_looks WHERE root_id = ?", (root_id,)).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["result"] = json.loads(item.pop("result_json"))
        item["passed"] = bool(item["passed"])
        return item

    def record_holdout_look(self, root_id: int, strategy_id: int, passed: bool, result: dict) -> None:
        self.db.execute("INSERT INTO holdout_looks (root_id, created_at, strategy_id, passed, result_json) VALUES (?, ?, ?, ?, ?)",
                        (root_id, datetime.now(timezone.utc).isoformat(timespec="seconds"), strategy_id, int(passed), json.dumps(result)))
        self.db.commit()

    def set_code_path(self, strategy_id: int, path: str) -> None:
        self.db.execute("UPDATE rule_strategies SET code_path = ? WHERE id = ?", (path, strategy_id))
        self.db.commit()

    @staticmethod
    def _row(row: sqlite3.Row) -> dict:
        item = dict(row)
        item["spec"] = RuleSpec.model_validate_json(item.pop("spec_json"))
        item["review"] = json.loads(item.pop("review_json"))
        item["assumptions"] = json.loads(item.pop("assumptions_json"))
        evaluation = item.pop("evaluation_json", None)
        item["evaluation"] = json.loads(evaluation) if evaluation else None
        origin = item.pop("origin_json", None)
        item["origin"] = json.loads(origin) if origin else None
        return item

    def get(self, strategy_id: int) -> dict:
        row = self.db.execute("SELECT * FROM rule_strategies WHERE id = ?", (strategy_id,)).fetchone()
        if row is None:
            raise KeyError(f"no strategy with id {strategy_id}")
        return self._row(row)

    def all(self, status: str | None = None) -> list[dict]:
        rows = self.db.execute("SELECT * FROM rule_strategies ORDER BY id").fetchall()
        return [item for item in map(self._row, rows) if status is None or item["status"] == status]


@dataclass
class Developed:
    spec: RuleSpec
    source: str
    review: ReviewReport
    status: str
    strategy_id: int | None = None
    code_path: Path | None = None


@dataclass
class DevelopResult:
    hypothesis: str
    symbol: str
    timeframe: str
    assumptions: list[str]
    strategies: list[Developed]
    dataset: dict
    invalid: list[str] = field(default_factory=list)
    credits: dict[str, str] = field(default_factory=dict)
    report_path: Path | None = None

    def ready(self) -> list[Developed]:
        return [s for s in self.strategies if s.status == "backtest_ready"]


STATUS_LABELS = {"backtest_ready": "backtest-ready", "rejected": "REJECTED", "candidate": "candidate", "no_edge": "no edge found",
                 "validated": "validated out-of-sample", "failed_out_of_sample": "failed out-of-sample", "degraded": "degraded in deployment"}


def strategies_dir() -> Path:
    path = home() / "strategies"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48] or "strategy"


def _formalize(hypothesis: str, symbol: str, timeframe: str, family: str | None, llm: StructuredLLM | None,
               log: Callable[[str], None], limits=None) -> tuple[list[RuleSpec], list[str], list[str], str]:
    """Stage 2. Returns the specs, the assumptions, any proposals discarded as invalid, and who wrote them."""
    by_rules = lambda: (*formalize_by_rules(hypothesis, symbol, timeframe, family), [], "rules")
    if llm is None:
        return by_rules()
    payload = {"hypothesis": hypothesis, "symbol": symbol, "timeframe": timeframe, "family": family or "choose the family the hypothesis implies"}
    if limits is not None:                                    # without these the model picks sizes the risk check then rejects
        payload["risk_limits"] = {"max_risk_per_trade": limits.max_risk_per_trade, "max_leverage": limits.max_leverage,
                                  "max_trades_per_day": limits.max_trades_per_day}
    try:
        answer = llm.ask_json(roles.FORMALIZER.system, json.dumps(payload, indent=1), to_api_schema(roles.Formalization), label="strategy researcher")
    except LLMError as error:
        log(f"  Strategy Researcher: model call failed ({error}); using the rule-based version")
        specs, assumptions, invalid, _ = by_rules()
        return specs, assumptions, invalid, "rules (model call failed)"
    specs, invalid = [], []
    for raw in answer.get("strategies", []) if isinstance(answer.get("strategies"), list) else []:
        try:
            if isinstance(raw, dict):
                raw = {**raw, "symbol": symbol, "timeframe": timeframe}      # the desk decides these, not the model
            specs.append(RuleSpec.model_validate(raw))
        except ValidationError as error:
            name = raw.get("name", "?") if isinstance(raw, dict) else "?"
            invalid.append(f"{name}: {error.errors()[0]['msg']}")
    if not specs:
        log("  Strategy Researcher: the model returned no valid rules; using the rule-based version")
        specs, assumptions, _, _ = by_rules()
        return specs, assumptions, invalid, "rules (model output invalid)"
    assumptions = [str(a) for a in answer.get("assumptions", []) if isinstance(a, str)]
    return specs, assumptions, invalid, llm.model


def develop(hypothesis: str, symbol: str, timeframe: str, store: BarStore, catalog: Catalog, book: StrategyBook,
            settings: Settings, llm: StructuredLLM | None = None, family: str | None = None,
            log: Callable[[str], None] = print) -> DevelopResult:
    symbol = symbol.upper()
    limits = settings.rule_limits
    credits: dict[str, str] = {}

    log("01 Trading hypothesis")
    log(f"   {hypothesis}")
    bars, entry = load_validated(symbol, store, catalog)                 # bad data stops here
    train, holdout = build_dataset(bars, symbol, timeframe).split(settings.validation.holdout_fraction)
    described = {**train.describe(), "holdout_days": holdout.trading_days(), "source": entry["source"], "quality": entry["verdict"]}
    log(f"   data: {symbol} {timeframe}, {described['days']} training days to {described['last_day']} (quality {entry['verdict'].upper()}); {described['holdout_days']} days held back")

    log("02 Formal strategy rules")
    specs, assumptions, invalid, credits["Strategy Researcher"] = _formalize(hypothesis, symbol, timeframe, family, llm, log, limits)
    for problem in invalid:
        log(f"   discarded invalid rules: {problem}")
    for assumption in assumptions:
        log(f"   assumed: {assumption}")

    strategies: list[Developed] = []
    for spec in specs:
        log(f"\n   {spec.name}")
        for line in describe_rules(spec):
            log(f"     {line}")
        review = ReviewReport()

        log("03 Entry, exit and risk conditions")
        review.risk = check_risk_conditions(spec, limits)
        for check in review.risk:
            log(f"   {check.status.upper():<4} {check.name}: {check.detail}")

        log("04 Python implementation")
        source = render_rules(spec)
        log(f"   compiled to {len(source.splitlines())} lines of standalone Python")

        log("05 Code review and tests")
        review.code = review_code(source)
        review.behaviour, trades = check_strategy(spec, source, train.bars, limits)
        review.trades = int(len(trades))
        review.exit_reasons = {k: int(v) for k, v in trades["exit_reason"].value_counts().items()} if len(trades) else {}
        logic, review.logic_by = roles.CODE_REVIEWER.run(
            llm,
            {"hypothesis": hypothesis, "assumptions": assumptions, "rules": describe_rules(spec), "spec": spec.canonical(),
             "automated_checks": [{"name": c.name, "status": c.status, "detail": c.detail} for c in review.all_checks()]},
            lambda: roles.logic_review_by_rules(hypothesis, spec, assumptions), log,
        )
        review.logic_faithful, review.logic_issues, review.logic_notes = logic.faithful, list(logic.issues), logic.notes
        problems = [c for c in [*review.code, *review.behaviour] if c.status != "pass"]
        passed = len(review.code) + len(review.behaviour) - len(problems)
        log(f"   {passed} checks passed" + (f", {len(problems)} did not:" if problems else f"; {review.trades} trades in the review run"))
        for check in problems:
            log(f"   {check.status.upper():<4} {check.name}: {check.detail}")
        log(f"   logic review ({review.logic_by}): {'faithful to the hypothesis' if logic.faithful else 'NOT faithful'}. {logic.notes}")
        for issue in logic.issues:
            log(f"     - {issue}")

        status = review.verdict
        strategy_id = book.save(spec, hypothesis, status, review, assumptions)
        developed = Developed(spec, source, review, status, strategy_id)
        if status == "backtest_ready":
            developed.code_path = strategies_dir() / f"{strategy_id:04d}-{_slug(spec.name)}.py"
            developed.code_path.write_text(source)
            book.set_code_path(strategy_id, str(developed.code_path))
            log(f"06 Backtest-ready strategy #{strategy_id}: {developed.code_path}")
        else:
            log(f"06 REJECTED #{strategy_id}: " + "; ".join(review.failures()))
        strategies.append(developed)

    credits["Coding Agent"] = "rules-to-Python compiler"
    credits["Tests"] = "automated checks on the training data"
    credits["Code Reviewer"] = strategies[0].review.logic_by if strategies else "not run"
    return DevelopResult(hypothesis, symbol, timeframe, assumptions, strategies, described, invalid, credits)


# ---- the write-up ----------------------------------------------------------------

def strategy_card(spec: RuleSpec, status: str, review: dict, assumptions: list[str], strategy_id: int | None, code_path) -> list[str]:
    lines = [f"## #{strategy_id} {spec.name}: {STATUS_LABELS.get(status, status)}", "",
             f"Family: {spec.family.replace('_', ' ')}. Hypothesis: {spec.hypothesis}", "", "### Formal rules", ""]
    lines += [f"- {line}" for line in describe_rules(spec)]
    lines += ["", "```json", json.dumps(spec.canonical(), indent=1), "```", ""]
    failures = [f"{c['name']}: {c['detail']}" for group in ("risk", "code", "behaviour") for c in review[group] if c["status"] == "fail"]
    if not review["logic_faithful"]:
        failures += [f"logic review: {issue}" for issue in review["logic_issues"]]
    if failures:
        lines += ["**Why it was rejected:**", ""] + [f"- {item}" for item in failures] + [""]
    for title, group in (("Entry, exit and risk conditions", "risk"), ("Code review", "code"), ("Tests on the training data", "behaviour")):
        lines += [f"### {title}", "", "| Check | Result | Evidence |", "| --- | --- | --- |"]
        lines += [f"| {c['name'].replace('_', ' ')} | {c['status']} | {c['detail']} |" for c in review[group]]
        lines.append("")
    reasons = ", ".join(f"{count} by {reason.replace('_', ' ')}" for reason, count in review["exit_reasons"].items())
    lines += [f"The review run took {review['trades']} trades" + (f", closed {reasons}." if reasons else "."),
              "Results are deliberately not shown: whether it makes money is the backtest's question.", "",
              f"### Logic review ({review['logic_by']})", "",
              ("Faithful to the hypothesis. " if review["logic_faithful"] else "**Not faithful to the hypothesis.** ") + review["logic_notes"], ""]
    lines += [f"- {issue}" for issue in review["logic_issues"]]
    if code_path:
        lines += ["", f"Code: `{code_path}`"]
    return lines + [""]


def render_develop_report(result: DevelopResult) -> str:
    ready = result.ready()
    lines = [f"# From hypothesis to strategy: {result.hypothesis}", "",
             f"{result.symbol} · {result.timeframe} bars · {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · "
             f"tested on {result.dataset['days']} training days to {result.dataset['last_day']} ({result.dataset['source']} data, quality "
             f"{result.dataset['quality']}); {result.dataset['holdout_days']} later days untouched", "",
             f"**Result:** {len(ready)} of {len(result.strategies)} strategies are backtest-ready.", "",
             "> These are precise rules that have been checked for errors. They have not been backtested, and nothing here says they make money.", "",
             "## Assumptions made in formalising the hypothesis", ""]
    lines += [f"- {item}" for item in result.assumptions] or ["None: the hypothesis specified everything."]
    if result.invalid:
        lines += ["", "Discarded because they were not valid rules:", ""] + [f"- {item}" for item in result.invalid]
    lines.append("")
    for developed in result.strategies:
        lines += strategy_card(developed.spec, developed.status, developed.review.to_dict(), result.assumptions, developed.strategy_id, developed.code_path)
    if ready:
        first = ready[0]
        lines += [f"## Python implementation of #{first.strategy_id}", "",
                  "Compiled from the formal rules. The indicator and trade-logic functions are a verbatim copy of the ones the research system runs.", "",
                  "```python", first.source.rstrip(), "```", ""]
    lines += ["---", "", "| Stage | Done by |", "| --- | --- |"]
    lines += [f"| {role} | {source} |" for role, source in result.credits.items()]
    return "\n".join(lines) + "\n"


def save_develop_report(result: DevelopResult, directory: Path | None = None) -> Path:
    directory = directory or (home() / "reports")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"develop-{result.symbol}-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}.md"
    path.write_text(render_develop_report(result))
    result.report_path = path
    return path
