"""The research desk: coding agent, analysis tools, agents, pipeline and report."""

import ast
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from autotrader import agents as roles
from autotrader.analysis import drawdown_episodes, market_brief, quant_review, risk_review
from autotrader.claude_proposer import ClaudeProposer
from autotrader.cli import main
from autotrader.codegen import render_python
from autotrader.desk import ResearchDesk
from autotrader.llm import LLMError, StructuredLLM
from autotrader.proposers import TEMPLATE_STYLES, BaselineProposer, mutate
from autotrader.report import render_report, save_report
from autotrader.signals import target_weights
from autotrader.spec import StrategySpec, style_of
from autotrader.validation import evaluate, split_point
from tests.conftest import make_spec
from tests.test_research import FakeStream

DATASET = "synthetic-test"
INFO = {"provider": "synthetic", "symbols": ["SPY", "S01"], "start": "2012-01-01"}

ODD = {
    "name": "Odd shapes", "hypothesis": "Exercise every operator and indicator at once.",
    "entry": [{"left": {"name": "ema", "window": 20}, "op": "crosses_above", "right": {"name": "sma", "window": 50}},
              {"left": {"name": "atr_pct", "window": 14}, "op": "<", "right": {"name": "const", "value": 0.05}}],
    "exit": [{"left": {"name": "zscore", "window": 20}, "op": "crosses_below", "right": {"name": "const", "value": -1.0}},
             {"left": {"name": "const", "value": 1.0}, "op": "<", "right": {"name": "const", "value": 0.5}},
             {"left": {"name": "rsi", "window": 5}, "op": "crosses_above", "right": {"name": "const", "value": 80}}],
    "ranking": {"by": {"name": "atr_pct", "window": 14}, "descending": False},
    "regime_filter": {"left": {"name": "volatility", "window": 20}, "op": "<", "right": {"name": "const", "value": 0.3}},
    "rebalance": "weekly", "max_positions": 3, "stop_loss_pct": 0.1, "max_holding_days": 40,
}


def run_generated(spec, data):
    namespace = {}
    exec(compile(render_python(spec), "<generated>", "exec"), namespace)
    return namespace["target_weights"](data.open, data.high, data.low, data.close, data.volume, benchmark="SPY")


# ---- Coding Agent -------------------------------------------------------

def test_generated_code_matches_the_engine_for_every_template(data):
    rng = np.random.default_rng(0)
    specs = [StrategySpec.model_validate(ODD)]
    for template in TEMPLATE_STYLES.values():
        for _ in range(3):
            spec = StrategySpec.model_validate(template(rng))
            specs += [spec, mutate(spec, rng)]
    nonzero = 0
    for spec in specs:
        expected = target_weights(spec, data, "SPY")
        pd.testing.assert_frame_equal(run_generated(spec, data), expected)
        nonzero += expected.to_numpy().sum() > 0
    assert nonzero >= len(specs) - 4          # the comparison is not vacuous


def test_generated_code_is_a_plain_module_with_one_entry_point(spec):
    tree = ast.parse(render_python(spec))
    functions = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    assert functions[-1] == "target_weights" and all(name.startswith("_") for name in functions[:-1])
    imported = {alias.name for node in tree.body if isinstance(node, ast.Import) for alias in node.names}
    assert imported == {"numpy", "pandas"}


def test_free_text_cannot_inject_code():
    hostile = make_spec(name="x\nimport os", hypothesis='Looks fine.\n"""\nimport os; os.system("echo owned")\n#  __import__("os")')
    source = render_python(hostile)
    tree = ast.parse(source)
    imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert imported == {"numpy", "pandas"}
    calls = {node.func.attr for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
    assert "system" not in calls
    assert all(line.startswith("#") for line in source.split("\n") if "os.system" in line)


def test_styles_are_recognised():
    rng = np.random.default_rng(1)
    for style, template in TEMPLATE_STYLES.items():
        assert style_of(StrategySpec.model_validate(template(rng))) == style


# ---- analysis tools -----------------------------------------------------

def test_market_brief_describes_only_the_data_it_is_given(data, settings):
    train = data.window(end=split_point(data, settings.validation.holdout_fraction))
    brief = market_brief(train, "SPY")
    assert brief["as_of"] == str(train.dates[-1].date()) and brief["as_of"] < str(data.dates[-1].date())
    assert len(brief["assets"]) == len(data.symbols)
    assert 0 <= brief["benchmark"]["share_of_days_in_uptrend"] <= 1
    assert brief["benchmark"]["regime_now"] in {"uptrend", "downtrend"}
    json.dumps(brief)                                   # everything is plain JSON


def test_drawdown_episodes_on_a_known_path():
    index = pd.bdate_range("2024-01-01", periods=8)
    returns = pd.Series([0.10, -0.20, -0.10, 0.50, 0.0, -0.05, 0.0, 0.0], index=index)
    first, second = drawdown_episodes(returns)
    assert first["depth"] == pytest.approx(0.28) and first["trading_days"] == 2 and first["recovered"] == "2024-01-03"
    assert second["depth"] == pytest.approx(0.05) and second["recovered"] is None      # still under water at the end


def test_risk_review_flags_a_strategy_that_only_works_in_uptrends(data, settings):
    review = risk_review(make_spec(ranking=None, max_positions=2), data, settings)
    for key in ("drawdown_episodes", "when_benchmark_in_downtrend", "when_market_turbulent", "downside_beta", "top_holdings", "flags"):
        assert key in review
    shares = review["when_benchmark_in_uptrend"]["share_of_days"] + review["when_benchmark_in_downtrend"]["share_of_days"]
    assert shares == pytest.approx(1.0, abs=0.01)
    assert isinstance(review["flags"], list)
    json.dumps(review)


def test_quant_review_counts_survivors_as_fewer_independent_ideas(registry, data, settings):
    for n, positions in enumerate((3, 4, 5), 1):
        registry.record(evaluate(make_spec(max_positions=positions), data, settings, n), 1, DATASET, "baseline")
    stats = quant_review(registry.experiments(run_id=1), 3, data, settings)
    overlap = stats["overlap_among_passed"]
    assert stats["tested_this_run"] == 3 and stats["passed_every_gate"] == 3
    assert overlap["average_pairwise_correlation"] > 0.8 and overlap["effective_independent_strategies"] < 2
    assert stats["by_style"]["trend"]["validated"] == 3


# ---- the lead's plan ----------------------------------------------------

def test_plan_names_what_the_desk_cannot_do():
    plan = roles.plan_by_rules("Research a EURUSD 15-minute breakout strategy.", ["SPY", "QQQ"])
    assert plan.focus_styles == ["breakout"]
    assert any("15-minute" in item and "daily" in item for item in plan.unsupported)
    assert any(item.startswith("EURUSD") and "--universe EURUSD=X" in item for item in plan.unsupported)
    assert len(plan.tasks) == 6


def test_plan_accepts_a_supported_objective_without_complaint():
    plan = roles.plan_by_rules("Find momentum and trend strategies in SPY and QQQ with an RSI filter, for an ETF portfolio.", ["SPY", "QQQ"])
    assert set(plan.focus_styles) == {"momentum", "trend"} and plan.unsupported == []
    assert roles.plan_by_rules("Find robust strategies.", ["SPY"]).focus_styles == []


def test_plan_flags_shorting_leverage_and_unknown_tickers():
    plan = roles.plan_by_rules("A leveraged long/short mean reversion book in TSLA", ["SPY"])
    text = " ".join(plan.unsupported)
    assert "short selling" in text and "leverage" in text and "TSLA" in text
    assert plan.focus_styles == ["mean_reversion"]


def test_baseline_researcher_follows_the_plan_focus():
    context = {"trials_so_far": 0, "research_plan": {"focus_styles": ["breakout", "mean_reversion"]}}
    proposals = BaselineProposer(seed=2).propose("x", context, 10, {})
    assert {style_of(p) for p in proposals} <= {"breakout", "mean_reversion"}


# ---- the desk, staffed by rules -----------------------------------------

def rules_desk(registry, data, settings, **kwargs):
    return ResearchDesk(data, registry, settings, DATASET, BaselineProposer(seed=1), log=lambda _: None, **kwargs)


def test_desk_runs_every_role_and_writes_a_six_section_report(registry, data, settings, tmp_path):
    result = rules_desk(registry, data, settings).run("Research a EURUSD 15-minute breakout strategy.", 2, 3)
    assert list(result.credits) == [
        "Lead Orchestrator (plan)", "Market Analyst", "Strategy Researcher", "Backtest Agent",
        "Coding Agent", "Quant Analyst", "Risk Reviewer", "Lead Orchestrator (review)",
    ]
    assert result.experiments and {style_of(e["spec"]) for e in result.experiments} == {"breakout"}
    assert set(result.code) == {c["id"] for c in result.candidates} == {s.experiment_id for s in result.risk.strategies}
    assert result.review.findings and result.review.recommendation

    path = save_report(result, settings, INFO, tmp_path)
    text = path.read_text()
    sections = ["## 1. Research findings", "## 2. Strategy specifications", "## 3. Python code",
                "## 4. Backtest results", "## 5. Weaknesses", "## 6. Next experiments"]
    positions = [text.index(section) for section in sections]
    assert positions == sorted(positions)
    assert "not supported in this run" in text and "15-minute" in text
    assert "def target_weights(" in text and "```python" in text and "not financial advice" in text
    assert path.name == f"run-{result.run_id:04d}.md"


def test_next_experiments_reach_the_next_run(registry, data, settings, tmp_path):
    desk = rules_desk(registry, data, settings)
    first = desk.run("Find robust strategies.", 1, 4)
    assert first.review.next_experiments
    registry.add_report(first.run_id, DATASET, first.objective, str(save_report(first, settings, INFO, tmp_path)), first.review.next_experiments)

    assert registry.suggested_experiments(DATASET) == first.review.next_experiments
    assert registry.suggested_experiments("other-data") == []
    assert registry.research_context(DATASET)["next_experiments_suggested_by_last_report"] == first.review.next_experiments
    assert registry.report()["run_id"] == first.run_id and registry.report(999) is None


def test_report_says_so_when_nothing_passes(registry, noise, settings):
    result = rules_desk(registry, noise, settings).run("Find robust strategies.", 1, 4)
    assert result.summary["validated"] == [] and len(result.candidates) <= 3
    text = render_report(result, settings, INFO)
    assert "Closest misses (none passed)" in text and "Nothing is ready for approval" in text
    assert "No holdout results" in text


# ---- the desk, staffed by Claude (a scripted stand-in client) ------------

class ScriptedClient:
    """Answers each agent by the shape of JSON it asks for, and records every request."""

    def __init__(self, specs, fail_roles=()):
        self.specs, self.fail_roles, self.calls = specs, set(fail_roles), []
        self.messages = SimpleNamespace(stream=self._stream)
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _answer(self, fields, user):
        if "focus_styles" in fields:
            return "plan", {"interpretation": "Trend ideas on daily bars.", "focus_styles": ["trend"], "unsupported": [],
                            "tasks": ["Inspect data.", "Propose.", "Test."], "questions_for_market_analyst": ["Is it trending?"]}
        if "regime" in fields:
            return "market", {"summary": "A trending market.", "regime": "uptrend", "opportunities": ["Trends persist."], "cautions": []}
        if "proposals" in fields:
            return "researcher", {"analysis": "Trying two rotations.", "proposals": [s.model_dump(mode="json") for s in self.specs]}
        if "statistical_cautions" in fields:
            return "quant", {"summary": "Two tested.", "findings": ["Both similar."], "statistical_cautions": ["Small sample."]}
        if "strategies" in fields:
            first = json.loads(user)["candidates"][0]
            return "risk", {"summary": "One reviewed in depth.", "strategies": [
                {"experiment_id": first["experiment_id"], "name": first["name"], "rating": "moderate", "weaknesses": ["Depends on uptrends."]},
                {"experiment_id": 9999, "name": "Invented", "rating": "low", "weaknesses": ["Not a real candidate."]}]}
        return "review", {"findings": ["Rotations work here."], "next_experiments": ["Try a breakout entry."], "recommendation": "Review the first one."}

    def _stream(self, **params):
        fields = set(params["output_config"]["format"]["schema"]["properties"])
        role, payload = self._answer(fields, params["messages"][0]["content"])
        self.calls.append((role, params))
        text = "not json" if role in self.fail_roles else json.dumps(payload)
        return FakeStream(SimpleNamespace(content=[SimpleNamespace(type="text", text=text)], stop_reason="end_turn", model="fake-model",
                                          usage=SimpleNamespace(input_tokens=100, output_tokens=50)))


def claude_desk(registry, data, settings, client):
    llm = StructuredLLM(model="claude-fable-5-2", client=client)
    return ResearchDesk(data, registry, settings, DATASET, ClaudeProposer(settings, llm=llm), llm=llm, log=lambda _: None)


def test_claude_staffs_every_judgement_role(registry, data, spec, settings):
    client = ScriptedClient([spec, make_spec(name="Wider rotation", max_positions=6)])
    result = claude_desk(registry, data, settings, client).run("Find trend strategies.", 1, 2)

    assert [role for role, _ in client.calls] == ["plan", "market", "researcher", "quant", "risk", "review"]
    assert result.plan.focus_styles == ["trend"] and result.market.regime == "uptrend"
    assert result.review.next_experiments == ["Try a breakout entry."]
    for role in ("Lead Orchestrator (plan)", "Market Analyst", "Strategy Researcher", "Quant Analyst", "Risk Reviewer", "Lead Orchestrator (review)"):
        assert result.credits[role] == "claude-fable-5-2"
    assert len(result.usage) == 6 and "Model usage: 6 calls" in render_report(result, settings, INFO)

    # The risk view keeps the model's entry, drops the invented one, and fills in the candidate it skipped.
    ids = [s.experiment_id for s in result.risk.strategies]
    assert ids == [c["id"] for c in result.candidates] and 9999 not in ids
    assert result.risk.strategies[0].weaknesses == ["Depends on uptrends."]

    # The researcher was shown the lead's plan and the market view.
    researcher_prompt = next(params for role, params in client.calls if role == "researcher")["messages"][0]["content"]
    assert '"research_plan"' in researcher_prompt and '"market_view"' in researcher_prompt


def test_no_agent_is_shown_holdout_results(registry, data, spec, settings):
    client = ScriptedClient([spec, make_spec(name="Wider rotation", max_positions=6)])
    first = claude_desk(registry, data, settings, client).run("Find trend strategies.", 1, 2)
    # A second run, so that earlier results also flow through the history given to every agent.
    client.specs = [make_spec(name="Narrow rotation", max_positions=3)]
    second = claude_desk(registry, data, settings, client).run("Find trend strategies.", 1, 1)

    holdouts = [e["holdout"] for e in first.experiments + second.experiments if e["holdout"]]
    assert holdouts
    sent = "\n".join(params["system"][0]["text"] + params["messages"][0]["content"] for _, params in client.calls)
    for holdout in holdouts:
        assert holdout["first_date"] not in sent and holdout["last_date"] not in sent
        for key in ("sharpe", "cagr", "max_drawdown", "total_return"):
            assert repr(holdout[key]) not in sent
    assert '"holdout":' not in sent and "holdout_sharpe" not in sent
    # The person's report does show them.
    assert f"{holdouts[0]['sharpe']:.2f}" in render_report(first, settings, INFO)


def test_a_failed_model_call_falls_back_to_rules_for_that_role_only(registry, data, spec, settings):
    lines = []
    client = ScriptedClient([spec], fail_roles={"market", "review"})
    desk = claude_desk(registry, data, settings, client)
    desk.log = lines.append
    result = desk.run("Find trend strategies.", 1, 1)
    assert result.credits["Market Analyst"] == "rules (model call failed)"
    assert result.credits["Lead Orchestrator (review)"] == "rules (model call failed)"
    assert result.credits["Quant Analyst"] == "claude-fable-5-2"
    assert result.market.summary.startswith("From ") and result.review.findings
    assert sum("model call failed" in line for line in lines) == 2


def test_agent_outputs_are_validated(settings):
    client = ScriptedClient([])
    client._answer = lambda fields, user: ("market", {"summary": "ok", "regime": "up"})      # missing fields
    with pytest.raises(LLMError, match="expected shape"):
        StructuredLLM(model="claude-haiku-5-5", client=client).ask("system", "user", roles.MarketView)


# ---- command line -------------------------------------------------------

def test_cli_writes_and_prints_the_report(capsys):
    dataset = ["--provider", "synthetic", "--start", "2012-01-01"]
    assert main(["report"]) == 0 and "No research report yet" in capsys.readouterr().out
    assert main(["research", *dataset, "--proposer", "baseline", "--iterations", "1", "--per-iteration", "4", "--seed", "1",
                 "--objective", "Research a EURUSD 15-minute breakout strategy."]) == 0
    out = capsys.readouterr().out
    assert "Lead Orchestrator: planning the run" in out and "not supported: 15-minute" in out
    assert "Risk Reviewer" in out and "Consolidated research report:" in out

    assert main(["report"]) == 0
    report = capsys.readouterr().out
    assert report.startswith("# Research report: Research a EURUSD 15-minute breakout strategy.") and "## 6. Next experiments" in report
    assert main(["report", "--path"]) == 0 and capsys.readouterr().out.strip().endswith("run-0001.md")
    assert main(["report", "42"]) == 1
    capsys.readouterr()
    assert main(["code", "1"]) == 0
    ast.parse(capsys.readouterr().out)
