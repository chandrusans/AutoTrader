"""Specs, validation gates, the registry, proposers and the research loop."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from autotrader.claude_proposer import ClaudeProposer, api_schema, system_prompt, user_message
from autotrader.orchestrator import ResearchLoop
from autotrader.proposers import TEMPLATES, BaselineProposer, ProposerError, mutate
from autotrader.spec import StrategySpec, describe_spec
from autotrader.validation import evaluate, perturb, split_point
from tests.conftest import make_spec

DATASET = "synthetic-test"


# ---- specs --------------------------------------------------------------

def test_hash_ignores_the_story_but_not_the_rules(spec):
    renamed = make_spec(name="Something else", hypothesis="A different explanation entirely.")
    changed = make_spec(max_positions=5)
    assert renamed.spec_hash() == spec.spec_hash()
    assert changed.spec_hash() != spec.spec_hash()


@pytest.mark.parametrize("bad", [
    {"entry": []},                                                                                   # no entry rule
    {"entry": [{"left": {"name": "sma", "window": 1}, "op": ">", "right": {"name": "close"}}]},      # window too small
    {"entry": [{"left": {"name": "magic"}, "op": ">", "right": {"name": "close"}}]},                 # unknown indicator
    {"entry": [{"left": {"name": "close"}, "op": "==", "right": {"name": "close"}}]},                # unknown operator
    {"max_positions": 0},
    {"stop_loss_pct": 0.9},
    {"leverage": 3},                                                                                 # unknown field
])
def test_invalid_specs_are_rejected(bad):
    with pytest.raises(ValidationError):
        make_spec(**bad)


def test_description_is_readable(spec):
    text = describe_spec(spec)
    assert "close > sma(100)" in text and "top 4 by roc(90)" in text and "rebalance monthly" in text


def test_perturb_changes_windows_only(spec):
    variant = perturb(spec, np.random.default_rng(1), 0.2)
    assert variant.spec_hash() != spec.spec_hash()
    assert variant.max_positions == spec.max_positions and variant.rebalance == spec.rebalance
    assert 80 <= variant.entry[0].right.window <= 120


# ---- validation ---------------------------------------------------------

def test_split_keeps_the_holdout_at_the_end(data, settings):
    split = split_point(data, 0.25)
    assert len(data.window(end=split)) == pytest.approx(0.75 * len(data), abs=1)
    assert split < data.dates[-1]


def test_a_structured_market_strategy_is_validated_with_a_holdout_result(data, spec, settings):
    result = evaluate(spec, data, settings, n_trials=1)
    assert result.status == "validated" and result.failed_gate is None
    assert result.holdout is not None and result.holdout["first_date"] > result.train["last_date"]
    assert {g.name for g in result.gates} >= {"sharpe", "consistency", "robustness", "cost_stress", "bootstrap", "luck", "holdout_sharpe"}


def test_nothing_is_validated_on_random_walks(noise, settings):
    """With no real edge to find, the gates must reject every template."""
    rng = np.random.default_rng(5)
    specs = [StrategySpec.model_validate(template(rng)) for template in TEMPLATES for _ in range(4)]
    results = [evaluate(s, noise, settings, n_trials=i + 1) for i, s in enumerate(specs)]
    assert [r.status for r in results].count("validated") == 0


def test_the_holdout_is_not_touched_when_an_in_sample_gate_fails(noise, spec, settings):
    result = evaluate(spec, noise, settings, n_trials=1)
    assert result.status == "rejected"
    assert result.holdout is None
    assert not any(g.name.startswith("holdout") for g in result.gates)


def test_in_sample_results_do_not_depend_on_holdout_prices(data, spec, settings):
    split = split_point(data, settings.validation.holdout_fraction)
    shocked_close = data.close.copy()
    shocked_close.loc[shocked_close.index > split] *= 0.5
    shocked = type(data)(data.open, data.high, data.low, shocked_close, data.volume)
    assert evaluate(spec, shocked, settings, 1).train == evaluate(spec, data, settings, 1).train


def test_more_trials_make_the_luck_gate_harder(data, spec, settings):
    def luck(n):
        return next(g.value for g in evaluate(spec, data, settings, n_trials=n).gates if g.name == "luck")
    assert luck(2000) < luck(2)


# ---- registry -----------------------------------------------------------

def test_registry_round_trip(registry, data, spec, settings):
    result = evaluate(spec, data, settings, 1)
    experiment_id = registry.record(result, None, DATASET, "baseline")
    stored = registry.get(experiment_id)
    assert stored["spec"] == spec and stored["status"] == "validated"
    assert stored["train"]["sharpe"] == pytest.approx(result.train["sharpe"])
    assert registry.has_spec(spec.spec_hash(), DATASET) and not registry.has_spec(spec.spec_hash(), "other-data")
    assert registry.count_trials(DATASET) == 1


def test_research_context_never_carries_holdout_numbers(registry, data, noise, spec, settings):
    passed = evaluate(spec, data, settings, 1)
    registry.record(passed, None, DATASET, "baseline")
    registry.record(evaluate(make_spec(max_positions=3), noise, settings, 2), None, DATASET, "baseline")
    context = registry.research_context(DATASET)
    blob = json.dumps(context)
    assert context["trials_so_far"] == 2
    assert len(context["passed_all_gates"]) == 1 and len(context["best_rejected_by_in_sample_sharpe"]) == 1
    assert "holdout_sharpe" not in blob and "holdout_drawdown" not in blob
    for value in (passed.holdout["sharpe"], passed.holdout["cagr"], passed.holdout["max_drawdown"]):
        assert f"{value:.3f}" not in blob and repr(value) not in blob


# ---- proposers ----------------------------------------------------------

def test_baseline_proposals_are_valid_distinct_and_reproducible():
    empty = {"trials_so_far": 0}
    first = BaselineProposer(seed=4).propose("anything", empty, 8, {})
    again = BaselineProposer(seed=4).propose("anything", empty, 8, {})
    assert len(first) == 8 and len({s.spec_hash() for s in first}) == 8
    assert [s.spec_hash() for s in first] == [s.spec_hash() for s in again]


def test_mutation_stays_valid(spec):
    rng = np.random.default_rng(2)
    variants = [mutate(spec, rng) for _ in range(50)]
    assert all(isinstance(v, StrategySpec) for v in variants)
    assert len({v.spec_hash() for v in variants}) > 25


def test_baseline_builds_on_earlier_leaders(registry, data, spec, settings):
    registry.record(evaluate(spec, data, settings, 1), None, DATASET, "baseline")
    proposals = BaselineProposer(seed=1).propose("anything", registry.research_context(DATASET), 12, {})
    assert any("~" in p.name for p in proposals)       # at least one is a mutation of the leader


# ---- Claude proposer (no network: the client is a stand-in) ---------------

class FakeStream:
    def __init__(self, message):
        self.message = message

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.message


class FakeClient:
    """Records the request and replays a canned response through either endpoint."""

    def __init__(self, text=None, stop_reason="end_turn"):
        content = [SimpleNamespace(type="thinking", thinking="")]
        if text is not None:
            content.append(SimpleNamespace(type="text", text=text))
        self.message = SimpleNamespace(content=content, stop_reason=stop_reason, model="fake",
                                       usage=SimpleNamespace(input_tokens=10, output_tokens=20))
        self.calls = []
        endpoint = SimpleNamespace(stream=self._stream)
        self.messages = endpoint
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._beta_stream))

    def _stream(self, **params):
        self.calls.append(("stable", params))
        return FakeStream(self.message)

    def _beta_stream(self, **params):
        self.calls.append(("beta", params))
        return FakeStream(self.message)


def canned(*specs, analysis="Trend ideas look strongest.") -> str:
    return json.dumps({"analysis": analysis, "proposals": [s if isinstance(s, dict) else s.model_dump(mode="json") for s in specs]})


def test_schema_uses_only_supported_keywords():
    blob = json.dumps(api_schema())
    for keyword in ("minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems", "default"):
        assert f'"{keyword}"' not in blob

    def objects(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                yield node
            for value in node.values():
                yield from objects(value)
        elif isinstance(node, list):
            for item in node:
                yield from objects(item)

    for obj in objects(api_schema()):
        assert obj["additionalProperties"] is False and set(obj["required"]) == set(obj["properties"])


def test_claude_request_shape_and_parsing(spec, settings):
    client = FakeClient(canned(spec, make_spec(max_positions=6, name="Wider rotation")))
    proposer = ClaudeProposer(settings, model="claude-fable-5-2", client=client)
    proposals = proposer.propose("beat the benchmark", {"trials_so_far": 3}, 5, {"symbols": ["SPY"]})
    assert [p.name for p in proposals] == ["Momentum rotation", "Wider rotation"]
    assert proposer.last_analysis.startswith("Trend ideas")

    endpoint, params = client.calls[0]
    assert endpoint == "beta" and params["fallbacks"] == "default" and params["betas"]
    assert params["model"] == "claude-fable-5-2"
    assert params["output_config"]["format"]["type"] == "json_schema" and params["output_config"]["effort"] == "high"
    assert "thinking" not in params and "temperature" not in params and "tool_choice" not in params
    assert "beat the benchmark" in params["messages"][0]["content"]
    assert params["system"][0]["text"] == system_prompt(settings)


def test_models_without_fallback_support_use_the_stable_endpoint(spec, settings):
    client = FakeClient(canned(spec))
    ClaudeProposer(settings, model="claude-haiku-5-5", client=client).propose("x", {}, 1, {})
    endpoint, params = client.calls[0]
    assert endpoint == "stable" and "fallbacks" not in params and "betas" not in params


def test_one_bad_proposal_does_not_sink_the_batch(spec, settings):
    bad = {**spec.model_dump(mode="json"), "name": "Leveraged", "max_positions": 500}
    proposer = ClaudeProposer(settings, client=FakeClient(canned(bad, spec)))
    assert [p.name for p in proposer.propose("x", {}, 5, {})] == ["Momentum rotation"]
    assert len(proposer.last_invalid) == 1 and proposer.last_invalid[0].startswith("Leveraged")


@pytest.mark.parametrize("client", [
    FakeClient(None, stop_reason="refusal"),
    FakeClient("{}", stop_reason="max_tokens"),
    FakeClient("not json"),
    FakeClient(json.dumps({"analysis": "", "proposals": [{"name": "broken"}]})),
])
def test_unusable_responses_raise_a_proposer_error(client, settings):
    with pytest.raises(ProposerError):
        ClaudeProposer(settings, client=client).propose("x", {}, 3, {})


def test_prompt_states_the_real_gate_thresholds(settings):
    prompt = system_prompt(settings)
    assert f"Sharpe at least {settings.validation.min_sharpe:g}" in prompt
    assert "holdout" in prompt and "sma" in prompt and "crosses_above" in prompt
    assert "Propose 4 new strategies" in user_message("goal", {}, 4, {})


# ---- the loop -----------------------------------------------------------

def test_research_loop_end_to_end(registry, data, settings):
    lines = []
    loop = ResearchLoop(data, registry, BaselineProposer(seed=1), settings, DATASET, log=lines.append)
    summary = loop.run("find robust strategies", iterations=2, per_iteration=4)
    assert summary["tested"] == registry.count_trials(DATASET) >= 6
    assert summary["validated"] and all(registry.get(i)["status"] == "validated" for i in summary["validated"])
    assert any("Iteration 2/2" in line for line in lines)


def test_loop_falls_back_when_the_proposer_fails(registry, data, settings):
    class Broken:
        name = "claude"

        def propose(self, *args):
            raise ProposerError("no credentials")

    lines = []
    loop = ResearchLoop(data, registry, Broken(), settings, DATASET, fallback=BaselineProposer(seed=1), log=lines.append)
    summary = loop.run("x", iterations=1, per_iteration=3)
    assert summary["tested"] == 3
    assert any("using baseline" in line for line in lines)
    assert {e["proposer"] for e in registry.experiments()} == {"baseline"}


def test_family_ignores_numbers_but_not_structure(spec):
    retuned = make_spec(max_positions=7, rebalance="weekly",
                        entry=[{"left": {"name": "close"}, "op": ">", "right": {"name": "sma", "window": 180}}])
    restructured = make_spec(entry=[{"left": {"name": "close"}, "op": ">", "right": {"name": "ema", "window": 100}}])
    assert retuned.family_hash() == spec.family_hash() and retuned.spec_hash() != spec.spec_hash()
    assert restructured.family_hash() != spec.family_hash()
    assert make_spec(stop_loss_pct=0.1).family_hash() == make_spec(stop_loss_pct=0.2).family_hash() != spec.family_hash()


def test_a_family_that_failed_the_holdout_gets_no_second_look(registry, data, spec, settings):
    """Otherwise the loop could retune a family until some variant passes the holdout by luck."""
    failed = evaluate(spec, data, settings, 1)
    failed.status, failed.failed_gate = "rejected", "holdout_sharpe"       # pretend the first variant failed out-of-sample
    registry.record(failed, None, DATASET, "baseline")
    assert registry.holdout_failure_in_family(spec.family_hash(), DATASET) == spec.name
    assert registry.holdout_failure_in_family(spec.family_hash(), "other-data") is None

    class Retuner:
        name = "retuner"

        def propose(self, *args):
            return [make_spec(name="Retuned", max_positions=5), make_spec(name="Different idea", ranking=None, exit=[
                {"left": {"name": "rsi", "window": 14}, "op": ">", "right": {"name": "const", "value": 80}}])]

    looks_before = registry.holdout_looks(DATASET)
    ResearchLoop(data, registry, Retuner(), settings, DATASET, log=lambda _: None).run("x", 1, 2)
    by_name = {e["name"]: e for e in registry.experiments()}
    assert by_name["Retuned"]["failed_gate"] == "holdout_family" and by_name["Retuned"]["holdout"] is None
    assert by_name["Different idea"]["failed_gate"] != "holdout_family"    # a new structure is judged on its own
    assert registry.holdout_looks(DATASET) - looks_before <= 1

    context = registry.research_context(DATASET)
    outcomes = {i["name"]: i["outcome"] for i in context["most_recent"]}
    assert "family is closed" in outcomes["Retuned"]
    proposals = BaselineProposer(seed=3).propose("x", context, 12, {})
    closed = spec.family_hash()
    assert not any("~" in p.name and p.family_hash() == closed for p in proposals)   # the baseline does not mine it either


def test_loop_does_not_retest_a_known_strategy(registry, data, spec, settings):
    class Repeater:
        name = "repeater"

        def propose(self, *args):
            return [spec]

    loop = ResearchLoop(data, registry, Repeater(), settings, DATASET, log=lambda _: None)
    summary = loop.run("x", iterations=3, per_iteration=1)
    assert summary["tested"] == 1 and summary["outcomes"]["duplicate"] == 2
