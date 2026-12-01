"""Backtest engine, key metrics, variations, ranking, weak periods, overfitting checks."""

import json
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from autotrader import agents as roles
from autotrader.calendars import FxCalendar
from autotrader.clean import clean_bars
from autotrader.cli import main
from autotrader.config import EvaluationConfig, RuleRiskLimits, Settings
from autotrader.dataset import build_dataset
from autotrader.develop import StrategyBook, develop
from autotrader.experiments import (Candidate, apply_gates, neighbours, rank_candidates, render_experiment_report, run_experiments,
                                    save_experiment_report, sensitivity, significance_hurdle, variations)
from autotrader.families import TEMPLATES
from autotrader.llm import StructuredLLM
from autotrader.quality import validate_bars
from autotrader.review import check_risk_conditions, check_strategy, run_generated
from autotrader.rule_backtest import (FxCosts, RuleBacktest, backtest_rules, breakdowns, drawdown, fold_expectancies, loses_everywhere,
                                      measure, price_trades, profit_factor, reprice, weak_periods)
from autotrader.rule_engine import render_rules, run_rules
from autotrader.rulespec import RuleSpec, clock, describe_rules
from autotrader.sources import SyntheticFxSource
from autotrader.store import BarStore, Catalog
from tests.test_develop import session, trade
from tests.test_research import FakeStream

FX = FxCalendar()
CFG = EvaluationConfig()


def make_bars(edge: float) -> pd.DataFrame:
    return clean_bars(SyntheticFxSource(seed=5, breakout_edge=edge).fetch("EURUSD", date(2021, 1, 4), date(2022, 6, 30)), "1m", FX)[0]


@pytest.fixture(scope="module")
def noise_bars():
    return make_bars(0.0)


@pytest.fixture(scope="module")
def edge_bars():
    return make_bars(0.04)


@pytest.fixture(scope="module")
def noise(noise_bars):
    return build_dataset(noise_bars, "EURUSD", "15m")


@pytest.fixture(scope="module")
def edge(edge_bars):
    return build_dataset(edge_bars, "EURUSD", "15m")


def breakout_spec(**overrides) -> RuleSpec:
    payload = TEMPLATES["breakout"]("EURUSD", "15m")
    payload.update(overrides)
    return RuleSpec.model_validate(payload)


def make_desk(tmp_path, bars):
    store, catalog, book = BarStore(tmp_path / "store"), Catalog(tmp_path / "db.sqlite"), StrategyBook(tmp_path / "db.sqlite")
    store.write("EURUSD", "1m", bars)
    catalog.record("EURUSD", "1m", "synthetic_fx", "fx", bars, validate_bars(bars, "1m", FX, "EURUSD"), clean_bars(bars, "1m", FX)[1])
    develop("Overnight range breakouts continue into the London morning.", "EURUSD", "15m", store, catalog, book, Settings(), family="breakout", log=lambda _: None)
    return store, catalog, book


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADER_HOME", str(tmp_path / "home"))
    return tmp_path


def trade_list(returns_bps, size=1.0, risk_bps=10.0) -> pd.DataFrame:
    """Trades one per day with the given gross results."""
    n = len(returns_bps)
    start = pd.date_range("2024-01-02 09:00", periods=n, freq="B", tz="UTC")
    return pd.DataFrame({"entry_time": start, "exit_time": start + pd.Timedelta(hours=2), "direction": [1, -1] * (n // 2) + [1] * (n % 2),
                         "entry_price": 1.0, "exit_price": 1.0, "stop_price": 0.999, "target_price": np.nan, "exit_reason": "time",
                         "bars_held": 8, "return_bps": np.asarray(returns_bps, dtype=float), "risk_bps": risk_bps,
                         "r_multiple": np.asarray(returns_bps, dtype=float) / risk_bps, "size": size})


# ---- costs and the key metrics ------------------------------------------

def test_costs_are_charged_once_per_round_trip():
    costs = FxCosts(spread_bps=0.8, commission_bps_per_side=0.3, slippage_bps_per_side=0.1)
    assert costs.round_trip_bps == pytest.approx(1.6) and costs.scaled(2).round_trip_bps == pytest.approx(3.2)
    priced = price_trades(trade_list([10.0, -5.0]), costs)
    assert list(priced["net_bps"]) == pytest.approx([8.4, -6.6])
    assert list(priced["pnl"]) == pytest.approx([0.00084, -0.00066]) and priced["equity"].iloc[-1] == pytest.approx(1.00084 * 0.99934)


def test_key_metrics_on_a_known_trade_list():
    free = FxCosts(0, 0, 0)
    trades = price_trades(trade_list([100, -50, 100, -50, -50, 200], size=0.5), free)
    m = measure(trades, days=10, bars=960, step_minutes=15, costs=free)
    pnl = np.array([0.005, -0.0025, 0.005, -0.0025, -0.0025, 0.01])
    assert m["trades"] == 6 and m["net_return"] == pytest.approx(np.prod(1 + pnl) - 1, abs=1e-4)
    assert m["profit_factor"] == pytest.approx(0.02 / 0.0075, abs=1e-3)                 # gross profit over gross loss
    assert m["expectancy_bps"] == pytest.approx(250 / 6, abs=1e-3) and m["expectancy_r"] == pytest.approx(250 / 6 / 10, abs=1e-3)
    assert m["win_rate"] == pytest.approx(0.5) and m["average_win_bps"] == pytest.approx(400 / 3, abs=0.01) and m["average_loss_bps"] == pytest.approx(-50)
    equity = np.cumprod(1 + pnl)
    assert m["max_drawdown"] == pytest.approx(1 - equity[4] / equity[2], abs=1e-4)      # the two losses after the second win
    exposure = m["exposure"]
    assert exposure["average_position_size"] == 0.5 and exposure["share_of_time_in_market"] == pytest.approx(48 / 960)
    assert exposure["worst_trade_pct_of_equity"] == pytest.approx(-0.0025) and exposure["share_of_profit_from_top_5_trades"] == pytest.approx(1.0)
    assert m["long_trades"] == 3 and m["short_trades"] == 3 and m["trades_per_year"] == pytest.approx(6 / (10 / 252), rel=1e-3)
    json.dumps(m)


def test_metric_edge_cases():
    assert drawdown(np.array([])) == 0.0 and drawdown(np.array([0.9, 0.95, 0.8])) == pytest.approx(0.2)     # counts losses from the start
    assert profit_factor([1.0, 2.0]) is None and profit_factor([3.0, -1.0, -1.0]) == pytest.approx(1.5)
    empty = measure(price_trades(trade_list([]), FxCosts()), days=10, bars=100, step_minutes=15, costs=FxCosts())
    assert empty["trades"] == 0 and empty["net_return"] == 0.0 and empty["profit_factor"] is None
    assert fold_expectancies(price_trades(trade_list([1.0] * 10), FxCosts())) == []                          # too few to split


def test_backtest_is_the_reviewed_trades_plus_costs(noise):
    spec, costs = breakout_spec(), FxCosts()
    result = backtest_rules(spec, noise, costs)
    raw = run_rules(spec, noise)
    assert len(result.trades) == len(raw) and list(result.trades["return_bps"]) == list(raw["return_bps"])
    m = result.metrics
    assert m["expectancy_bps"] == pytest.approx(m["gross_expectancy_bps"] - costs.round_trip_bps, abs=1e-3)
    assert m["net_return"] < m["gross_return"] and m["cost_per_trade_bps"] == pytest.approx(1.6)
    assert {"vol_regime", "session", "trend", "day"} <= set(result.trades.columns)
    assert set(result.summary()) == {"net_return", "profit_factor", "max_drawdown", "expectancy_bps", "expectancy_r", "t_stat", "trades", "win_rate"}


def test_repricing_matches_a_fresh_backtest_and_costs_never_help(noise):
    spec = breakout_spec()
    base = backtest_rules(spec, noise, FxCosts())
    dear = FxCosts().scaled(3)
    assert reprice(base, dear) == backtest_rules(spec, noise, dear).metrics
    free = reprice(base, FxCosts(0, 0, 0))
    assert free["net_return"] == pytest.approx(base.metrics["gross_return"], abs=1e-6)
    assert reprice(base, dear)["net_return"] < base.metrics["net_return"] < free["net_return"]


# ---- trailing exit ------------------------------------------------------

def test_trailing_stop_follows_the_price_and_never_retreats():
    closes = [100, 100, 101, 102, 103, 104, 103.6, 102.0, 102.0]
    bars = session(closes=closes, highs=[c + 0.05 for c in closes], lows=[c - 0.05 for c in closes])
    result = trade(bars, long_at=[1], stop_value=0.02, trail_value=1.0, atr_window=2).iloc[0]
    assert result["exit_reason"] == "trail" and result["return_bps"] > 0          # stopped out in profit by the moved stop
    assert result["stop_price"] == pytest.approx(result["entry_price"] * 0.98)    # the recorded stop is the original one
    assert result["exit_price"] > result["entry_price"] and result["exit_price"] < 104
    fixed = trade(bars, long_at=[1], stop_value=0.02).iloc[0]
    assert fixed["exit_reason"] == "end_of_data"                                  # without the trail the 2% stop is never reached
    short = trade(session(closes=[100, 100, 99, 98, 97, 96, 96.4, 98.0, 98.0], highs=[100.05, 100.05, 99.05, 98.05, 97.05, 96.05, 96.45, 98.05, 98.05],
                          lows=[99.95, 99.95, 98.95, 97.95, 96.95, 95.95, 96.35, 97.95, 97.95]), short_at=[1], stop_value=0.02, trail_value=1.0, atr_window=2).iloc[0]
    assert short["exit_reason"] == "trail" and short["return_bps"] > 0


def test_trailing_rules_are_described_reviewed_and_compiled(noise):
    spec = breakout_spec(risk={"stop": {"type": "atr", "value": 2.0}, "trail_atr": 2.0, "time_exit": "16:00"})
    assert any("Trailing stop" in line for line in describe_rules(spec)) and spec.params()["trail_value"] == 2.0
    assert {c.name: c.status for c in check_risk_conditions(spec, RuleRiskLimits())}["exit"] == "pass"
    trades = run_rules(spec, noise)
    assert "trail" in set(trades["exit_reason"]) and run_generated(render_rules(spec), noise.bars).equals(trades)
    checks, _ = check_strategy(spec, render_rules(spec), noise.bars, RuleRiskLimits())
    assert [c for c in checks if c.status == "fail"] == []
    assert breakout_spec().spec_hash() == RuleSpec.model_validate({**TEMPLATES["breakout"]("EURUSD", "15m")}).spec_hash()
    assert "trail_atr" not in breakout_spec().canonical()["risk"]                 # adding the field did not change existing strategies


# ---- 01 variations ------------------------------------------------------

def test_each_variation_changes_exactly_one_thing():
    base = breakout_spec()
    made = variations(base)
    tags = [tag for tag, _, _ in made]
    assert tags == ["high-vol filter", "low-vol filter", "wider stop", "tighter stop", "trail exit", "3R target", "1R target", "no target", "trend filter"]
    assert len({spec.spec_hash() for _, _, spec in made}) == len(made) and all(spec.spec_hash() != base.spec_hash() for _, _, spec in made)
    by_tag = {tag: spec for tag, _, spec in made}
    assert by_tag["high-vol filter"].vol_regime == "high" and by_tag["high-vol filter"].risk == base.risk
    assert by_tag["wider stop"].risk.stop.value == pytest.approx(3.0) and by_tag["tighter stop"].risk.stop.value == pytest.approx(2.0 / 1.5, abs=1e-6)
    assert by_tag["trail exit"].risk.trail_atr == 2.0 and by_tag["trail exit"].risk.target is None
    assert by_tag["no target"].risk.target is None and by_tag["no target"].risk.time_exit == "16:00"
    assert len(by_tag["trend filter"].long_entry) == 2 and by_tag["trend filter"].short_entry[-1].op == "<"
    assert all(spec.name.startswith(base.name) for spec in by_tag.values())
    filtered = [tag for tag, _, _ in variations(breakout_spec(vol_regime="high"))]
    assert "no vol filter" in filtered and "high-vol filter" not in filtered
    trend = [tag for tag, _, _ in variations(RuleSpec.model_validate(TEMPLATES["trend_following"]("EURUSD", "15m")))]
    assert "trend filter" not in trend                                             # it already uses the moving averages


# ---- 04 overfitting -----------------------------------------------------

def test_neighbours_move_one_parameter_at_a_time():
    spec = RuleSpec.model_validate(TEMPLATES["mean_reversion"]("EURUSD", "15m"))
    found = neighbours(spec)
    labels = {label for label, _ in found}
    assert {"bb_lower(20) window", "rsi(14) window", "threshold 30", "threshold 70", "band width", "stop distance", "bar limit"} <= labels
    for label, neighbour in found:
        a, b = spec.canonical(), neighbour.canonical()
        assert a != b and a["entry_window"] == b["entry_window"] and a["direction"] == b["direction"], label
    stop_only = [n for label, n in neighbours(breakout_spec()) if label == "stop distance"]
    assert sorted(round(n.risk.stop.value, 2) for n in stop_only) == [1.6, 2.5] and all(n.risk.target == breakout_spec().risk.target for n in stop_only)


def test_sensitivity_separates_a_real_edge_from_none(edge, noise):
    spec = breakout_spec()
    real = sensitivity(spec, backtest_rules(spec, edge), edge, FxCosts())
    assert real["neighbours"] == 4 and real["base_expectancy_bps"] > 0 and real["share_positive"] == 1.0
    assert real["share_holding"] >= 0.6 and not real["fragile"] and real["most_sensitive"] in {"stop distance", "target distance"}
    dear = FxCosts().scaled(5)                                                    # costs no noise could cover
    none = sensitivity(spec, backtest_rules(spec, noise, dear), noise, dear)
    assert none["base_expectancy_bps"] < 0 and none["share_holding"] is None and not none["fragile"]      # nothing to be fragile


def test_luck_hurdle_rises_with_the_number_of_strategies_compared():
    assert significance_hurdle(1, CFG) == 2.0
    assert 2.0 < significance_hurdle(10, CFG) < significance_hurdle(100, CFG) < significance_hurdle(1000, CFG)
    assert significance_hurdle(10, CFG) == pytest.approx(2.576, abs=0.01)


# ---- 02 gates and ranking -----------------------------------------------

def fake(name, **metrics) -> Candidate:
    base = {"trades": 300, "net_return": 0.10, "profit_factor": 1.4, "max_drawdown": 0.05, "expectancy_bps": 2.0, "expectancy_r": 0.1, "t_stat": 3.5}
    base.update(metrics)
    candidate = Candidate(breakout_spec(name=name), None, None, None, RuleBacktest(breakout_spec(name=name), pd.DataFrame(), base, FxCosts(), 300, 1000))
    candidate.folds, candidate.stressed_expectancy = [1.0, 2.0, 1.5, 0.5, 2.5], 0.4
    candidate.sensitivity = {"neighbours": 4, "share_holding": 0.75}
    return candidate


def test_a_strategy_must_pass_every_gate_to_be_a_candidate():
    good = fake("good")
    apply_gates(good, 2.58, CFG)
    assert good.verdict == "candidate" and [g["name"] for g in good.gates] == ["trades", "expectancy", "significance", "profit_factor", "drawdown", "consistency", "cost_stress", "robustness"]
    for name, change in {"trades": {"trades": 40}, "expectancy": {"expectancy_bps": -0.1}, "significance": {"t_stat": 2.2},
                         "profit_factor": {"profit_factor": 1.05}, "drawdown": {"max_drawdown": 0.3}}.items():
        failing = fake("failing", **change)
        apply_gates(failing, 2.58, CFG)
        assert failing.verdict == "not a candidate" and name in {g["name"] for g in failing.gates if not g["passed"]}
    for attribute, value, gate in (("folds", [1.0, -1.0, -2.0, -0.5, 3.0], "consistency"), ("stressed_expectancy", -0.2, "cost_stress"),
                                   ("sensitivity", {"neighbours": 4, "share_holding": 0.25}, "robustness"), ("sensitivity", None, "robustness")):
        failing = fake("failing")
        setattr(failing, attribute, value)
        apply_gates(failing, 2.58, CFG)
        assert [g["name"] for g in failing.gates if not g["passed"]] == [gate]


def test_ranking_prefers_evidence_to_the_highest_return():
    steady = fake("Steady")
    flashy = fake("Flashy", net_return=0.60, profit_factor=2.5, expectancy_bps=9.0, t_stat=2.1, max_drawdown=0.22)   # big return, weak evidence
    loser = fake("Loser", net_return=-0.10, profit_factor=0.8, expectancy_bps=-1.0, t_stat=-2.0)
    for candidate in (steady, flashy, loser):
        apply_gates(candidate, 2.58, CFG)
    ranked = rank_candidates([loser, flashy, steady])
    assert [c.spec.name for c in ranked] == ["Steady", "Flashy", "Loser"] and [c.rank for c in ranked] == [1, 2, 3]
    assert ranked[0].verdict == "candidate" and ranked[1].verdict == "not a candidate"
    assert flashy.metrics["net_return"] > steady.metrics["net_return"]


# ---- 03 weak periods ----------------------------------------------------

def test_breakdowns_account_for_every_trade(noise):
    result = backtest_rules(breakout_spec(), noise)
    split = breakdowns(result.trades)
    assert set(split) == {"volatility_regime", "session", "trend", "direction", "year", "exit_reason"}
    for buckets in split.values():
        assert sum(b["trades"] for b in buckets.values()) == len(result.trades)
        assert sum(b["pnl_pct_of_equity"] for b in buckets.values()) == pytest.approx(result.trades["pnl"].sum() * 100, abs=0.05)
    assert set(split["direction"]) == {"long", "short"}


def test_a_weak_period_is_one_where_it_loses_while_working_elsewhere():
    bucket = lambda n, e: {"trades": n, "expectancy_bps": e, "t_stat": 0.0, "profit_factor": 1.0, "pnl_pct_of_equity": n * e / 100}
    mixed = {"volatility_regime": {"high": bucket(200, 3.0), "low": bucket(300, -2.0), "unknown": bucket(50, -9.0)},
             "direction": {"long": bucket(250, -1.0), "short": bucket(250, -2.0)},
             "session": {"london": bucket(500, 0.5)},
             "year": {"2021": bucket(10, -5.0), "2022": bucket(490, 1.0)}}
    weak = weak_periods(mixed)
    assert [(w["dimension"], w["condition"]) for w in weak] == [("volatility_regime", "low")]        # too few trades, single buckets and 'unknown' are ignored
    assert loses_everywhere(mixed) == ["direction"]                                                    # losing on both sides is not a weak period
    assert weak_periods({}) == [] and loses_everywhere({}) == []


# ---- the whole experiment -----------------------------------------------

def test_nothing_qualifies_on_noise_and_the_report_says_so(home, noise_bars):
    store, catalog, book = make_desk(home, noise_bars)
    lines = []
    result = run_experiments([1], True, store, catalog, book, Settings(), log=lines.append)
    assert len(result.candidates) == 10 and result.selected() == [] and [c.rank for c in result.candidates] == list(range(1, 11))
    assert all(c.verdict == "not a candidate" for c in result.candidates) and result.hurdle == pytest.approx(2.576, abs=0.01)
    assert result.evaluation.selection.startswith("No strategy qualifies") and "least bad" in result.evaluation.selection
    assert any("Drop these breakout rules" in item for item in result.evaluation.next_experiments)
    joined = " ".join(result.evaluation.next_experiments)
    assert not ("short-only" in joined and "long-only" in joined)                 # no contradictory advice when it loses on both sides
    for marker in ("01 Compare strategy variations", "02 Rank candidates", "03 Identify weak performance periods", "04 Detect possible overfitting", "05 Recommend"):
        assert any(marker in line for line in lines)

    stored = book.all()
    assert len(stored) == 10 and {s["status"] for s in stored} == {"no_edge"}
    assert stored[0]["evaluation"]["of"] == 10 and stored[0]["evaluation"]["metrics"]["trades"] > 0
    assert all(s["assumptions"][0].startswith("Variation of #1") for s in stored[1:])

    text = save_experiment_report(result, home).read_text()
    order = [text.index(h) for h in ("## 1. Ranking", "## 2. Variations compared", "## 3. Key metrics", "## 4. Weak performance periods", "## 5. Overfitting checks", "## 6. Next experiments")]
    assert order == sorted(order) and "none of the 10 strategies qualifies" in text
    for label in ("Net return", "Profit factor", "Maximum drawdown", "Expectancy", "Trade count", "Risk exposure", "Luck hurdle", "Parameter sensitivity"):
        assert label in text
    assert "Not financial advice" in text and "later days untouched" in text


def test_a_planted_edge_is_found_and_selected_on_evidence(home, edge_bars):
    store, catalog, book = make_desk(home, edge_bars)
    result = run_experiments([1], True, store, catalog, book, Settings(), log=lambda _: None)
    chosen = result.selected()
    assert chosen and result.candidates[0].verdict == "candidate"
    assert [c.verdict for c in result.candidates] == sorted((c.verdict for c in result.candidates), key=lambda v: v != "candidate")    # candidates rank first
    for candidate in chosen:
        assert all(g["passed"] for g in candidate.gates) and candidate.metrics["t_stat"] >= result.hurdle and candidate.sensitivity["share_holding"] >= 0.6
    rejected = [c for c in result.candidates if c.verdict != "candidate"]
    assert rejected and all((c.metrics["expectancy_bps"] or 0) > 0 for c in rejected)     # profitable in-sample, still not selected
    assert any("out-of-sample validation" in item for item in result.evaluation.next_experiments)
    assert {s["status"] for s in book.all()} == {"candidate", "no_edge"}
    text = render_experiment_report(result)
    assert f"{len(chosen)} of {len(result.candidates)} strategies qualify" in text and "**candidate**" in text


def test_a_variation_reached_from_two_bases_is_tested_once(home, noise_bars):
    store, catalog, book = make_desk(home, noise_bars)
    develop("Overnight breakouts differ with volatility.", "EURUSD", "15m", store, catalog, book, Settings(), family="breakout", log=lambda _: None)
    high, low = [s["id"] for s in book.all() if s["spec"].vol_regime in ("high", "low")]
    result = run_experiments([1, high, low], True, store, catalog, book, Settings(), log=lambda _: None)
    hashes = [c.spec.spec_hash() for c in result.candidates]
    ids = [c.strategy_id for c in result.candidates]
    assert len(hashes) == len(set(hashes)) and len(ids) == len(set(ids))          # removing the filter from either gives the base, once


def test_experiments_never_touch_the_holdout(home, noise_bars):
    store, catalog, book = make_desk(home, noise_bars)
    before = run_experiments([1], False, store, catalog, book, Settings(), log=lambda _: None)
    _, holdout = build_dataset(noise_bars, "EURUSD", "15m").split(Settings().validation.holdout_fraction)
    shocked = noise_bars.copy()
    later = shocked.index >= pd.Timestamp(holdout.days.index[0], tz="Europe/London").tz_convert("UTC")
    shocked.loc[later, ["open", "high", "low", "close"]] *= 1.3
    store.write("EURUSD", "1m", shocked)
    after = run_experiments([1], False, store, catalog, book, Settings(), log=lambda _: None)
    assert after.candidates[0].metrics == before.candidates[0].metrics and before.dataset["holdout_days"] > 50


def test_rejected_and_mismatched_strategies_are_refused(home, noise_bars):
    store, catalog, book = make_desk(home, noise_bars)
    book.set_status(1, "rejected")
    with pytest.raises(ValueError, match="rejected in review"):
        run_experiments([1], False, store, catalog, book, Settings(), log=lambda _: None)
    book.set_status(1, "backtest_ready")
    from autotrader.review import ReviewReport
    other = book.save(breakout_spec(symbol="GBPUSD"), "x" * 12, "backtest_ready", ReviewReport(), [])
    with pytest.raises(ValueError, match="share a symbol and timeframe"):
        run_experiments([1, other], False, store, catalog, book, Settings(), log=lambda _: None)
    with pytest.raises(KeyError):
        run_experiments([99], False, store, catalog, book, Settings(), log=lambda _: None)


class ScriptedQuant:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, []
        self.messages = SimpleNamespace(stream=self._stream)
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **request):
        self.calls.append(request)
        payload = {"summary": "Nothing works.", "selection": "None qualifies.", "weaknesses": ["Loses on both sides."],
                   "overfitting": ["Ten were compared."], "next_experiments": ["Drop the idea."]}
        return FakeStream(SimpleNamespace(content=[SimpleNamespace(type="text", text="not json" if self.fail else json.dumps(payload))],
                                          stop_reason="end_turn", model="fake", usage=SimpleNamespace(input_tokens=10, output_tokens=5)))


def test_claude_reads_the_evidence_but_does_not_decide_the_gates(home, noise_bars):
    store, catalog, book = make_desk(home, noise_bars)
    client = ScriptedQuant()
    result = run_experiments([1], True, store, catalog, book, Settings(), llm=StructuredLLM(model="claude-fable-5-2", client=client), log=lambda _: None)
    assert result.evaluation.next_experiments == ["Drop the idea."] and result.credits["Quant Analyst"] == "claude-fable-5-2"
    prompt = client.calls[0]["messages"][0]["content"]
    for key in ('"gates"', '"weak_periods"', '"sensitivity"', '"t_hurdle"', '"by_condition"', '"loses_in_every_condition_of"'):
        assert key in prompt
    assert "evidence and robustness" in client.calls[0]["system"][0]["text"]
    assert result.selected() == []                                                # verdicts come from the gates, whatever the model says
    fallback = run_experiments([1], False, store, catalog, book, Settings(), log=lambda _: None,
                               llm=StructuredLLM(model="claude-fable-5-2", client=ScriptedQuant(fail=True)))
    assert fallback.credits["Quant Analyst"] == "rules (model call failed)" and fallback.evaluation.selection.startswith("No strategy qualifies")


def test_rule_based_reading_of_a_batch():
    row = lambda **m: {"id": 1, "name": "A", "family": "breakout", "rank": 1, "verdict": m.pop("verdict", "not a candidate"), "gates": m.pop("gates", [{"name": "expectancy", "passed": False}]),
                       "weak_periods": m.pop("weak", []), "loses_in_every_condition_of": m.pop("everywhere", []), "folds": m.pop("folds", []), "sensitivity": m.pop("sens", None),
                       "metrics": {"net_return": -0.05, "profit_factor": 0.9, "expectancy_bps": -1.0, "gross_expectancy_bps": 0.6, "gross_t_stat": 0.5, **m}}
    batch = lambda *rows: {"strategies": list(rows), "training_days": 500, "round_trip_cost_bps": 1.6, "t_hurdle": 2.0}

    thin = roles.evaluation_by_rules(batch(row(gross_t_stat=3.0)))
    assert any("thinner than costs" in item for item in thin.next_experiments) and any("reliable edge before costs" in item for item in thin.overfitting)
    hopeless = roles.evaluation_by_rules(batch(row(everywhere=["direction", "year"])))
    assert any("no filter will rescue it" in item for item in hopeless.weaknesses) and any("Drop these breakout rules" in item for item in hopeless.next_experiments)
    weak = {"dimension": "volatility_regime", "condition": "low", "expectancy_bps": -2.0, "trades": 300}
    promising = roles.evaluation_by_rules(batch(row(expectancy_bps=1.5, weak=[weak], folds=[5.0, -1.0, -1.0, -1.0, -1.0], sens={"fragile": True, "share_holding": 0.25, "most_sensitive": "stop distance"})))
    assert any("high-volatility days" in item for item in promising.next_experiments) and any("Do not re-tune" in item for item in promising.next_experiments)
    assert any("fragile" in item for item in promising.overfitting) and any("1 of 5 stretches" in item for item in promising.overfitting)
    winner = roles.evaluation_by_rules(batch(row(verdict="candidate", gates=[{"name": "expectancy", "passed": True}], expectancy_bps=3.0)))
    assert winner.selection.startswith("Candidates: #1 A") and any("out-of-sample validation" in item for item in winner.next_experiments)
    assert roles.evaluation_by_rules(batch()).selection == "No candidates."


# ---- command line -------------------------------------------------------

def test_cli_backtests_ranks_and_reports(capsys):
    assert main(["backtest", "--agents", "rules"]) == 1 and "no strategies to backtest" in capsys.readouterr().err
    assert main(["data", "ingest", "EURUSD", "--source", "synthetic_fx", "--start", "2021-01-04", "--end", "2022-06-30"]) == 0
    assert main(["develop", "EURUSD", "--agents", "rules", "--family", "breakout", "--hypothesis", "Overnight range breakouts continue into the London morning."]) == 0
    capsys.readouterr()
    assert main(["backtest", "1", "--vary", "--agents", "rules"]) == 0
    out = capsys.readouterr().out
    assert "Costs: 1.6 bps a round trip" in out and "02 Rank candidates on multiple metrics" in out and "0 of 10 strategies qualify as candidates" in out
    assert main(["strategies"]) == 0
    listing = capsys.readouterr().out
    assert "no edge found" in listing and "rank" in listing and "(trail exit)" in listing
    assert main(["backtest", "--symbol", "EURUSD", "--agents", "rules", "--spread-bps", "0", "--commission-bps", "0", "--slippage-bps", "0"]) == 0
    assert "Costs: 0 bps a round trip" in capsys.readouterr().out
    assert main(["backtest", "99", "--agents", "rules"]) == 1
