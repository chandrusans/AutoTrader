"""The self-improvement loop: discoveries, new versions, lessons, and one look at unseen data."""

import json
import sqlite3
from types import SimpleNamespace

import pandas as pd
import pytest

from autotrader import agents as roles
from autotrader.cli import main
from autotrader.config import Settings
from autotrader.dataset import build_dataset
from autotrader.develop import STATUS_LABELS, StrategyBook
from autotrader.experiments import Candidate, assess, neighbour_results, run_experiments
from autotrader.improve import AREAS, propose_by_rules, render_improvement_report, revalidate, run_improvement, save_improvement_report
from autotrader.llm import StructuredLLM
from autotrader.rule_backtest import FxCosts, RuleBacktest, backtest_rules
from autotrader.rule_engine import run_rules
from autotrader.rulespec import RuleSpec
from datetime import date

from autotrader.calendars import FxCalendar
from autotrader.clean import clean_bars
from autotrader.experiments import derive
from autotrader.review import ReviewReport
from autotrader.sources import SyntheticFxSource
from tests.test_experiments import breakout_spec, make_bars, make_desk
from tests.test_research import FakeStream

SETTINGS = Settings()


@pytest.fixture(scope="module")
def noise_bars():
    return make_bars(0.0)


@pytest.fixture(scope="module")
def edge_bars():
    return make_bars(0.04)


@pytest.fixture(scope="module")
def quiet_bars():
    """Noise from a seed whose unseen stretch is plainly unprofitable, so tests do not hinge on a lucky draw."""
    return clean_bars(SyntheticFxSource(seed=7).fetch("EURUSD", date(2021, 1, 4), date(2022, 6, 30)), "1m", FxCalendar())[0]


@pytest.fixture(scope="module")
def faded_bars(edge_bars, quiet_bars):
    """An edge that exists in the training period and vanishes in the unseen one."""
    _, holdout = build_dataset(edge_bars, "EURUSD", "15m").split(SETTINGS.validation.holdout_fraction)
    cut = pd.Timestamp(holdout.days.index[0], tz="Europe/London").tz_convert("UTC")
    first, second = edge_bars[edge_bars.index < cut], quiet_bars[quiet_bars.index >= cut].copy()
    second[["open", "high", "low", "close"]] *= first["close"].iloc[-1] / second["open"].iloc[0]
    return pd.concat([first, second])


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADER_HOME", str(tmp_path / "home"))
    return tmp_path


def bucket(trades, expectancy):
    return {"trades": trades, "expectancy_bps": expectancy, "t_stat": 0.0, "profit_factor": 1.0, "pnl_pct_of_equity": trades * expectancy / 100}


def fabricated(spec=None, **split) -> Candidate:
    spec = spec or breakout_spec()
    candidate = Candidate(spec, 1, None, None, RuleBacktest(spec, pd.DataFrame(), {"trades": 1000, "expectancy_bps": -1.0}, FxCosts(), 500, 10000))
    candidate.split = split
    return candidate


# ---- 05 Improve: from a discovery to a new version -----------------------

def test_poor_results_in_low_volatility_lead_to_a_volatility_filter():
    """The slide's example: breakout performs poorly in low volatility, so add a volatility filter."""
    champion = fabricated(volatility_regime={"high": bucket(400, 1.2), "low": bucket(600, -2.5), "unknown": bucket(40, 9.0)})
    first = propose_by_rules(champion, set())[0]
    assert (first.area, first.tag) == ("market_filter", "high-vol only") and first.spec.vol_regime == "high"
    assert "low-volatility days (-2.50 bps a trade over 600 trades)" in first.discovery and "high-volatility days (+1.20 bps" in first.discovery
    assert "high-volatility regime" in first.hypothesis
    assert first.spec.model_dump(exclude={"name", "vol_regime"}) == champion.spec.model_dump(exclude={"name", "vol_regime"})    # one thing changed


def test_each_improvement_area_follows_its_own_evidence():
    champion = fabricated(
        direction={"long": bucket(500, -2.0), "short": bucket(500, 0.5)},
        session={"london": bucket(700, 0.4), "overlap": bucket(300, -3.0)},
        exit_reason={"stop": bucket(620, -20.0), "target": bucket(280, 38.0), "time": bucket(100, 4.0)},
    )
    champion.nudged = [{"parameter": "stop distance", "factor": 1.25, "spec": breakout_spec(risk={"stop": {"type": "atr", "value": 2.5}, "target": {"type": "r", "value": 2.0}, "time_exit": "16:00"}), "expectancy_bps": -0.2},
                       {"parameter": "stop distance", "factor": 0.8, "spec": breakout_spec(risk={"stop": {"type": "atr", "value": 1.6}, "target": {"type": "r", "value": 2.0}, "time_exit": "16:00"}), "expectancy_bps": -1.9},
                       {"parameter": "target distance", "factor": 1.25, "spec": breakout_spec(), "expectancy_bps": -0.4},
                       {"parameter": "target distance", "factor": 0.8, "spec": breakout_spec(), "expectancy_bps": -0.3}]      # better both ways: no direction to follow
    found = {i.tag: i for i in propose_by_rules(champion, set())}
    assert {i.area for i in found.values()} == set(AREAS)

    short_only = found["short only"].spec
    assert short_only.direction == "short" and short_only.long_entry == [] and "long side (-2.00 bps" in found["short only"].discovery
    assert found["no target"].spec.risk.target is None and "+4.00 bps over 100 trades" in found["no target"].discovery
    assert found["wider stop"].spec.risk.stop.value == pytest.approx(3.0) and "62% of trades were stopped out" in found["wider stop"].discovery
    assert found["stop distance up"].area == "parameters" and found["stop distance up"].spec.risk.stop.value == 2.5
    assert not any(tag.startswith("target distance") for tag in found)
    assert found["trail exit"].spec.risk.trail_atr == 2.0 and found["trend filter"].area == "market_filter"
    assert len(found["ADX confirmation"].spec.long_entry) == 2 and found["momentum confirmation"].spec.short_entry[-1].op == "<"
    assert "skip overlap" not in found                       # the breakout window (08:00-12:00) never reaches the overlap hours

    wide = fabricated(spec=breakout_spec(entry_window={"start": "08:00", "end": "16:00"}, risk={"stop": {"type": "atr", "value": 2.0}, "time_exit": "17:00"}),
                      session={"london": bucket(700, 0.4), "overlap": bucket(300, -3.0)})
    skipped = {i.tag: i for i in propose_by_rules(wide, set())}["skip overlap"]
    assert (skipped.spec.entry_window.start, skipped.spec.entry_window.end) == ("08:00", "13:00")


def test_weak_evidence_and_repeats_produce_no_proposal():
    small_gap = fabricated(volatility_regime={"high": bucket(400, -1.0), "low": bucket(600, -1.3)}, direction={"long": bucket(20, -9.0), "short": bucket(900, 1.0)})
    tags = [i.tag for i in propose_by_rules(small_gap, set())]
    assert "high-vol only" not in tags and "short only" not in tags          # a 0.3 bps gap and a 20-trade bucket are not evidence
    everything = propose_by_rules(fabricated(), set())
    assert everything and propose_by_rules(fabricated(), {i.spec.spec_hash() for i in everything}) == []
    filtered = fabricated(spec=breakout_spec(vol_regime="high", direction="long", short_entry=[]), volatility_regime={"high": bucket(400, 2.0), "low": bucket(400, -2.0)},
                          direction={"long": bucket(400, 1.0), "short": bucket(400, -3.0)})
    assert not {"high-vol only", "long only"} & {i.tag for i in propose_by_rules(filtered, set())}      # already has those filters


# ---- 06 Revalidate ------------------------------------------------------

def test_unseen_trades_are_scored_with_warm_indicators(edge_bars):
    dataset = build_dataset(edge_bars, "EURUSD", "15m")
    train, holdout = dataset.split(SETTINGS.validation.holdout_fraction)
    first_unseen = str(holdout.days.index[0].date())
    spec = breakout_spec()
    unseen = backtest_rules(spec, dataset, FxCosts(), from_day=first_unseen)
    assert unseen.trades["day"].min() >= pd.Timestamp(first_unseen) and unseen.days == holdout.trading_days()
    everything = run_rules(spec, dataset)
    later = everything[everything["entry_time"] >= pd.Timestamp(first_unseen, tz="Europe/London").tz_convert("UTC")]
    assert list(unseen.trades["entry_time"]) == list(later["entry_time"]) and list(unseen.trades["return_bps"]) == list(later["return_bps"])
    assert len(backtest_rules(spec, train).trades) + len(unseen.trades) <= len(everything)


def test_revalidation_gates(edge_bars, quiet_bars):
    for bars, expected in ((edge_bars, True), (quiet_bars, False)):
        dataset = build_dataset(bars, "EURUSD", "15m")
        train, holdout = dataset.split(SETTINGS.validation.holdout_fraction)
        candidate = Candidate(breakout_spec(), 1, None, None, backtest_rules(breakout_spec(), build_dataset(edge_bars, "EURUSD", "15m").split(0.25)[0]))
        outcome = revalidate(candidate, dataset, str(holdout.days.index[0].date()), FxCosts(), SETTINGS)
        assert outcome["passed"] is expected
        assert [g["name"] for g in outcome["gates"]] == ["trades", "expectancy", "significance", "profit_factor", "drawdown", "holds_up"]
        assert outcome["unseen"]["trades"] > 30 and outcome["in_sample"]["expectancy_bps"] > 0
        json.dumps(outcome)


# ---- the loop -----------------------------------------------------------

def test_loop_on_noise_learns_and_never_looks_at_unseen_data(home, noise_bars):
    store, catalog, book = make_desk(home, noise_bars)
    lines = []
    result = run_improvement(1, 2, 3, store, catalog, book, SETTINGS, log=lines.append)
    assert result.versions and result.revalidation is None and book.holdout_look(1) is None
    assert any("the unseen data stays unseen" in line for line in lines)
    for marker in ("03 Test and 04 Evaluate", "05 Improve", "01 Research", "discovery:", "hypothesis:", "03 Test #", "04 Evaluate:", "06 Revalidate on unseen data"):
        assert any(marker in line for line in lines), marker

    line = book.lineage(1)
    assert len(line) == 1 + len(result.versions) and len({row["spec"].spec_hash() for row in line}) == len(line)
    for version in result.versions:
        row = book.get(version.strategy_id)
        assert row["root_id"] == 1 and row["parent_id"] == version.parent_id and row["origin"]["area"] in AREAS
        assert row["origin"]["discovery"] == version.improvement.discovery and row["status"] == "no_edge"
        assert row["name"].startswith("Overnight range breakout v") and f"({version.improvement.tag})" in row["name"]
        assert version.outcome in {"better", "worse", "no real change"}
    second_round = [v for v in result.versions if v.iteration == 2]
    assert second_round and all(v.parent_id == second_round[0].parent_id for v in second_round)       # each round starts from the best so far

    lessons = book.lessons(root_id=1)
    assert len(lessons) == len(result.versions) and {l["outcome"] for l in lessons} <= {"better", "worse", "no real change"}
    assert all({"expectancy_before_bps", "expectancy_after_bps", "change_bps", "verdict_after"} <= set(l["detail"]) for l in lessons)
    assert result.compared == 1 + len(result.versions) and result.hurdle >= 2.0

    text = save_improvement_report(result, home).read_text()
    order = [text.index(h) for h in ("## 1. What was tried", "## 2. Where the line stands", "## 3. Revalidation on unseen data", "## 4. What the loop learned")]
    assert order == sorted(order) and "No version passed the in-sample gates" in text and "Discovery:" in text and "Not financial advice" in text


def test_every_version_raises_the_bar_for_all_of_them(home, noise_bars):
    store, catalog, book = make_desk(home, noise_bars)
    one = run_improvement(1, 1, 2, store, catalog, book, SETTINGS, log=lambda _: None)
    more = run_improvement(1, 2, 4, store, catalog, book, SETTINGS, log=lambda _: None)
    assert more.compared > one.compared and more.hurdle >= one.hurdle
    hashes = [row["spec"].spec_hash() for row in book.all()]
    assert len(hashes) == len(set(hashes))                                       # a second run never re-tests what the first tried
    assert {v.improvement.tag for v in more.versions}.isdisjoint({v.improvement.tag for v in one.versions if v.parent_id == more.versions[0].parent_id})


def test_lessons_steer_the_next_round():
    champion = fabricated(volatility_regime={"high": bucket(400, 1.2), "low": bucket(600, -2.5)})
    everything = {i.tag for i in propose_by_rules(champion, set())}
    assert {"high-vol only", "trend filter", "ADX confirmation"} <= everything
    after = {i.tag for i in propose_by_rules(champion, set(), avoid={"trend filter", "ADX confirmation"})}
    assert after == everything - {"trend filter", "ADX confirmation"}             # what failed before is not tried again on a descendant


def test_a_change_that_alters_nothing_does_not_become_the_starting_point():
    from tests.test_experiments import fake
    from autotrader.experiments import apply_gates, rank_candidates
    older, newer = fake("Original"), fake("Identical twin")
    older.strategy_id, newer.strategy_id = 3, 9
    for candidate in (older, newer):
        apply_gates(candidate, 2.58, SETTINGS.evaluation)
    assert [c.strategy_id for c in rank_candidates([newer, older])] == [3, 9]


def test_loop_runs_out_of_ideas_rather_than_repeating(home, noise_bars):
    store, catalog, book = make_desk(home, noise_bars)
    result = run_improvement(1, 30, 6, store, catalog, book, SETTINGS, log=lambda _: None)
    assert "ran out of ideas" in result.stopped_because and len(result.versions) < 150


def test_a_real_edge_is_validated_once_and_the_line_is_then_closed(home, edge_bars):
    store, catalog, book = make_desk(home, edge_bars)
    lines = []
    result = run_improvement(1, 1, 2, store, catalog, book, SETTINGS, log=lines.append)
    assert result.revalidation and result.revalidation["passed"] and any("VALIDATED out-of-sample" in line for line in lines)
    best = result.revalidation["strategy_id"]
    assert best == result.ranked[0].strategy_id and book.get(best)["status"] == "validated"
    look = book.holdout_look(1)
    assert look["passed"] and look["strategy_id"] == best and look["result"]["unseen"]["trades"] > 30
    assert STATUS_LABELS["validated"] == "validated out-of-sample"
    text = render_improvement_report(result)
    assert "**passed**" in text and "one look at the unseen data" in text and "not a promise of profit" in text

    with pytest.raises(ValueError, match="already had its one look at the unseen data"):
        run_improvement(1, 1, 2, store, catalog, book, SETTINGS, log=lambda _: None)
    with pytest.raises(ValueError, match="already had its one look"):
        run_improvement(best, 1, 2, store, catalog, book, SETTINGS, log=lambda _: None)         # any member of the line


def test_an_in_sample_winner_can_fail_on_unseen_data(home, faded_bars):
    store, catalog, book = make_desk(home, faded_bars)
    lines = []
    result = run_improvement(1, 1, 2, store, catalog, book, SETTINGS, log=lines.append)
    assert [c for c in result.ranked if c.verdict == "candidate"]                 # it looked good on the data it was built on
    assert result.revalidation and not result.revalidation["passed"] and any("FAILED out-of-sample" in line for line in lines)
    failed = {g["name"] for g in result.revalidation["gates"] if not g["passed"]}
    assert "expectancy" in failed and "holds_up" in failed
    assert book.get(result.revalidation["strategy_id"])["status"] == "failed_out_of_sample" and not book.holdout_look(1)["passed"]
    assert "**failed**" in render_improvement_report(result)
    with pytest.raises(ValueError, match="one look"):
        run_improvement(1, 1, 2, store, catalog, book, SETTINGS, log=lambda _: None)


def test_revalidation_can_be_held_back_and_in_sample_work_ignores_unseen_prices(home, edge_bars, faded_bars):
    store, catalog, book = make_desk(home, edge_bars)
    held = run_improvement(1, 1, 2, store, catalog, book, SETTINGS, revalidate_best=False, log=lambda _: None)
    assert held.revalidation is None and book.holdout_look(1) is None and [c for c in held.ranked if c.verdict == "candidate"]

    other = home / "faded"
    other.mkdir()
    store2, catalog2, book2 = make_desk(other, faded_bars)                       # same training days, different unseen days
    same = run_improvement(1, 1, 2, store2, catalog2, book2, SETTINGS, revalidate_best=False, log=lambda _: None)
    assert [c.metrics for c in same.ranked] == [c.metrics for c in held.ranked]
    assert [v.improvement.tag for v in same.versions] == [v.improvement.tag for v in held.versions]


def test_revalidation_needs_a_result_that_stands_on_its_own(edge_bars):
    """A lucky unseen stretch is not enough: t = 1.5 on unseen data fails, however good the in-sample figure."""
    dataset = build_dataset(edge_bars, "EURUSD", "15m")
    train, holdout = dataset.split(SETTINGS.validation.holdout_fraction)
    candidate = Candidate(breakout_spec(), 1, None, None, backtest_rules(breakout_spec(), train))
    strict = Settings(revalidation=SETTINGS.revalidation.__class__(min_t_stat=50.0))
    outcome = revalidate(candidate, dataset, str(holdout.days.index[0].date()), FxCosts(), strict)
    assert not outcome["passed"] and [g["name"] for g in outcome["gates"] if not g["passed"]] == ["significance"]
    assert SETTINGS.revalidation.min_t_stat == pytest.approx(1.645)


def test_rules_already_on_file_are_used_not_duplicated(home, noise_bars):
    store, catalog, book = make_desk(home, noise_bars)
    base = book.get(1)["spec"]
    twin = derive(base, "trail exit", **{"risk.target": None, "risk.trail_atr": 2.0}).model_copy(update={"name": "Trailing breakout written earlier"})
    earlier = book.save(twin, "Written by hand before the loop ran.", "backtest_ready", ReviewReport(), [])
    lines = []
    result = run_improvement(1, 1, 12, store, catalog, book, SETTINGS, log=lines.append)
    trail = next(v for v in result.versions if v.improvement.tag == "trail exit")
    assert trail.strategy_id == earlier and any(f"already on file as #{earlier}" in line for line in lines)
    adopted = book.get(earlier)
    assert adopted["root_id"] == 1 and adopted["parent_id"] == 1 and adopted["name"] == "Trailing breakout written earlier"
    hashes = [row["spec"].spec_hash() for row in book.all()]
    assert len(hashes) == len(set(hashes)) and len(book.all()) == 1 + len(result.versions)


def test_variations_join_the_line_they_came_from(home, noise_bars):
    store, catalog, book = make_desk(home, noise_bars)
    batch = run_experiments([1], True, store, catalog, book, SETTINGS, log=lambda _: None)      # variations #2 to #10
    assert all(row["root_id"] == 1 and row["origin"]["area"] == "variation" for row in book.all() if row["id"] != 1)
    result = run_improvement(1, 1, 3, store, catalog, book, SETTINGS, log=lambda _: None)
    assert len(result.ranked) == 10 + len(result.versions)                       # the loop sees every variation already tested
    assert result.versions and result.versions[0].parent_id == batch.candidates[0].strategy_id     # and starts from the best of them
    hashes = [row["spec"].spec_hash() for row in book.all()]
    assert len(hashes) == len(set(hashes))


def test_rejected_strategies_cannot_be_improved(home, noise_bars):
    store, catalog, book = make_desk(home, noise_bars)
    book.set_status(1, "rejected")
    with pytest.raises(ValueError, match="rejected in review"):
        run_improvement(1, 1, 2, store, catalog, book, SETTINGS, log=lambda _: None)


def test_older_databases_gain_the_new_columns(tmp_path):
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE rule_strategies (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, symbol TEXT NOT NULL, timeframe TEXT NOT NULL,"
               " family TEXT NOT NULL, name TEXT NOT NULL, hypothesis TEXT NOT NULL, spec_hash TEXT NOT NULL UNIQUE, spec_json TEXT NOT NULL, status TEXT NOT NULL,"
               " review_json TEXT NOT NULL, assumptions_json TEXT NOT NULL, code_path TEXT)")
    spec = breakout_spec()
    db.execute("INSERT INTO rule_strategies (created_at, symbol, timeframe, family, name, hypothesis, spec_hash, spec_json, status, review_json, assumptions_json)"
               " VALUES ('2026-01-01', 'EURUSD', '15m', 'breakout', ?, 'An older hypothesis.', ?, ?, 'backtest_ready', ?, '[]')",
               (spec.name, spec.spec_hash(), spec.model_dump_json(), json.dumps({"trades": 5})))
    db.commit()
    db.close()
    book = StrategyBook(path)
    row = book.get(1)
    assert row["spec"] == spec and row["evaluation"] is None and row["origin"] is None and row["root_id"] is None
    assert book.root_of(1) == 1 and book.lineage(1)[0]["id"] == 1 and book.lessons() == [] and book.holdout_look(1) is None
    book.close()


# ---- Claude as the researcher ---------------------------------------------

class ScriptedImprover:
    def __init__(self, proposals, fail=False):
        self.proposals, self.fail, self.calls = proposals, fail, []
        self.messages = SimpleNamespace(stream=self._stream)
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **request):
        self.calls.append(request)
        payload = {"analysis": "Volatility is the lever.", "proposals": self.proposals}
        return FakeStream(SimpleNamespace(content=[SimpleNamespace(type="text", text="not json" if self.fail else json.dumps(payload))],
                                          stop_reason="end_turn", model="fake", usage=SimpleNamespace(input_tokens=10, output_tokens=5)))


def test_claude_proposes_improvements_from_the_evaluation(home, noise_bars):
    store, catalog, book = make_desk(home, noise_bars)
    base = breakout_spec()
    good = {"area": "market_filter", "discovery": "Low-volatility days lose 2 bps.", "hypothesis": "A high-volatility filter removes them.",
            "strategy": {**base.model_dump(mode="json"), "name": "Filtered breakout", "vol_regime": "high", "symbol": "WRONG", "timeframe": "1h"}}
    unchanged = {**good, "strategy": base.model_dump(mode="json")}
    invalid = {**good, "strategy": {**base.model_dump(mode="json"), "risk": {}}}
    client = ScriptedImprover([good, unchanged, invalid])
    lines = []
    result = run_improvement(1, 1, 3, store, catalog, book, SETTINGS, llm=StructuredLLM(model="claude-fable-5-2", client=client), log=lines.append)

    assert len(result.versions) == 1 and result.credits["Strategy Researcher"] == "claude-fable-5-2"
    version = result.versions[0]
    stored = book.get(version.strategy_id)
    assert (stored["spec"].symbol, stored["spec"].timeframe, stored["spec"].vol_regime) == ("EURUSD", "15m", "high")
    assert stored["origin"]["discovery"] == "Low-volatility days lose 2 bps." and version.improvement.area == "market_filter"
    assert any("Volatility is the lever." in line for line in lines) and any("discarded an invalid proposal" in line for line in lines)

    request = client.calls[0]
    prompt = request["messages"][0]["content"]
    for key in ('"lessons_so_far"', '"parameter_nudges"', '"gates"', '"by_condition"', '"risk_limits"'):
        assert key in prompt
    system = request["system"][0]["text"]
    assert "one look" in system and "Change one thing" in system and "range_high" in system

    again = ScriptedImprover([good])
    more = run_improvement(1, 1, 3, store, catalog, book, SETTINGS, llm=StructuredLLM(model="claude-fable-5-2", client=again), log=lambda _: None)
    assert more.versions == [] and "Low-volatility days lose 2 bps." in again.calls[0]["messages"][0]["content"]      # the lesson came back; the repeat was not re-tested
    fallback = run_improvement(1, 1, 2, store, catalog, book, SETTINGS, log=lambda _: None,
                               llm=StructuredLLM(model="claude-fable-5-2", client=ScriptedImprover([], fail=True)))
    assert fallback.credits["Strategy Researcher"] == "rules (model call failed)" and fallback.versions


# ---- command line -------------------------------------------------------

def test_cli_improve_and_lessons(capsys):
    assert main(["lessons"]) == 0 and "No lessons yet" in capsys.readouterr().out
    assert main(["data", "ingest", "EURUSD", "--source", "synthetic_fx", "--start", "2021-01-04", "--end", "2022-06-30"]) == 0
    assert main(["develop", "EURUSD", "--agents", "rules", "--family", "breakout", "--hypothesis", "Overnight range breakouts continue into the London morning."]) == 0
    capsys.readouterr()
    assert main(["improve", "1", "--agents", "rules", "--iterations", "1", "--per-iteration", "2"]) == 0
    out = capsys.readouterr().out
    assert "05 Improve, starting from #1" in out and "06 Revalidate on unseen data" in out and "Report:" in out
    assert main(["lessons", "--verbose"]) == 0
    lessons = capsys.readouterr().out
    assert "from #1" in lessons and "discovery:" in lessons and "hypothesis:" in lessons
    assert main(["strategies"]) == 0 and " v2 (" in capsys.readouterr().out
    assert main(["improve", "99", "--agents", "rules"]) == 1
