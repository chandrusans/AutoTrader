"""From research to controlled execution: the seven stages, monitoring, and what happens when performance deteriorates."""

from datetime import datetime, timezone

import pandas as pd
import pytest

from autotrader import deployment as deploy
from autotrader.cli import main
from autotrader.config import DeployConfig, Settings, kill_switch_path
from autotrader.dataset import build_dataset
from autotrader.deployment import DeploymentBlocked, DeploymentBook, SimulatedBroker
from autotrader.improve import run_improvement
from autotrader.quality import validate_bars
from autotrader.robustness import monte_carlo, walk_forward
from autotrader.rule_backtest import FxCosts, backtest_rules
from autotrader.rule_monitor import diagnose, review_deployment
from autotrader.calendars import FxCalendar
from autotrader.clean import clean_bars
from tests.test_experiments import breakout_spec, make_bars, make_desk
from tests.test_improve import SETTINGS  # noqa: F401
from tests.test_improve import faded_bars, quiet_bars  # noqa: F401  (fixtures)

S = Settings(deploy=DeployConfig(paper_counts_replay=True))   # tests replay history to stand in for weeks of paper trading
QUIET = lambda _: None
AFTER = datetime(2022, 7, 1, tzinfo=timezone.utc)          # just after the generated data ends, so it is not stale


@pytest.fixture(scope="module")
def edge_bars():
    return make_bars(0.04)


@pytest.fixture(scope="module")
def noise_bars():
    return make_bars(0.0)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOTRADER_HOME", str(tmp_path / "home"))
    return tmp_path


def desk(home, bars):
    store, catalog, book = make_desk(home, bars)
    return store, catalog, book, DeploymentBook(home / "db.sqlite")


def validated(home, bars):
    """A desk whose strategy #1 has passed stages 01 to 04."""
    store, catalog, book, dbook = desk(home, bars)
    status = deploy.check_pipeline(1, store, catalog, book, dbook, S, log=QUIET)
    assert [e["state"] for e in status[:4]] == ["passed"] * 4
    return store, catalog, book, dbook


def hold(store, catalog, bars):
    store.write("EURUSD", "1m", bars)
    catalog.record("EURUSD", "1m", "synthetic_fx", "fx", bars, validate_bars(bars, "1m", FxCalendar(), "EURUSD"), clean_bars(bars, "1m", FxCalendar())[1])


# ---- 03 walk-forward and 04 Monte Carlo ----------------------------------

def test_walk_forward_fits_on_the_past_and_tests_on_the_next_period(edge_bars, quiet_bars):
    real = walk_forward(breakout_spec(), build_dataset(edge_bars, "EURUSD", "15m"), FxCosts(), S.deploy)
    assert real["passed"] and len(real["folds"]) == S.deploy.wf_folds - 1 and real["settings_considered"] == 5
    assert [f["from"] for f in real["folds"]] == sorted(f["from"] for f in real["folds"]) and all(f["from"] < f["to"] for f in real["folds"])
    assert real["folds"][0]["from"] > "2021-03-01"                              # the first stretch is only ever used for fitting
    assert all(f["trades"] > 20 for f in real["folds"]) and real["walk_forward"]["expectancy_bps"] > 0 and real["efficiency"] >= 0.4
    assert [g["name"] for g in real["gates"]] == ["periods_tested", "profitable_periods", "expectancy", "efficiency"]
    none = walk_forward(breakout_spec(), build_dataset(quiet_bars, "EURUSD", "15m"), FxCosts(), S.deploy)
    assert not none["passed"] and (none["walk_forward"]["expectancy_bps"] or 0) < 0


def test_monte_carlo_separates_an_edge_from_noise(edge_bars, quiet_bars):
    edge = build_dataset(edge_bars, "EURUSD", "15m")
    real = monte_carlo(backtest_rules(breakout_spec(), edge), edge, S.deploy, seed=1)
    assert real["passed"] and real["resampled"]["net_return_p5"] > 0 and real["resampled"]["probability_of_loss"] == 0
    assert real["resampled"]["net_return_p5"] < real["resampled"]["net_return_median"] < real["resampled"]["net_return_p95"]
    assert real["resampled"]["drawdown_p95"] >= real["resampled"]["drawdown_median"] > 0
    assert real["execution_stress"]["net_return_median"] < real["resampled"]["net_return_median"]        # worse execution costs something
    assert real["random_entries"]["share_of_random_versions_beaten"] >= 0.9 and real["random_entries"]["runs"] == S.deploy.mc_random_entry_runs
    assert monte_carlo(backtest_rules(breakout_spec(), edge), edge, S.deploy, seed=1) == real          # reproducible

    quiet = build_dataset(quiet_bars, "EURUSD", "15m")
    none = monte_carlo(backtest_rules(breakout_spec(), quiet), quiet, S.deploy, seed=1)
    assert not none["passed"] and none["resampled"]["probability_of_loss"] > 0.5 and none["resampled"]["net_return_p5"] < 0
    few = build_dataset(edge_bars.loc["2021-01-04":"2021-01-20"], "EURUSD", "15m")
    assert monte_carlo(backtest_rules(breakout_spec(), few), few, S.deploy)["gates"][0]["name"] == "trades"


# ---- the pipeline --------------------------------------------------------

def test_a_real_edge_passes_the_four_validation_stages(home, edge_bars):
    store, catalog, book, dbook = desk(home, edge_bars)
    lines = []
    status = deploy.check_pipeline(1, store, catalog, book, dbook, S, log=lines.append)
    assert [e["stage"] for e in status] == list(deploy.STAGES)
    assert [e["state"] for e in status] == ["passed", "passed", "passed", "passed", "pending", "blocked", "blocked"]
    assert [line[:2] for line in lines] == ["01", "02", "03", "04"] and all("PASS" in line for line in lines)
    assert book.get(1)["status"] == "validated" and book.holdout_look(1)["strategy_id"] == 1
    for stage in ("backtest", "out_of_sample", "walk_forward", "monte_carlo"):
        stored = dbook.stage(1, stage)
        assert stored["passed"] and stored["spec_hash"] == book.get(1)["spec"].spec_hash() and stored["result"]["summary"]
    assert dbook.stage(1, "monte_carlo")["result"]["expected"]["trade_std_bps"] > 0

    looked_at = book.holdout_look(1)["created_at"]
    again = deploy.check_pipeline(1, store, catalog, book, dbook, S, log=QUIET)
    assert [e["state"] for e in again[:4]] == ["passed"] * 4 and book.holdout_look(1)["created_at"] == looked_at      # no second look


def test_no_edge_stops_at_the_backtest_and_never_sees_unseen_data(home, noise_bars):
    store, catalog, book, dbook = desk(home, noise_bars)
    status = deploy.check_pipeline(1, store, catalog, book, dbook, S, log=QUIET)
    assert [e["state"] for e in status] == ["failed", "blocked", "blocked", "blocked", "blocked", "blocked", "blocked"]
    assert book.holdout_look(1) is None and dbook.stage(1, "out_of_sample") is None
    assert any(not g["passed"] for g in status[0]["result"]["gates"])
    for action in (lambda: deploy.start_paper(1, "Chandru", store, catalog, book, dbook, S),
                   lambda: deploy.approve_live(1, "Chandru", None, book, dbook, S),
                   lambda: deploy.go_live(1, "Chandru", "simulated", store, catalog, book, dbook, S)):
        with pytest.raises(DeploymentBlocked, match="has not passed 01 Backtest"):
            action()


def test_an_edge_that_vanishes_stops_at_out_of_sample(home, faded_bars):
    store, catalog, book, dbook = desk(home, faded_bars)
    status = deploy.check_pipeline(1, store, catalog, book, dbook, S, log=QUIET)
    assert [e["state"] for e in status[:4]] == ["passed", "failed", "blocked", "blocked"]
    assert book.get(1)["status"] == "failed_out_of_sample" and dbook.stage(1, "walk_forward") is None
    with pytest.raises(DeploymentBlocked, match="02 Out-of-sample"):
        deploy.start_paper(1, "Chandru", store, catalog, book, dbook, S)


def test_a_line_gets_one_look_whichever_version_asks(home, edge_bars):
    store, catalog, book, dbook = desk(home, edge_bars)
    improved = run_improvement(1, 1, 2, store, catalog, book, S, revalidate_best=False, log=QUIET)
    sibling = improved.versions[0].strategy_id
    assert deploy.check_pipeline(1, store, catalog, book, dbook, S, log=QUIET)[1]["state"] == "passed"
    other = deploy.check_pipeline(sibling, store, catalog, book, dbook, S, log=QUIET)
    if other[0]["state"] == "passed":                                             # if it gets that far, the look is already spent
        assert other[1]["state"] == "failed" and "already used by strategy #1" in other[1]["summary"]
    assert book.holdout_look(1)["strategy_id"] == 1
    assert deploy.pipeline_status(sibling, book, dbook, S)[5]["state"] != "passed"


def test_rejected_strategies_cannot_enter_the_pipeline(home, noise_bars):
    store, catalog, book, dbook = desk(home, noise_bars)
    book.set_status(1, "rejected")
    with pytest.raises(DeploymentBlocked, match="rejected in code review"):
        deploy.check_pipeline(1, store, catalog, book, dbook, S, log=QUIET)


# ---- 05 paper trading ----------------------------------------------------

def test_paper_trading_takes_only_what_happens_after_it_starts(home, edge_bars):
    cut = edge_bars.index[int(len(edge_bars) * 0.85)]
    store, catalog, book, dbook = validated(home, edge_bars[edge_bars.index < cut])
    with pytest.raises(DeploymentBlocked, match="name of the person"):
        deploy.start_paper(1, " ", store, catalog, book, dbook, S)
    run = deploy.start_paper(1, "Chandru", store, catalog, book, dbook, S)
    first = deploy.step(run, store, catalog, book, dbook, S, log=QUIET)
    assert first["filled"] == 0 and first["equity"] == 1.0                       # nothing has happened since it started
    with pytest.raises(DeploymentBlocked, match="already has an active paper deployment"):
        deploy.start_paper(1, "Chandru", store, catalog, book, dbook, S)

    hold(store, catalog, edge_bars)                                               # new market data arrives
    second = deploy.step(run, store, catalog, book, dbook, S, log=QUIET)
    fills = dbook.executions(run)
    assert second["filled"] == len(fills) > 20 and second["last_bar"] == str(edge_bars.index[-1])
    assert min(f["entry_time"] for f in fills) >= str(cut)                        # no trade from before the start
    assert deploy.step(run, store, catalog, book, dbook, S, log=QUIET)["filled"] == 0      # stepping again repeats nothing

    costs = FxCosts()
    equity = 1.0
    for f in fills:
        assert f["status"] == "filled" and f["spread_bps"] == costs.spread_bps and f["commission_bps"] == pytest.approx(2 * costs.commission_bps_per_side)
        assert f["net_bps"] == pytest.approx(f["gross_bps"] - costs.round_trip_bps) and f["pnl"] == pytest.approx(f["size"] * f["net_bps"] / 1e4)
        equity *= 1 + f["pnl"]
        assert f["equity_after"] == pytest.approx(equity)
    reference = backtest_rules(book.get(1)["spec"], build_dataset(edge_bars, "EURUSD", "15m")).trades
    later = reference[(reference["entry_time"] >= cut) & (reference["exit_reason"] != "end_of_data")]
    assert [f["entry_time"] for f in fills] == [str(t) for t in later["entry_time"]]       # paper trades are the backtest's trades, as they happen


def test_order_intents_for_the_next_open():
    spec = breakout_spec()
    enter = deploy._intent({"enter_next_open": -1, "close": 1.1, "atr": 0.001, "position": 0}, spec)
    assert enter["action"] == "enter" and enter["direction"] == -1 and enter["stop"] == pytest.approx(1.1 + 2 * 0.001)
    assert enter["size"] == pytest.approx(min(0.005 / (0.002 / 1.1), 1.0))
    leave = deploy._intent({"enter_next_open": 0, "exit_next_open": True, "position": 1, "size": 0.7}, spec)
    assert leave["action"] == "exit" and leave["direction"] == -1 and leave["size"] == 0.7
    assert deploy._intent({"enter_next_open": 0, "exit_next_open": False, "position": 1}, spec) is None
    broker = SimulatedBroker(FxCosts())
    assert broker.submit(enter) == "simulated" and not broker.live
    assert set(deploy.BROKERS) == {"simulated", "oanda_practice"} and not any(getattr(b, "live", False) for b in deploy.BROKERS.values())
    assert enter["stop_distance"] == pytest.approx(0.002) and enter["target_distance"] == pytest.approx(0.004)      # target is 2R


def test_kill_switch_stops_new_trades_without_rewriting_history(home, edge_bars):
    first_cut = edge_bars.index[int(len(edge_bars) * 0.80)]
    second_cut = edge_bars.index[int(len(edge_bars) * 0.90)]
    store, catalog, book, dbook = validated(home, edge_bars[edge_bars.index < first_cut])
    run = deploy.start_paper(1, "Chandru", store, catalog, book, dbook, S)
    deploy.step(run, store, catalog, book, dbook, S, log=QUIET)

    kill_switch_path().write_text("stop")
    hold(store, catalog, edge_bars[edge_bars.index < second_cut])
    blocked = deploy.step(run, store, catalog, book, dbook, S, log=QUIET)
    assert blocked["kill_switch"] and blocked["filled"] == 0 and blocked["blocked"] > 5
    refused = dbook.executions(run, status="blocked")
    assert all(e["exit_reason"] == "kill switch on" and e["pnl"] is None for e in refused)
    assert any("kill switch on" in a["message"] for a in dbook.alerts(run))

    kill_switch_path().unlink()
    hold(store, catalog, edge_bars)
    resumed = deploy.step(run, store, catalog, book, dbook, S, log=QUIET)
    assert resumed["filled"] > 5 and min(f["entry_time"] for f in dbook.executions(run)) >= str(second_cut)   # the blocked signals stay untaken


def test_pause_and_resume_need_a_person_and_missed_signals_are_not_taken_late(home, edge_bars):
    first_cut = edge_bars.index[int(len(edge_bars) * 0.80)]
    second_cut = edge_bars.index[int(len(edge_bars) * 0.90)]
    store, catalog, book, dbook = validated(home, edge_bars[edge_bars.index < first_cut])
    run = deploy.start_paper(1, "Chandru", store, catalog, book, dbook, S)
    deploy.step(run, store, catalog, book, dbook, S, log=QUIET)
    deploy.pause(run, "Chandru", "holiday", dbook)
    assert dbook.deployment(run)["status"] == "paused" and "paused by Chandru: holiday" in dbook.deployment(run)["status_reason"]

    hold(store, catalog, edge_bars[edge_bars.index < second_cut])
    while_paused = deploy.step(run, store, catalog, book, dbook, S, log=QUIET)
    assert while_paused["filled"] == 0 and while_paused["blocked"] > 5 and while_paused["order"] is None
    with pytest.raises(DeploymentBlocked):
        deploy.resume(run, " ", dbook)
    deploy.resume(run, "Chandru", dbook)
    hold(store, catalog, edge_bars)
    after = deploy.step(run, store, catalog, book, dbook, S, log=QUIET)
    assert after["filled"] > 5 and min(f["entry_time"] for f in dbook.executions(run)) >= str(second_cut)

    deploy.stop(run, "Chandru", "finished", dbook)
    with pytest.raises(DeploymentBlocked, match="stopped"):
        deploy.step(run, store, catalog, book, dbook, S, log=QUIET)


def test_risk_limits_pause_the_deployment(home, edge_bars):
    store, catalog, book, dbook = validated(home, edge_bars)
    run = deploy.start_paper(1, "Chandru", store, catalog, book, dbook, S, from_day="2022-03-01")
    tight = Settings(deploy=DeployConfig(drawdown_halt=0.0001, paper_counts_replay=True))     # any losing trade breaches it
    lines = []
    result = deploy.step(run, store, catalog, book, dbook, tight, log=lines.append)
    assert result["paused"] and dbook.deployment(run)["status"] == "paused" and "risk limit: drawdown" in dbook.deployment(run)["status_reason"]
    assert any(a["severity"] == "critical" and "risk limit" in a["message"] for a in dbook.alerts(run)) and any("PAUSED" in line for line in lines)


# ---- 06 approval and 07 live ---------------------------------------------

def test_approval_needs_every_stage_and_live_needs_approval_and_a_real_broker(home, edge_bars, monkeypatch):
    store, catalog, book, dbook = validated(home, edge_bars)
    with pytest.raises(DeploymentBlocked, match="has not passed 05 Paper trading"):
        deploy.approve_live(1, "Chandru", None, book, dbook, S)
    run = deploy.start_paper(1, "Chandru", store, catalog, book, dbook, S, from_day="2022-06-20")
    deploy.step(run, store, catalog, book, dbook, S, log=QUIET)
    short = deploy.pipeline_status(1, book, dbook, S)[4]
    assert short["state"] == "running" and {g["name"] for g in short["result"]["gates"] if not g["passed"]} == {"days", "trades"}
    with pytest.raises(DeploymentBlocked, match="05 Paper trading"):
        deploy.approve_live(1, "Chandru", None, book, dbook, S)                  # eight days of paper trading is not enough
    deploy.stop(run, "Chandru", "too short", dbook)

    run = deploy.start_paper(1, "Chandru", store, catalog, book, dbook, S, from_day="2022-03-01")
    deploy.step(run, store, catalog, book, dbook, S, log=QUIET)
    assert deploy.pipeline_status(1, book, dbook, S)[4]["state"] == "passed"
    with pytest.raises(DeploymentBlocked, match="has not passed 06 Human approval"):
        deploy.go_live(1, "Chandru", "simulated", store, catalog, book, dbook, S)
    with pytest.raises(DeploymentBlocked, match="name of the person approving"):
        deploy.approve_live(1, "", None, book, dbook, S)

    evidence = deploy.approve_live(1, "Chandru", "Reviewed every stage.", book, dbook, S)
    assert list(evidence) == ["backtest", "out_of_sample", "walk_forward", "monte_carlo", "paper_trading"]
    approval = dbook.approval(1, book.get(1)["spec"].spec_hash())
    assert approval["approved_by"] == "Chandru" and approval["note"] == "Reviewed every stage." and dbook.approval(1, "another-hash") is None
    status = deploy.pipeline_status(1, book, dbook, S)
    assert [e["state"] for e in status] == ["passed"] * 6 + ["pending"] and "approved by Chandru" in status[5]["summary"]

    for broker in ("none", "simulated"):                                          # the simulated broker is not a live one
        with pytest.raises(DeploymentBlocked, match="no live broker adapter is installed"):
            deploy.go_live(1, "Chandru", broker, store, catalog, book, dbook, S)
    assert dbook.deployments(mode="live") == []

    class PracticeBroker(SimulatedBroker):                                        # stands in for an adapter someone chose to install
        name, live = "practice", True
    monkeypatch.setitem(deploy.BROKERS, "practice", PracticeBroker)
    kill_switch_path().write_text("stop")
    with pytest.raises(DeploymentBlocked, match="kill switch is on"):
        deploy.go_live(1, "Chandru", "practice", store, catalog, book, dbook, S)
    kill_switch_path().unlink()
    live = deploy.go_live(1, "Chandru", "practice", store, catalog, book, dbook, S)
    assert dbook.deployment(live)["mode"] == "live" and deploy.pipeline_status(1, book, dbook, S)[6]["state"] == "running"


def test_replayed_history_does_not_count_as_paper_trading(home, edge_bars):
    """Stage 05 has to be earned on data that arrives after the deployment starts, not on a replay."""
    real = Settings()
    cut = edge_bars.index[int(len(edge_bars) * 0.85)]
    store, catalog, book, dbook = validated(home, edge_bars[edge_bars.index < cut])
    run = deploy.start_paper(1, "Chandru", store, catalog, book, dbook, real, from_day="2021-06-01")
    deploy.step(run, store, catalog, book, dbook, real, log=QUIET)
    assert len(dbook.executions(run)) > 50                                        # the replay is logged for inspection
    progress = deploy.pipeline_status(1, book, dbook, real)[4]
    assert progress["state"] == "running" and progress["result"]["replayed"] and progress["result"]["trades"] == 0
    assert "does not count" in progress["summary"]
    with pytest.raises(DeploymentBlocked, match="05 Paper trading"):
        deploy.approve_live(1, "Chandru", None, book, dbook, real)
    assert deploy.pipeline_status(1, book, dbook, S)[4]["state"] == "passed"       # the same run would pass if replays counted


def test_approval_does_not_carry_over_to_a_changed_strategy(home, edge_bars):
    store, catalog, book, dbook = validated(home, edge_bars)
    run = deploy.start_paper(1, "Chandru", store, catalog, book, dbook, S, from_day="2022-03-01")
    deploy.step(run, store, catalog, book, dbook, S, log=QUIET)
    deploy.approve_live(1, "Chandru", None, book, dbook, S)
    from autotrader.review import ReviewReport
    changed = book.save(breakout_spec(vol_regime="high", name="Changed rules"), "A different strategy.", "backtest_ready", ReviewReport(), [])
    status = deploy.pipeline_status(changed, book, dbook, S)
    assert [e["state"] for e in status] == ["pending"] + ["blocked"] * 6          # it starts again at stage 01
    with pytest.raises(DeploymentBlocked, match="has not passed 01 Backtest"):
        deploy.go_live(changed, "Chandru", "simulated", store, catalog, book, dbook, S)


# ---- monitoring ----------------------------------------------------------

def test_monitoring_reports_performance_execution_exposure_regime_and_health(home, edge_bars):
    store, catalog, book, dbook = validated(home, edge_bars)
    run = deploy.start_paper(1, "Chandru", store, catalog, book, dbook, S, from_day="2022-03-01")
    early = review_deployment(run, store, catalog, book, dbook, S, now=AFTER, log=QUIET)
    assert early["verdict"] in {"too_early", "watch"} and early["performance"] == {"trades": 0}
    deploy.step(run, store, catalog, book, dbook, S, log=QUIET)

    report = review_deployment(run, store, catalog, book, dbook, S, now=AFTER, log=QUIET)
    assert report["verdict"] in {"healthy", "watch"} and report["diagnosis"] is None and dbook.deployment(run)["status"] == "active"
    perf = report["performance"]
    assert perf["trades"] > 50 and perf["net_return"] > 0 and perf["shortfall_z"] > -2 and perf["expected_expectancy_bps"] > 0
    assert report["execution"]["average_cost_bps"] == pytest.approx(FxCosts().round_trip_bps) and report["execution"]["fills"] == perf["trades"]
    assert report["exposure"]["largest_position_size"] <= S.rule_limits.max_leverage and "EURUSD" in report["exposure"]["concentration"]
    assert report["regime"]["volatility_now"] in {"high", "low"} and report["regime"]["days_live"] > 60
    assert report["health"]["data_quality"] == "pass" and report["health"]["data_age_hours"] < 24 and not report["health"]["kill_switch"]

    stale = review_deployment(run, store, catalog, book, dbook, S, now=datetime(2022, 8, 1, tzinfo=timezone.utc), log=QUIET)
    assert any(a["kind"] == "health" and "hours old" in a["message"] for a in stale["alerts"]) and stale["verdict"] != "degraded"
    kill_switch_path().write_text("stop")
    assert any("kill switch is on" in a["message"] for a in review_deployment(run, store, catalog, book, dbook, S, now=AFTER, log=QUIET)["alerts"])


def losing_streak(dbook, run, trades=30, net=-18.0):
    equity = 1.0
    for n, day in enumerate(pd.bdate_range("2022-07-04", periods=trades, tz="UTC")):
        equity *= 1 + net / 1e4
        dbook.log_execution(run, {"status": "filled", "entry_time": str(day + pd.Timedelta(hours=9)), "exit_time": str(day + pd.Timedelta(hours=12)),
                                  "direction": 1, "size": 1.0, "entry_price": 1.1, "exit_price": 1.1, "exit_reason": "stop", "gross_bps": net + 1.6,
                                  "spread_bps": 0.8, "commission_bps": 0.6, "slippage_bps": 0.2, "net_bps": net, "pnl": net / 1e4, "equity_after": equity})


def test_deterioration_is_detected_diagnosed_and_sent_back_to_research(home, edge_bars):
    store, catalog, book, dbook = validated(home, edge_bars)
    run = deploy.start_paper(1, "Chandru", store, catalog, book, dbook, S, from_day="2022-03-01")
    deploy.step(run, store, catalog, book, dbook, S, log=QUIET)
    deploy.approve_live(1, "Chandru", None, book, dbook, S)
    losing_streak(dbook, run, trades=60)                                          # then the market stops cooperating
    lines = []
    report = review_deployment(run, store, catalog, book, dbook, S, now=AFTER, log=lines.append)

    assert report["verdict"] == "degraded" and any(a["kind"] == "degradation" and a["severity"] == "critical" for a in report["alerts"])
    paused = dbook.deployment(run)
    assert paused["status"] == "paused" and paused["status_reason"].startswith("monitoring:") and any("DEGRADED" in line for line in lines)
    diagnosis = report["diagnosis"]
    assert diagnosis["causes"] and all({"cause", "evidence"} <= set(c) for c in diagnosis["causes"]) and diagnosis["detected"]
    assert any("autotrader improve 1" in step for step in diagnosis["next_steps"]) and any("stage 01" in step for step in diagnosis["next_steps"])
    ticket = dbook.tickets(1)[0]
    assert ticket["id"] == report["ticket"] and ticket["diagnosis"]["causes"] == diagnosis["causes"]

    lesson = book.lessons(root_id=1)[-1]                                           # the research loop will read this
    assert lesson["area"] == "live" and lesson["outcome"] == "degraded" and lesson["discovery"].startswith("In deployment:")
    assert book.get(1)["status"] == "degraded"
    status = deploy.pipeline_status(1, book, dbook, S)
    assert status[4]["state"] == "failed"                                          # paper trading no longer counts as passed
    with pytest.raises(DeploymentBlocked, match="05 Paper trading"):
        deploy.go_live(1, "Chandru", "simulated", store, catalog, book, dbook, S)  # the earlier approval is not enough any more
    blocked = deploy.step(run, store, catalog, book, dbook, S, log=QUIET)
    assert blocked["filled"] == 0 and blocked["order"] is None                     # paused: no new orders


def test_diagnosis_names_the_likely_cause():
    row = {"id": 7, "spec": breakout_spec()}
    deployment = {"start_ts": "2022-03-01 00:00:00+00:00"}
    alerts = [("regime", "warning", "high-volatility days are 10% of the live period against 55% in validation: the market has changed character"),
              ("degradation", "critical", "expectancy is far short")]
    costly = diagnose(deployment, row, None, alerts, {}, {"average_cost_bps": 4.0, "assumed_cost_bps": 1.6}, {}, FxCosts(), S)
    assert [c["cause"] for c in costly["causes"]] == ["market change", "execution"] and "2.40 bps of edge" in costly["causes"][1]["evidence"]
    assert costly["detected"] == ["expectancy is far short"]
    unknown = diagnose(deployment, row, None, [("degradation", "critical", "x")], {}, {"average_cost_bps": 1.6, "assumed_cost_bps": 1.6}, {}, FxCosts(), S)
    assert [c["cause"] for c in unknown["causes"]] == ["unexplained"] and "overstated the edge" in unknown["causes"][0]["evidence"]


# ---- command line --------------------------------------------------------

def test_cli_walks_the_pipeline_and_refuses_to_go_live(capsys):
    assert main(["deploy", "status"]) == 0 and "No deployments" in capsys.readouterr().out
    assert main(["data", "ingest", "EURUSD", "--source", "synthetic_fx", "--start", "2021-01-04", "--end", "2022-06-30"]) == 0
    assert main(["develop", "EURUSD", "--agents", "rules", "--family", "breakout", "--hypothesis", "Overnight range breakouts continue into the London morning."]) == 0
    capsys.readouterr()
    assert main(["deploy", "check", "1"]) == 0
    out = capsys.readouterr().out
    assert "01 Backtest" in out and "FAIL" in out and "Stopped at 01 Backtest" in out and "07 Live execution" in out      # the CLI's generated data is pure noise
    assert main(["deploy", "paper", "1", "--by", "Chandru"]) == 1 and "has not passed 01 Backtest" in capsys.readouterr().err
    assert main(["deploy", "approve", "1", "--by", "Chandru"]) == 1 and "has not passed 01 Backtest" in capsys.readouterr().err
    assert main(["deploy", "live", "1", "--by", "Chandru"]) == 1 and "has not passed 01 Backtest" in capsys.readouterr().err
    assert main(["deploy", "status", "1"]) == 0 and "FAIL" in capsys.readouterr().out
    assert main(["deploy", "step"]) == 0 and "No deployments to step" in capsys.readouterr().out
    assert main(["deploy", "monitor"]) == 0 and "No deployments to monitor" in capsys.readouterr().out
    assert main(["deploy", "check", "99"]) == 1


def test_cli_takes_a_real_edge_to_the_approval_gate_and_stops_at_the_broker(capsys, monkeypatch):
    from autotrader import cli
    from autotrader.sources import SyntheticFxSource
    monkeypatch.setattr(cli, "make_source", lambda name, **options: SyntheticFxSource(seed=5, breakout_edge=0.04))
    monkeypatch.setattr(cli, "Settings", lambda: S)                               # let the replay stand in for weeks of real paper trading
    assert main(["data", "ingest", "EURUSD", "--source", "synthetic_fx", "--start", "2021-01-04", "--end", "2022-06-30"]) == 0
    assert main(["develop", "EURUSD", "--agents", "rules", "--family", "breakout", "--hypothesis", "Overnight range breakouts continue into the London morning."]) == 0
    capsys.readouterr()

    assert main(["deploy", "check", "1"]) == 0
    out = capsys.readouterr().out
    assert out.count("PASS") == 4 and "Every validation stage passed." in out
    assert main(["deploy", "approve", "1", "--by", "Chandru"]) == 1 and "05 Paper trading" in capsys.readouterr().err       # not before paper trading
    assert main(["deploy", "paper", "1", "--by", "Chandru", "--from-day", "2022-03-01"]) == 0
    assert "Paper deployment #1 started" in capsys.readouterr().out
    assert main(["deploy", "step"]) == 0
    assert "new fills" in capsys.readouterr().out
    assert main(["deploy", "log", "1"]) == 0
    log = capsys.readouterr().out
    assert "gross" in log and "cost 1.60" in log and "net" in log
    assert main(["deploy", "status"]) == 0 and "paper" in capsys.readouterr().out
    assert main(["deploy", "approve", "1", "--by", "Chandru", "--note", "Evidence reviewed."]) == 0
    approved = capsys.readouterr().out
    assert "approved for live execution by Chandru" in approved and "04 Monte Carlo" in approved and "05 Paper trading" in approved
    assert main(["deploy", "status", "1"]) == 0
    status = capsys.readouterr().out
    assert status.count("PASS") == 6 and "approved by Chandru" in status
    assert main(["deploy", "live", "1", "--by", "Chandru"]) == 1
    assert "no live broker adapter is installed" in capsys.readouterr().err
    assert main(["deploy", "pause", "1", "--by", "Chandru", "--reason", "review"]) == 0
    assert main(["deploy", "resume", "1", "--by", "Chandru"]) == 0
    assert main(["deploy", "stop", "1", "--by", "Chandru"]) == 0
    capsys.readouterr()
    assert main(["deploy", "step", "1"]) == 1 and "stopped" in capsys.readouterr().err
