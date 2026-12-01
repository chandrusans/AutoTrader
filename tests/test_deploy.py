"""Approval gate, paper trading ledger, loss limits and monitoring."""

import numpy as np
import pandas as pd
import pytest

from autotrader import paper
from autotrader.backtest import run_backtest
from autotrader.cli import main
from autotrader.config import kill_switch_path
from autotrader.data import MarketData
from autotrader.monitor import review
from autotrader.validation import evaluate
from tests.conftest import make_spec

DATASET = {"provider": "synthetic", "symbols": [], "start": "2012-01-01"}


@pytest.fixture
def validated(registry, data, spec, settings):
    result = evaluate(spec, data, settings, 1)
    assert result.status == "validated"
    return registry.record(result, None, "synthetic-test", "baseline")


@pytest.fixture
def deployed(registry, validated):
    paper.approve(registry, validated, "Chandru", "looks sound")
    return paper.deploy(registry, validated, 100_000, DATASET)


def returns_of(registry, deployment_id) -> pd.Series:
    curve = registry.equity_curve(deployment_id)
    equity = pd.Series([100_000.0] + [row["equity"] for row in curve], index=[None] + [row["date"] for row in curve])
    return equity.pct_change().dropna()


# ---- approval gate ------------------------------------------------------

def test_cannot_deploy_without_approval(registry, validated):
    with pytest.raises(paper.DeploymentError, match="approved by a person"):
        paper.deploy(registry, validated, 100_000, DATASET)


def test_cannot_approve_a_rejected_strategy(registry, noise, spec, settings):
    rejected = registry.record(evaluate(spec, noise, settings, 1), None, "synthetic-test", "baseline")
    with pytest.raises(paper.DeploymentError, match="only a validated strategy"):
        paper.approve(registry, rejected, "Chandru")


def test_approval_needs_a_name(registry, validated):
    with pytest.raises(paper.DeploymentError):
        paper.approve(registry, validated, "  ")


def test_approval_is_recorded(registry, validated, deployed):
    approval = registry.approval(validated)
    assert approval["approved_by"] == "Chandru" and approval["note"] == "looks sound"
    assert registry.get(validated)["status"] == "deployed"
    assert registry.deployment(deployed)["mode"] == "paper"


# ---- paper ledger -------------------------------------------------------

def test_paper_replay_tracks_the_backtest(registry, deployed, data, spec, settings):
    start = "2020-01-01"
    reports = paper.step(registry, deployed, data, settings, start=start, log=lambda _: None)
    assert len(reports) == (data.dates >= start).sum()

    live = returns_of(registry, deployed)
    backtest = run_backtest(spec, data, settings.costs, settings.risk, "SPY").returns.loc[start:]
    backtest.index = [str(d.date()) for d in backtest.index]
    # The ledger starts flat, so compare from the first day both hold positions.
    common = live.index[2:]
    assert np.corrcoef(live[common], backtest[common])[0, 1] > 0.99
    assert (1 + live[common]).prod() == pytest.approx((1 + backtest[common]).prod(), rel=0.02)


def test_step_is_idempotent_and_incremental(registry, deployed, data, settings):
    early = data.head(len(data) - 5)
    first = paper.step(registry, deployed, early, settings, start="2021-06-01", log=lambda _: None)
    assert paper.step(registry, deployed, early, settings, log=lambda _: None) == []
    more = paper.step(registry, deployed, data, settings, log=lambda _: None)
    assert len(more) == 5 and more[0]["date"] > first[-1]["date"]


def test_ledger_accounts_add_up(registry, deployed, data, settings):
    paper.step(registry, deployed, data, settings, start="2021-01-01", log=lambda _: None)
    deployment = registry.deployment(deployed)
    positions = registry.positions(deployed)
    last = data.dates[-1]
    equity = deployment["cash"] + sum(q * data.close.at[last, s] for s, q in positions.items())
    assert equity == pytest.approx(registry.equity_curve(deployed)[-1]["equity"])
    assert deployment["cash"] >= -1e-6 and all(q > 0 for q in positions.values())
    spent = sum(f["shares"] * f["price"] + f["cost"] for f in registry.fills(deployed))
    assert deployment["cash"] == pytest.approx(100_000 - spent)


def test_a_day_still_trading_is_not_stepped(registry, deployed, data, settings):
    last = data.dates[-1]
    midday = pd.Timestamp(f"{last:%Y-%m-%d} 12:00", tz="America/New_York")
    assert paper.last_closed_day(midday) == last - pd.Timedelta(days=1)
    assert paper.last_closed_day(midday.replace(hour=16, minute=30)) == last
    assert paper.last_closed_day(pd.Timestamp(f"{last:%Y-%m-%d} 21:45", tz="UTC")) == last          # 16:45 in New York
    paper.step(registry, deployed, data, settings, start=str(data.dates[-5].date()), log=lambda _: None, now=midday)
    assert registry.deployment(deployed)["last_date"] == str(data.dates[-2].date())               # the half-formed day waits
    done = paper.step(registry, deployed, data, settings, log=lambda _: None, now=midday.replace(hour=17))
    assert len(done) == 1 and registry.deployment(deployed)["last_date"] == str(last.date())


def test_first_step_without_a_start_date_only_decides_targets(registry, deployed, data, settings):
    reports = paper.step(registry, deployed, data, settings, log=lambda _: None)
    assert len(reports) == 1 and reports[0]["fills"] == 0 and reports[0]["equity"] == 100_000
    assert registry.deployment(deployed)["pending"] is not None


def test_kill_switch_blocks_orders(registry, deployed, data, settings):
    kill_switch_path().write_text("stop")
    reports = paper.step(registry, deployed, data, settings, start="2021-11-01", log=lambda _: None)
    assert sum(r["fills"] for r in reports) == 0
    assert any("kill switch" in r["note"] for r in reports)
    assert registry.positions(deployed) == {}


def test_daily_loss_limit_pauses_and_flattens(registry, deployed, data, settings):
    crash_day = data.dates[data.dates >= "2021-03-01"][20]
    crashed = {}
    for field in ("open", "high", "low", "close", "volume"):
        frame = getattr(data, field).copy()
        if field != "volume":
            frame.loc[frame.index >= crash_day] *= 0.7       # every asset gaps down 30% and stays there
        crashed[field] = frame
    lines = []
    paper.step(registry, deployed, MarketData(**crashed), settings, start="2021-03-01", log=lines.append)

    deployment = registry.deployment(deployed)
    assert deployment["status"] == "paused" and "daily loss" in deployment["status_reason"]
    assert any("PAUSED" in line for line in lines)
    assert registry.positions(deployed) == {}                # closed at the next open
    assert registry.equity_curve(deployed)[-1]["exposure"] == 0.0

    with pytest.raises(paper.DeploymentError):
        paper.resume(registry, deployed, "")
    paper.resume(registry, deployed, "Chandru")
    assert registry.deployment(deployed)["status"] == "active"


def test_stopped_deployments_cannot_be_stepped(registry, deployed, validated, data, settings):
    paper.stop(registry, deployed, "no longer wanted")
    assert registry.get(validated)["status"] == "retired"
    with pytest.raises(paper.DeploymentError, match="stopped"):
        paper.step(registry, deployed, data, settings)


# ---- monitoring ---------------------------------------------------------

def test_monitor_waits_for_enough_days(registry, deployed, data, settings):
    paper.step(registry, deployed, data, settings, log=lambda _: None)
    assert review(registry, deployed, settings)["verdict"] == "too_early"


def test_monitor_on_track_for_a_faithful_replay(registry, deployed, data, settings):
    paper.step(registry, deployed, data, settings, start="2020-06-01", log=lambda _: None)
    report = review(registry, deployed, settings)
    assert report["verdict"] in {"on_track", "watch"}
    assert registry.deployment(deployed)["status"] == "active"
    assert report["days"] > 300 and "shortfall_z" in report


def test_monitor_pauses_a_degraded_strategy_and_feeds_research(registry, deployed, data, settings):
    """A paper book that loses steadily should be flagged, paused, and reported to the next research round."""
    equity = 100_000.0
    for day in pd.bdate_range("2022-01-03", periods=40):
        equity *= 0.994                                      # 0.6% a day, far outside the backtest's range
        registry.save_day(deployed, str(day.date()), equity, {}, [], equity, 1.0, None, None)

    report = review(registry, deployed, settings)
    assert report["shortfall_z"] < -2.5
    assert report["verdict"] == "degraded"
    assert registry.deployment(deployed)["status"] == "paused"
    feedback = registry.live_feedback("synthetic-test")
    assert feedback and feedback[0]["paper_trading_verdict"] == "degraded" and feedback[0]["findings"]
    assert registry.research_context("synthetic-test")["live_feedback"] == feedback


# ---- command line -------------------------------------------------------

def test_cli_full_cycle(capsys):
    dataset = ["--provider", "synthetic", "--start", "2012-01-01"]
    assert main(["research", *dataset, "--proposer", "baseline", "--iterations", "1", "--per-iteration", "5", "--seed", "1"]) == 0
    out = capsys.readouterr().out
    assert "passed every gate" in out and "PASS" in out
    winner = int(out.split("PASS   #")[1].split()[0])

    assert main(["leaderboard"]) == 0 and "validated" in capsys.readouterr().out
    assert main(["show", str(winner)]) == 0 and "Gates:" in capsys.readouterr().out
    assert main(["paper", "deploy", str(winner), *dataset]) == 1                    # not approved yet
    assert "must be approved" in capsys.readouterr().err
    assert main(["approve", str(winner), "--by", "Chandru"]) == 0
    assert main(["paper", "deploy", str(winner), *dataset]) == 0
    assert main(["paper", "step", "1", "--start-date", "2024-01-01", "--no-refresh"]) == 0
    assert main(["paper", "status"]) == 0 and "active" in capsys.readouterr().out
    assert main(["monitor"]) == 0 and "fed to the research agent" in capsys.readouterr().out
    assert main(["kill-switch", "on"]) == 0 and kill_switch_path().exists()
    assert main(["kill-switch", "off"]) == 0 and not kill_switch_path().exists()
    assert main(["show", "9999"]) == 1
