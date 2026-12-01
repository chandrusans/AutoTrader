"""From research to live trading, with control. A strategy must earn its place in production.

    01 Backtest          in-sample gates on the training days
    02 Out-of-sample     one look at unseen data
    03 Walk-forward      repeated validation across periods
    04 Monte Carlo       resampling, execution stress, random entries
    05 Paper trading     simulated execution on market data as it arrives
    06 Human approval    a named person signs off, with the evidence in front of them
    07 Live execution    controlled: risk limits, kill switch, monitoring

Each stage must pass before the next can start, and the evidence for each is
stored. Approval is tied to the exact rules approved: a changed strategy starts
again at stage 01.

Stage 07 stops at the broker boundary. Orders are generated, risk-checked and
handed to a broker object; the only broker in this package is a simulated one,
so nothing here can place a real order.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from .calendars import bar_length
from .config import Settings, kill_switch_path
from .dataset import build_dataset
from .develop import StrategyBook
from .experiments import Candidate, assess, load_market
from .improve import revalidate
from .oanda import OandaError, OandaPracticeBroker
from .pipeline import load_validated
from .robustness import monte_carlo, walk_forward
from .rule_backtest import FxCosts, backtest_rules, breakdowns, weak_periods
from .rule_engine import run_rules
from .rulespec import clock
from .store import BarStore, Catalog

STAGES = ("backtest", "out_of_sample", "walk_forward", "monte_carlo", "paper_trading", "human_approval", "live_execution")
STAGE_TITLES = {"backtest": "01 Backtest", "out_of_sample": "02 Out-of-sample", "walk_forward": "03 Walk-forward", "monte_carlo": "04 Monte Carlo",
                "paper_trading": "05 Paper trading", "human_approval": "06 Human approval", "live_execution": "07 Live execution"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS stage_results (
    strategy_id INTEGER NOT NULL, stage TEXT NOT NULL, spec_hash TEXT NOT NULL, passed INTEGER NOT NULL,
    created_at TEXT NOT NULL, result_json TEXT NOT NULL, PRIMARY KEY (strategy_id, stage)
);
CREATE TABLE IF NOT EXISTS rule_deployments (
    id INTEGER PRIMARY KEY AUTOINCREMENT, strategy_id INTEGER NOT NULL, mode TEXT NOT NULL, broker TEXT NOT NULL,
    status TEXT NOT NULL, status_reason TEXT, created_at TEXT NOT NULL, started_by TEXT NOT NULL,
    start_ts TEXT NOT NULL, active_from TEXT NOT NULL, paused_at TEXT, equity_start REAL NOT NULL,
    last_step_at TEXT, last_bar_ts TEXT, position_json TEXT
);
CREATE TABLE IF NOT EXISTS execution_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, deployment_id INTEGER NOT NULL, status TEXT NOT NULL,
    entry_time TEXT NOT NULL, exit_time TEXT, direction INTEGER NOT NULL, size REAL NOT NULL,
    entry_price REAL, exit_price REAL, exit_reason TEXT, gross_bps REAL, spread_bps REAL, commission_bps REAL,
    slippage_bps REAL, net_bps REAL, pnl REAL, equity_after REAL, logged_at TEXT NOT NULL,
    UNIQUE (deployment_id, entry_time)
);
CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT, deployment_id INTEGER NOT NULL, created_at TEXT NOT NULL, bar_ts TEXT NOT NULL,
    action TEXT NOT NULL, direction INTEGER NOT NULL, size REAL, stop REAL, target REAL, status TEXT NOT NULL, detail TEXT,
    UNIQUE (deployment_id, bar_ts, action)
);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, deployment_id INTEGER NOT NULL, created_at TEXT NOT NULL,
    kind TEXT NOT NULL, severity TEXT NOT NULL, message TEXT NOT NULL, detail_json TEXT
);
CREATE TABLE IF NOT EXISTS live_approvals (
    id INTEGER PRIMARY KEY AUTOINCREMENT, strategy_id INTEGER NOT NULL, spec_hash TEXT NOT NULL,
    approved_by TEXT NOT NULL, approved_at TEXT NOT NULL, note TEXT, evidence_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS research_tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT, deployment_id INTEGER NOT NULL, strategy_id INTEGER NOT NULL,
    created_at TEXT NOT NULL, diagnosis_json TEXT NOT NULL
);
"""


class DeploymentBlocked(RuntimeError):
    """A stage of the deployment pipeline refused to proceed."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SimulatedBroker:
    """Fills that exist only in the execution log. This is the only broker this package contains."""

    name, live = "simulated", False

    def __init__(self, costs: FxCosts) -> None:
        self.costs = costs

    def submit(self, intent: dict) -> str:
        return "simulated"

    def fill(self, trade: pd.Series) -> dict:
        costs = self.costs
        return {"spread_bps": costs.spread_bps, "commission_bps": 2 * costs.commission_bps_per_side, "slippage_bps": 2 * costs.slippage_bps_per_side}


# A broker with live = True is the only thing stage 07 accepts, and none is registered here. The OANDA entry is a
# practice account: real orders, virtual money, usable for stage 05 only.
BROKERS: dict[str, type] = {"simulated": SimulatedBroker, "oanda_practice": OandaPracticeBroker}


class DeploymentBook:
    def __init__(self, path: str | Path) -> None:
        self.db = sqlite3.connect(str(path))
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA)
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    # ---- stage evidence ----
    def record_stage(self, strategy_id: int, stage: str, spec_hash: str, passed: bool, result: dict) -> None:
        self.db.execute("INSERT OR REPLACE INTO stage_results (strategy_id, stage, spec_hash, passed, created_at, result_json) VALUES (?, ?, ?, ?, ?, ?)",
                        (strategy_id, stage, spec_hash, int(passed), _now(), json.dumps(result, default=str)))
        self.db.commit()

    def stage(self, strategy_id: int, stage: str) -> dict | None:
        row = self.db.execute("SELECT * FROM stage_results WHERE strategy_id = ? AND stage = ?", (strategy_id, stage)).fetchone()
        if row is None:
            return None
        return {"stage": stage, "passed": bool(row["passed"]), "spec_hash": row["spec_hash"], "created_at": row["created_at"], "result": json.loads(row["result_json"])}

    def clear_stages(self, strategy_id: int, stages: tuple[str, ...]) -> None:
        self.db.execute(f"DELETE FROM stage_results WHERE strategy_id = ? AND stage IN ({','.join('?' * len(stages))})", (strategy_id, *stages))
        self.db.commit()

    # ---- deployments ----
    def create_deployment(self, strategy_id: int, mode: str, broker: str, by: str, start_ts: str, equity: float) -> int:
        cursor = self.db.execute("INSERT INTO rule_deployments (strategy_id, mode, broker, status, created_at, started_by, start_ts, active_from, equity_start)"
                                 " VALUES (?, ?, ?, 'active', ?, ?, ?, ?, ?)", (strategy_id, mode, broker, _now(), by, start_ts, start_ts, equity))
        self.db.commit()
        return int(cursor.lastrowid)

    def deployment(self, deployment_id: int) -> dict:
        row = self.db.execute("SELECT * FROM rule_deployments WHERE id = ?", (deployment_id,)).fetchone()
        if row is None:
            raise KeyError(f"no deployment with id {deployment_id}")
        item = dict(row)
        position = item.pop("position_json")
        item["position"] = json.loads(position) if position else None
        return item

    def deployments(self, strategy_id: int | None = None, mode: str | None = None) -> list[dict]:
        rows = self.db.execute("SELECT id FROM rule_deployments ORDER BY id").fetchall()
        items = [self.deployment(r["id"]) for r in rows]
        return [i for i in items if (strategy_id is None or i["strategy_id"] == strategy_id) and (mode is None or i["mode"] == mode)]

    def update_deployment(self, deployment_id: int, **fields) -> None:
        if "position" in fields:
            fields["position_json"] = json.dumps(fields.pop("position"), default=str)
        columns = ", ".join(f"{name} = ?" for name in fields)
        self.db.execute(f"UPDATE rule_deployments SET {columns} WHERE id = ?", (*fields.values(), deployment_id))
        self.db.commit()

    # ---- execution log, orders, alerts ----
    def log_execution(self, deployment_id: int, row: dict) -> None:
        columns = ["status", "entry_time", "exit_time", "direction", "size", "entry_price", "exit_price", "exit_reason", "gross_bps",
                   "spread_bps", "commission_bps", "slippage_bps", "net_bps", "pnl", "equity_after"]
        self.db.execute(f"INSERT OR IGNORE INTO execution_log (deployment_id, {', '.join(columns)}, logged_at) VALUES (?, {', '.join('?' * len(columns))}, ?)",
                        (deployment_id, *[row.get(c) for c in columns], _now()))
        self.db.commit()

    def executions(self, deployment_id: int, status: str | None = "filled") -> list[dict]:
        rows = self.db.execute("SELECT * FROM execution_log WHERE deployment_id = ? ORDER BY entry_time", (deployment_id,)).fetchall()
        return [dict(r) for r in rows if status is None or r["status"] == status]

    def log_order(self, deployment_id: int, bar_ts: str, intent: dict, status: str) -> bool:
        cursor = self.db.execute("INSERT OR IGNORE INTO orders (deployment_id, created_at, bar_ts, action, direction, size, stop, target, status, detail) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                 (deployment_id, _now(), bar_ts, intent["action"], intent["direction"], intent.get("size"), intent.get("stop"), intent.get("target"), status, intent.get("detail")))
        self.db.commit()
        return cursor.rowcount > 0

    def claim_order(self, deployment_id: int, bar_ts: str, action: str, direction: int) -> int | None:
        """Reserve the one order allowed for this bar and action. None means it was already handled, so nothing is sent twice."""
        cursor = self.db.execute("INSERT OR IGNORE INTO orders (deployment_id, created_at, bar_ts, action, direction, status) VALUES (?, ?, ?, ?, ?, 'pending')",
                                 (deployment_id, _now(), bar_ts, action, direction))
        self.db.commit()
        return int(cursor.lastrowid) if cursor.rowcount else None

    def finish_order(self, order_id: int, status: str, detail: dict) -> None:
        self.db.execute("UPDATE orders SET status = ?, size = ?, stop = ?, target = ?, detail = ? WHERE id = ?",
                        (status, detail.get("requested_units") or detail.get("units"), detail.get("stop"), detail.get("target"), json.dumps(detail, default=str), order_id))
        self.db.commit()

    def orders(self, deployment_id: int) -> list[dict]:
        return [dict(r) for r in self.db.execute("SELECT * FROM orders WHERE deployment_id = ? ORDER BY id", (deployment_id,))]

    def alert(self, deployment_id: int, kind: str, severity: str, message: str, detail: dict | None = None) -> None:
        self.db.execute("INSERT INTO alerts (deployment_id, created_at, kind, severity, message, detail_json) VALUES (?, ?, ?, ?, ?, ?)",
                        (deployment_id, _now(), kind, severity, message, json.dumps(detail or {}, default=str)))
        self.db.commit()

    def alerts(self, deployment_id: int | None = None) -> list[dict]:
        query, args = "SELECT * FROM alerts", []
        if deployment_id is not None:
            query, args = query + " WHERE deployment_id = ?", [deployment_id]
        return [dict(r) for r in self.db.execute(query + " ORDER BY id", args)]

    # ---- approval and tickets ----
    def approve(self, strategy_id: int, spec_hash: str, by: str, note: str | None, evidence: dict) -> None:
        self.db.execute("INSERT INTO live_approvals (strategy_id, spec_hash, approved_by, approved_at, note, evidence_json) VALUES (?, ?, ?, ?, ?, ?)",
                        (strategy_id, spec_hash, by, _now(), note, json.dumps(evidence, default=str)))
        self.db.commit()

    def approval(self, strategy_id: int, spec_hash: str) -> dict | None:
        row = self.db.execute("SELECT * FROM live_approvals WHERE strategy_id = ? AND spec_hash = ? ORDER BY id DESC LIMIT 1", (strategy_id, spec_hash)).fetchone()
        return dict(row) if row else None

    def open_ticket(self, deployment_id: int, strategy_id: int, diagnosis: dict) -> int:
        cursor = self.db.execute("INSERT INTO research_tickets (deployment_id, strategy_id, created_at, diagnosis_json) VALUES (?, ?, ?, ?)",
                                 (deployment_id, strategy_id, _now(), json.dumps(diagnosis, default=str)))
        self.db.commit()
        return int(cursor.lastrowid)

    def tickets(self, strategy_id: int | None = None) -> list[dict]:
        out = []
        for row in self.db.execute("SELECT * FROM research_tickets ORDER BY id"):
            item = dict(row)
            item["diagnosis"] = json.loads(item.pop("diagnosis_json"))
            if strategy_id is None or item["strategy_id"] == strategy_id:
                out.append(item)
        return out


# ---- stages 01 to 04 -----------------------------------------------------------

_SHOW = ("net_return", "profit_factor", "max_drawdown", "expectancy_bps", "t_stat", "trades", "win_rate")


def check_pipeline(strategy_id: int, store: BarStore, catalog: Catalog, book: StrategyBook, dbook: DeploymentBook, settings: Settings,
                   costs: FxCosts = FxCosts(), log: Callable[[str], None] = print) -> list[dict]:
    """Run the validation stages in order, stopping at the first that fails. Returns where the strategy stands."""
    row = book.get(strategy_id)
    if row["status"] == "rejected":
        raise DeploymentBlocked(f"strategy {strategy_id} was rejected in code review; it cannot enter the deployment pipeline")
    spec, spec_hash = row["spec"], row["spec"].spec_hash()
    dataset, train, _, described = load_market(row["symbol"], row["timeframe"], store, catalog, settings)

    def report(stage: str, passed: bool, result: dict) -> bool:
        dbook.record_stage(strategy_id, stage, spec_hash, passed, result)
        failed = [g["name"].replace("_", " ") for g in result.get("gates", []) if not g["passed"]]
        log(f"{STAGE_TITLES[stage]}: {'PASS' if passed else 'FAIL'}  {result.get('summary', '')}" + (f"  [fails {', '.join(failed)}]" if failed else ""))
        return passed

    dbook.clear_stages(strategy_id, ("backtest", "walk_forward", "monte_carlo"))      # recomputed every time; the unseen look is not

    # 01 Backtest: the in-sample gates, with the luck hurdle for everything tried on this market.
    candidate = Candidate(spec, strategy_id, None, None, backtest_rules(spec, train, costs))
    compared = len(book.evaluated_ids(row["symbol"], row["timeframe"]) | {strategy_id})
    _, hurdle = assess([candidate], train, costs, settings.evaluation, compared)
    m = candidate.metrics
    in_sample = {"metrics": {k: m.get(k) for k in _SHOW}, "gates": [{**g, "name": g["name"]} for g in candidate.gates], "t_hurdle": round(hurdle, 2),
                 "trade_std_bps": float(candidate.backtest.trades["net_bps"].std()) if m["trades"] > 1 else None,
                 "weak_periods": candidate.weak, "training_days": described["days"],
                 "summary": f"{m['trades']} trades, {(m.get('expectancy_bps') or 0):+.2f} bps a trade, net {m['net_return']:+.1%}, profit factor {m.get('profit_factor')}"}
    if not report("backtest", candidate.verdict == "candidate", in_sample):
        return pipeline_status(strategy_id, book, dbook, settings)

    # 02 Out-of-sample: the line's one look at unseen data.
    root = book.root_of(strategy_id)
    look = book.holdout_look(root)
    if look is None:
        outcome = revalidate(candidate, dataset, described["holdout_first_day"], costs, settings)
        book.record_holdout_look(root, strategy_id, outcome["passed"], outcome)
        book.set_status(strategy_id, "validated" if outcome["passed"] else "failed_out_of_sample", row["evaluation"])
    elif look["strategy_id"] == strategy_id:
        outcome = look["result"]
    else:
        outcome = {"passed": False, "gates": [{"name": "one_look", "passed": False, "value": look["strategy_id"], "needed": strategy_id,
                                              "detail": "this line's one look at the unseen data was used by another version"}], "unseen": {}}
    unseen = outcome.get("unseen", {})
    outcome["summary"] = (f"{unseen.get('trades')} unseen trades, {(unseen.get('expectancy_bps') or 0):+.2f} bps a trade, net {(unseen.get('net_return') or 0):+.1%}"
                          if unseen else f"the unseen data was already used by strategy #{look['strategy_id']}")
    if not report("out_of_sample", outcome["passed"], outcome):
        return pipeline_status(strategy_id, book, dbook, settings)

    # 03 Walk-forward, over the whole history now that the unseen part has been looked at.
    forward = walk_forward(spec, dataset, costs, settings.deploy)
    rolled = forward["walk_forward"]
    forward["summary"] = (f"{sum((f['expectancy_bps'] or 0) > 0 for f in forward['folds'])} of {len(forward['folds'])} periods profitable, "
                          f"{(rolled['expectancy_bps'] or 0):+.2f} bps a trade out of sample, efficiency {forward['efficiency']}")
    if not report("walk_forward", forward["passed"], forward):
        return pipeline_status(strategy_id, book, dbook, settings)

    # 04 Monte Carlo on the full history.
    full = backtest_rules(spec, dataset, costs)
    carlo = monte_carlo(full, dataset, settings.deploy, seed=int(spec_hash[:8], 16))
    carlo["expected"] = {"expectancy_bps": full.metrics.get("expectancy_bps"), "win_rate": full.metrics.get("win_rate"),
                         "trade_std_bps": float(full.trades["net_bps"].std()) if len(full.trades) > 1 else None,
                         "weak_periods": weak_periods(breakdowns(full.trades)),
                         "high_vol_share_of_days": float((dataset.days["vol_regime"] == "high").sum() / max((dataset.days["vol_regime"] != "unknown").sum(), 1))}
    if "resampled" in carlo:
        carlo["summary"] = (f"worst 5% of resampled histories: net {carlo['resampled']['net_return_p5']:+.1%}, drawdown {carlo['resampled']['drawdown_p95']:.1%}; "
                            f"beats {carlo['random_entries']['share_of_random_versions_beaten']:.0%} of random-entry versions")
    report("monte_carlo", carlo["passed"], carlo)
    return pipeline_status(strategy_id, book, dbook, settings)


def paper_progress(deployment: dict, dbook: DeploymentBook, settings: Settings) -> dict:
    """Has the paper run gone on long enough, with enough trades, without being stopped for cause?"""
    cfg = settings.deploy
    everything = dbook.executions(deployment["id"])
    start, last = pd.Timestamp(deployment["start_ts"]), pd.Timestamp(deployment["last_bar_ts"] or deployment["start_ts"])
    created = pd.Timestamp(deployment["created_at"])
    replayed = start < created and not cfg.paper_counts_replay          # history replayed at start-up is a backtest, not paper trading
    counted_from = max(start, created) if replayed else start
    fills = [f for f in everything if pd.Timestamp(f["entry_time"]) >= counted_from]
    days = int(len(pd.bdate_range(counted_from.date(), last.date())) - 1) if last > counted_from else 0
    equity = everything[-1]["equity_after"] if everything else 1.0
    degraded = deployment["status"] != "active" and "monitoring" in (deployment["status_reason"] or "")
    gates = [{"name": "days", "passed": days >= cfg.paper_min_days, "value": days, "needed": cfg.paper_min_days, "detail": "business days of paper trading"},
             {"name": "trades", "passed": len(fills) >= cfg.paper_min_trades, "value": len(fills), "needed": cfg.paper_min_trades, "detail": "paper trades filled"},
             {"name": "not_degraded", "passed": not degraded and deployment["status"] != "stopped", "value": deployment["status"], "needed": "active",
              "detail": "the deployment has not been paused by monitoring or stopped"}]
    return {"passed": all(g["passed"] for g in gates), "gates": gates, "deployment_id": deployment["id"], "trades": len(fills), "days": days,
            "net_return": equity - 1.0, "replayed": replayed,
            "summary": f"deployment #{deployment['id']}: {days} days, {len(fills)} trades, net {equity - 1.0:+.2%}, {deployment['status']}"
                       + (f" (history replayed before {str(created)[:10]} does not count)" if replayed else "")}


def pipeline_status(strategy_id: int, book: StrategyBook, dbook: DeploymentBook, settings: Settings) -> list[dict]:
    """All seven stages: passed, failed, or not yet reached."""
    row = book.get(strategy_id)
    spec_hash = row["spec"].spec_hash()
    out, blocked = [], False
    for stage in STAGES:
        entry = {"stage": stage, "title": STAGE_TITLES[stage], "state": "pending", "summary": "", "result": None}
        if stage in ("backtest", "out_of_sample", "walk_forward", "monte_carlo"):
            stored = dbook.stage(strategy_id, stage)
            if stored and stored["spec_hash"] == spec_hash:
                entry.update(state="passed" if stored["passed"] else "failed", summary=stored["result"].get("summary", ""), result=stored["result"])
        elif stage == "paper_trading":
            runs = dbook.deployments(strategy_id, "paper")
            if runs:
                progress = paper_progress(runs[-1], dbook, settings)
                entry.update(state="passed" if progress["passed"] else ("failed" if runs[-1]["status"] != "active" else "running"), summary=progress["summary"], result=progress)
        elif stage == "human_approval":
            approval = dbook.approval(strategy_id, spec_hash)
            if approval:
                entry.update(state="passed", summary=f"approved by {approval['approved_by']} on {approval['approved_at'][:10]}" + (f": {approval['note']}" if approval["note"] else ""))
        else:
            live = dbook.deployments(strategy_id, "live")
            if live:
                entry.update(state="running" if live[-1]["status"] == "active" else "failed", summary=f"deployment #{live[-1]['id']} is {live[-1]['status']}")
        if blocked and entry["state"] == "pending":
            entry["state"] = "blocked"
        if entry["state"] not in ("passed",):
            blocked = True
        out.append(entry)
    return out


def _require(strategy_id: int, upto: str, book: StrategyBook, dbook: DeploymentBook, settings: Settings) -> None:
    for entry in pipeline_status(strategy_id, book, dbook, settings):
        if entry["stage"] == upto:
            return
        if entry["state"] != "passed":
            raise DeploymentBlocked(f"strategy {strategy_id} has not passed {entry['title']} ({entry['state']}); a strategy must earn each stage in order")


# ---- 05 paper trading and 07 execution: the same machinery ---------------------

def start_paper(strategy_id: int, by: str, store: BarStore, catalog: Catalog, book: StrategyBook, dbook: DeploymentBook, settings: Settings,
                from_day: str | None = None, equity: float = 100_000.0, broker: str = "simulated") -> int:
    """Begin paper trading a strategy that has passed stages 01 to 04, on the simulated broker or a practice account."""
    if not by or not by.strip():
        raise DeploymentBlocked("starting a deployment needs the name of the person responsible")
    _require(strategy_id, "paper_trading", book, dbook, settings)
    if any(d["status"] == "active" for d in dbook.deployments(strategy_id, "paper")):
        raise DeploymentBlocked(f"strategy {strategy_id} already has an active paper deployment")
    row = book.get(strategy_id)
    adapter = BROKERS.get(broker)
    if adapter is None or getattr(adapter, "live", False):
        raise DeploymentBlocked(f"'{broker}' is not a paper broker; choose from " + ", ".join(n for n, b in BROKERS.items() if not getattr(b, "live", False)))
    note = None
    if getattr(adapter, "practice", False):
        if row["spec"].risk.trail_atr is not None:
            raise DeploymentBlocked("this strategy uses a trailing stop, which the practice-account adapter cannot place yet; use the simulated broker")
        if from_day:
            raise DeploymentBlocked("a practice-account deployment cannot replay history; it starts from now")
        try:
            account = adapter(FxCosts()).account()
        except OandaError as error:
            raise DeploymentBlocked(f"could not connect to the practice account: {error}") from error
        note = f"practice account {account.get('alias') or account.get('id')} connected: value {account['nav']:,.2f} {account['currency']}"
    bars, _ = load_validated(row["symbol"], store, catalog)
    start = pd.Timestamp(from_day, tz="Europe/London").tz_convert("UTC") if from_day else bars.index[-1]
    deployment_id = dbook.create_deployment(strategy_id, "paper", broker, by.strip(), str(start), float(equity))
    if note:
        dbook.alert(deployment_id, "health", "info", note, {"nav": account["nav"], "currency": account["currency"]})
    return deployment_id


def _intent(state: dict, spec) -> dict | None:
    """What the strategy wants done at the next bar's open."""
    risk = spec.risk
    if state.get("enter_next_open"):
        direction, price, atr = state["enter_next_open"], state.get("close"), state.get("atr")
        distance = (risk.stop.value * atr if risk.stop.type == "atr" and atr else risk.stop.value * price if risk.stop.type == "percent" else None)
        size = min(risk.risk_per_trade / (distance / price), risk.max_leverage) if distance and price else None
        reward = None
        if risk.target and distance:
            reward = (risk.target.value * atr if risk.target.type == "atr" and atr else risk.target.value * price if risk.target.type == "percent"
                      else risk.target.value * distance if risk.target.type == "r" else None)
        return {"action": "enter", "direction": direction, "size": size, "stop": price - direction * distance if distance else None, "target": None,
                "stop_distance": distance, "target_distance": reward,
                "detail": "market order at the next open; stop and size are estimates until the fill price is known"}
    if state.get("exit_next_open"):
        return {"action": "exit", "direction": -state["position"], "size": state.get("size"), "stop": None, "target": None, "detail": "close the position at the next open"}
    return None


def _exit_due(state: dict, spec, step: pd.Timedelta) -> bool:
    """Will the open position be closed at the next bar's open: by a signal, the time exit or the bar limit?"""
    if not state.get("position"):
        return False
    if state.get("exit_next_open"):
        return True
    risk = spec.risk
    coming = (pd.Timestamp(state["bar"]) + step).tz_convert("Europe/London")
    if risk.time_exit:
        entered = pd.Timestamp(state["entry_time"]).tz_convert("Europe/London")
        if coming.date() != entered.date() or coming.hour * 60 + coming.minute >= clock(risk.time_exit):
            return True
    return bool(risk.max_bars and state.get("bars_held", 0) >= risk.max_bars)


def _mirror_practice(deployment: dict, row: dict, bars: pd.DataFrame, broker, dbook: DeploymentBook, settings: Settings,
                     killed: bool, halted: bool, now, log: Callable[[str], None]) -> dict:
    """Bring the practice account into line with the strategy, on bars fresh enough to act on.

    The strategy's position is worked out on stored bars topped up with the
    broker's latest completed candles. The account is then made to match: a
    position the strategy no longer holds is closed, and a new one is opened
    only on an entry signal from the bar that has just closed. At most one
    order per bar and action is ever sent, however often this runs.
    """
    cfg, spec = settings.deploy, row["spec"]
    symbol, deployment_id = row["symbol"], deployment["id"]
    step_length = bar_length(row["timeframe"])
    now = pd.Timestamp(now) if now is not None else pd.Timestamp(datetime.now(timezone.utc))
    outcome: dict = {"action": None, "status": "nothing to do"}
    if now - bars.index[-1] > pd.Timedelta(days=cfg.max_top_up_days):
        message = f"stored market data ends {str(bars.index[-1])[:16]}, more than {cfg.max_top_up_days:g} days ago; run 'autotrader data update' before stepping a practice deployment"
        dbook.alert(deployment_id, "health", "warning", message)
        return {"action": None, "status": "stale data: " + message}
    try:
        recent = broker.recent_bars(symbol, bars.index[-1])
        held_units = broker.position(symbol)
    except OandaError as error:
        dbook.alert(deployment_id, "health", "critical", f"practice account unreachable: {error}")
        return {"action": None, "status": f"broker unreachable: {error}"}

    cutoff = now.floor(step_length)                                   # the bar now forming is not used
    columns = ["open", "high", "low", "close", "volume"]
    combined = pd.concat([bars[columns], recent[columns]]) if len(recent) else bars[columns]
    combined = combined[~combined.index.duplicated(keep="first")].sort_index()
    combined = combined[combined.index < cutoff].assign(filled=False)
    state: dict = {}
    run_rules(spec, build_dataset(combined, symbol, row["timeframe"]), state)
    if state.get("bar") is None:
        return outcome
    bar = pd.Timestamp(state["bar"])
    age = now - (bar + step_length)
    fresh = pd.Timedelta(0) <= age <= max(step_length * cfg.order_freshness, pd.Timedelta(minutes=2))
    held = int(math.copysign(1, held_units)) if held_units else 0
    wanted = state["position"] if state.get("position") and not _exit_due(state, spec, step_length) else 0
    outcome.update({"broker_position": held_units, "strategy_position": state.get("position", 0), "signal_bar": str(bar), "fresh": bool(fresh)})

    def send(action: str, direction: int, call) -> dict | None:
        order_id = dbook.claim_order(deployment_id, str(bar), action, direction)
        if order_id is None:
            return None                                               # already handled for this bar
        try:
            result = call()
        except OandaError as error:
            result = {"status": "error", "reason": str(error)}
            dbook.alert(deployment_id, "health", "critical", f"practice order failed ({action}): {error}")
        label = result["status"] + (f": {result['reason']}" if result.get("reason") else "")
        dbook.finish_order(order_id, label, {**result, "reference_close": state.get("close"), "bar": str(bar)})
        log(f"  practice account: {action} {'long' if direction > 0 else 'short'} -> {label}")
        return {"action": action, "direction": direction, **result}

    # 1. Close a position the strategy does not hold. Closing is allowed while paused; the kill switch stops everything.
    if held and held != wanted:
        if killed:
            dbook.alert(deployment_id, "health", "warning", "kill switch on: a practice position the strategy has left was not closed")
        else:
            closed = send("exit", -held, lambda: broker.close(symbol, held))
            if closed:
                outcome = {**outcome, **closed}
                if closed["status"] == "filled":
                    held = 0

    # 2. Open only on an entry signal from the bar that has just closed.
    entering = state.get("enter_next_open", 0)
    if entering and held == 0:
        intent = _intent(state, spec)
        reason = ("kill switch on" if killed else
                  "deployment paused" if deployment["status"] != "active" or halted else
                  f"signal is {max(age, pd.Timedelta(0)).total_seconds() / 60:.0f} minutes old" if not fresh else
                  "no stop distance could be worked out" if not intent or not intent.get("stop_distance") or not intent.get("size") else
                  f"position {intent['size']:.2f}x exceeds the {settings.rule_limits.max_leverage:g}x limit" if intent["size"] > settings.rule_limits.max_leverage + 1e-9 else None)
        if reason:
            order_id = dbook.claim_order(deployment_id, str(bar), "enter", entering)
            if order_id is not None:
                dbook.finish_order(order_id, f"not sent: {reason}", {"reason": reason, "bar": str(bar)})
                log(f"  practice account: entry not sent ({reason})")
                outcome = {**outcome, "action": "enter", "status": f"not sent: {reason}"}
        else:
            opened = send("enter", entering, lambda: broker.enter(symbol, entering, intent["size"], intent["stop_distance"], intent.get("target_distance")))
            if opened:
                outcome = {**outcome, **opened}
    elif state.get("position") and held == 0 and wanted:
        outcome["status"] = "strategy holds a position the practice account does not"
        dbook.alert(deployment_id, "health", "info", "the strategy holds a position the practice account does not (its stop was hit there, or the entry was not sent)")
    return outcome


def step(deployment_id: int, store: BarStore, catalog: Catalog, book: StrategyBook, dbook: DeploymentBook, settings: Settings,
         costs: FxCosts = FxCosts(), log: Callable[[str], None] = print, now=None) -> dict:
    """Process every bar that has arrived since the last step: fills, risk limits, and the order for the next open."""
    deployment = dbook.deployment(deployment_id)
    if deployment["status"] == "stopped":
        raise DeploymentBlocked(f"deployment {deployment_id} is stopped: {deployment['status_reason'] or 'no reason recorded'}")
    row = book.get(deployment["strategy_id"])
    spec, cfg = row["spec"], settings.deploy
    try:
        broker = BROKERS[deployment["broker"]](costs)
    except OandaError as error:
        dbook.alert(deployment_id, "health", "critical", f"broker not available: {error}")
        raise DeploymentBlocked(str(error)) from error
    try:
        bars, _ = load_validated(row["symbol"], store, catalog)
    except Exception as error:
        dbook.alert(deployment_id, "health", "critical", f"market data could not be loaded: {error}")
        raise
    state: dict = {}
    trades = run_rules(spec, build_dataset(bars, row["symbol"], row["timeframe"]), state)
    killed = kill_switch_path().exists()
    logged = {e["entry_time"] for e in dbook.executions(deployment_id, status=None)}
    active_from = pd.Timestamp(deployment["active_from"])
    paused_at = pd.Timestamp(deployment["paused_at"]) if deployment["paused_at"] else None
    last_seen = pd.Timestamp(deployment["last_bar_ts"]) if deployment["last_bar_ts"] else active_from
    history = dbook.executions(deployment_id)
    equity = history[-1]["equity_after"] if history else 1.0
    peak = max([1.0] + [e["equity_after"] for e in history])
    filled = blocked = 0

    closed = trades[(trades["entry_time"] >= active_from) & (trades["exit_reason"] != "end_of_data")] if len(trades) else trades
    for _, trade in closed.iterrows():
        key = str(trade["entry_time"])
        if key in logged:
            continue
        base = {"entry_time": key, "exit_time": str(trade["exit_time"]), "direction": int(trade["direction"]), "size": float(trade["size"]),
                "entry_price": float(trade["entry_price"]), "exit_price": float(trade["exit_price"])}
        reason = None
        if paused_at is not None and trade["entry_time"] >= paused_at:
            reason = "deployment paused"
        elif killed and trade["entry_time"] > last_seen:
            reason = "kill switch on"
        elif trade["size"] > settings.rule_limits.max_leverage + 1e-9:
            reason = f"position {trade['size']:.2f}x exceeds the {settings.rule_limits.max_leverage:g}x limit"
        if reason:
            dbook.log_execution(deployment_id, {**base, "status": "blocked", "exit_reason": reason})
            blocked += 1
            continue
        fill = broker.fill(trade)
        net = float(trade["return_bps"]) - fill["spread_bps"] - fill["commission_bps"] - fill["slippage_bps"]
        pnl = float(trade["size"]) * net / 1e4
        equity *= 1.0 + pnl
        peak = max(peak, equity)
        dbook.log_execution(deployment_id, {**base, **fill, "status": "filled", "exit_reason": trade["exit_reason"], "gross_bps": float(trade["return_bps"]),
                                            "net_bps": net, "pnl": pnl, "equity_after": equity})
        filled += 1
    if blocked:
        dbook.alert(deployment_id, "threshold", "warning", f"{blocked} signal{'s' if blocked != 1 else ''} not taken: " + ("kill switch on" if killed else "deployment paused or over a limit"))

    # Risk limits on what has been realised.
    halt = None
    fills = dbook.executions(deployment_id)
    if fills and deployment["status"] == "active":
        frame = pd.DataFrame(fills)
        by_day = frame.groupby(pd.to_datetime(frame["exit_time"]).dt.tz_convert("Europe/London").dt.date)["pnl"].sum()
        worst_day = float(by_day.min())
        drawdown_now = 1.0 - equity / peak
        if worst_day <= -cfg.daily_loss_halt and by_day.idxmin() == by_day.index[-1]:
            halt = f"risk limit: lost {abs(worst_day):.2%} on {by_day.index[-1]}, beyond the {cfg.daily_loss_halt:.0%} daily limit"
        elif drawdown_now >= cfg.drawdown_halt:
            halt = f"risk limit: drawdown {drawdown_now:.2%} reached the {cfg.drawdown_halt:.0%} limit"
    last_bar = bars.index[-1]
    if halt:
        dbook.update_deployment(deployment_id, status="paused", status_reason=halt, paused_at=str(last_bar))
        dbook.alert(deployment_id, "threshold", "critical", halt)
        log(f"  PAUSED: {halt}")

    # The order for the next open, through the broker boundary.
    order = None
    practice = getattr(broker, "practice", False)
    if practice:
        order = _mirror_practice(dbook.deployment(deployment_id), row, bars, broker, dbook, settings, killed, bool(halt), now, log)
    intent = _intent(state, spec) if state.get("bar") is not None and not practice else None
    if intent and deployment["status"] == "active" and not halt:
        if killed:
            order = {**intent, "status": "blocked: kill switch on"}
        else:
            order = {**intent, "status": broker.submit(intent)}
        if dbook.log_order(deployment_id, str(last_bar), intent, order["status"]):
            log(f"  order for the next open: {intent['action']} {'long' if intent['direction'] > 0 else 'short'} ({order['status']})")
    position = {"direction": state.get("position", 0), "entry_time": str(state.get("entry_time")) if state.get("entry_time") is not None else None,
                "entry_price": state.get("entry_price"), "stop": state.get("stop"), "size": state.get("size")}
    dbook.update_deployment(deployment_id, last_step_at=_now(), last_bar_ts=str(last_bar), position=position)
    return {"deployment_id": deployment_id, "filled": filled, "blocked": blocked, "equity": equity, "last_bar": str(last_bar), "order": order,
            "position": position, "paused": bool(halt), "kill_switch": killed}


def pause(deployment_id: int, by: str, reason: str, dbook: DeploymentBook) -> None:
    deployment = dbook.deployment(deployment_id)
    if deployment["status"] != "active":
        raise DeploymentBlocked(f"deployment {deployment_id} is {deployment['status']}, not active")
    dbook.update_deployment(deployment_id, status="paused", status_reason=f"paused by {by}: {reason}", paused_at=deployment["last_bar_ts"] or deployment["active_from"])


def resume(deployment_id: int, by: str, dbook: DeploymentBook) -> None:
    """A named person puts a paused deployment back in service. Signals missed while paused are not taken late."""
    if not by or not by.strip():
        raise DeploymentBlocked("resuming needs the name of the person responsible")
    deployment = dbook.deployment(deployment_id)
    if deployment["status"] != "paused":
        raise DeploymentBlocked(f"deployment {deployment_id} is {deployment['status']}, not paused")
    restart = deployment["last_bar_ts"] or deployment["active_from"]
    dbook.update_deployment(deployment_id, status="active", status_reason=f"resumed by {by.strip()}", paused_at=None, active_from=restart)


def stop(deployment_id: int, by: str, reason: str, dbook: DeploymentBook) -> None:
    dbook.update_deployment(deployment_id, status="stopped", status_reason=f"stopped by {by}: {reason}")


# ---- 06 human approval and 07 live execution -----------------------------------

def approve_live(strategy_id: int, by: str, note: str | None, book: StrategyBook, dbook: DeploymentBook, settings: Settings) -> dict:
    """The gate. A named person approves these exact rules for live execution, after every earlier stage has passed."""
    if not by or not by.strip():
        raise DeploymentBlocked("approval needs the name of the person approving")
    _require(strategy_id, "human_approval", book, dbook, settings)
    status = pipeline_status(strategy_id, book, dbook, settings)
    evidence = {entry["stage"]: entry["summary"] for entry in status if entry["state"] == "passed"}
    spec = book.get(strategy_id)["spec"]
    dbook.approve(strategy_id, spec.spec_hash(), by.strip(), note, evidence)
    return evidence


def go_live(strategy_id: int, by: str, broker_name: str, store: BarStore, catalog: Catalog, book: StrategyBook, dbook: DeploymentBook, settings: Settings) -> int:
    """Controlled deployment. Refuses unless every stage has passed, a person has approved, and a live broker adapter is installed."""
    if not by or not by.strip():
        raise DeploymentBlocked("going live needs the name of the person responsible")
    _require(strategy_id, "live_execution", book, dbook, settings)
    if kill_switch_path().exists():
        raise DeploymentBlocked("the kill switch is on; turn it off deliberately before starting live execution")
    broker = BROKERS.get(broker_name)
    if broker is None or not getattr(broker, "live", False):
        raise DeploymentBlocked(
            f"no live broker adapter is installed (asked for '{broker_name}'). This package ships only a simulated broker, so it cannot place real orders. "
            "Connecting a real broker is a separate, deliberate step: choose the broker, add an adapter, and prove it on that broker's practice account first."
        )
    row = book.get(strategy_id)
    bars, _ = load_validated(row["symbol"], store, catalog)
    return dbook.create_deployment(strategy_id, "live", broker_name, by.strip(), str(bars.index[-1]), 0.0)
