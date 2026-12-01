"""Experiment registry: every strategy ever tried, and everything that happened to it.

One SQLite file. This is the system's memory: the research agent reads it to
decide what to try next, and the paper trader keeps its ledger here.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .spec import StrategySpec, describe_spec
from .validation import Evaluation

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL, finished_at TEXT,
    objective TEXT NOT NULL, proposer TEXT NOT NULL, dataset TEXT NOT NULL,
    config_json TEXT NOT NULL, summary_json TEXT
);
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL, run_id INTEGER, dataset TEXT NOT NULL,
    proposer TEXT NOT NULL, spec_hash TEXT NOT NULL, family TEXT NOT NULL, name TEXT NOT NULL,
    spec_json TEXT NOT NULL, status TEXT NOT NULL, failed_gate TEXT,
    train_json TEXT NOT NULL, gates_json TEXT NOT NULL, holdout_json TEXT,
    UNIQUE (spec_hash, dataset)
);
CREATE TABLE IF NOT EXISTS approvals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL, approved_by TEXT NOT NULL,
    approved_at TEXT NOT NULL, note TEXT
);
CREATE TABLE IF NOT EXISTS deployments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id INTEGER NOT NULL, created_at TEXT NOT NULL,
    mode TEXT NOT NULL, status TEXT NOT NULL, status_reason TEXT,
    initial_equity REAL NOT NULL, cash REAL NOT NULL,
    dataset_json TEXT NOT NULL, last_date TEXT,
    pending_date TEXT, pending_json TEXT
);
CREATE TABLE IF NOT EXISTS positions (
    deployment_id INTEGER NOT NULL, symbol TEXT NOT NULL, shares REAL NOT NULL,
    PRIMARY KEY (deployment_id, symbol)
);
CREATE TABLE IF NOT EXISTS fills (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    deployment_id INTEGER NOT NULL, date TEXT NOT NULL, symbol TEXT NOT NULL,
    shares REAL NOT NULL, price REAL NOT NULL, cost REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS equity (
    deployment_id INTEGER NOT NULL, date TEXT NOT NULL,
    equity REAL NOT NULL, cash REAL NOT NULL, exposure REAL NOT NULL,
    PRIMARY KEY (deployment_id, date)
);
CREATE TABLE IF NOT EXISTS reports (
    run_id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL, dataset TEXT NOT NULL, objective TEXT NOT NULL,
    path TEXT NOT NULL, next_experiments_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS monitor_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    deployment_id INTEGER NOT NULL, created_at TEXT NOT NULL,
    verdict TEXT NOT NULL, report_json TEXT NOT NULL
);
"""

_TRAIN_KEYS = ("sharpe", "cagr", "volatility", "max_drawdown", "exposure", "annual_turnover", "n_trades", "benchmark_sharpe", "benchmark_cagr")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def dataset_key(provider: str, symbols: list[str], start: str) -> str:
    """Experiments are only comparable when they ran on the same data."""
    digest = hashlib.sha1(f"{provider}|{','.join(symbols)}|{start}".encode()).hexdigest()[:10]
    return f"{provider}-{digest}"


def _round(metrics: dict, keys=_TRAIN_KEYS) -> dict:
    return {k: (round(metrics[k], 3) if isinstance(metrics.get(k), float) else metrics.get(k)) for k in keys if k in metrics}


class Registry:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_SCHEMA)
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    # ---- research runs -------------------------------------------------

    def start_run(self, objective: str, proposer: str, dataset: str, config: dict) -> int:
        cur = self.db.execute(
            "INSERT INTO runs (started_at, objective, proposer, dataset, config_json) VALUES (?, ?, ?, ?, ?)",
            (now(), objective, proposer, dataset, json.dumps(config, sort_keys=True)),
        )
        self.db.commit()
        return int(cur.lastrowid)

    def finish_run(self, run_id: int, summary: dict) -> None:
        self.db.execute("UPDATE runs SET finished_at = ?, summary_json = ? WHERE id = ?", (now(), json.dumps(summary), run_id))
        self.db.commit()

    # ---- experiments ---------------------------------------------------

    def has_spec(self, spec_hash: str, dataset: str) -> bool:
        row = self.db.execute("SELECT 1 FROM experiments WHERE spec_hash = ? AND dataset = ?", (spec_hash, dataset)).fetchone()
        return row is not None

    def count_trials(self, dataset: str) -> int:
        return int(self.db.execute("SELECT COUNT(*) FROM experiments WHERE dataset = ?", (dataset,)).fetchone()[0])

    def holdout_failure_in_family(self, family: str, dataset: str) -> str | None:
        """Name of an earlier strategy in this family that failed the holdout, if any."""
        row = self.db.execute(
            "SELECT name FROM experiments WHERE dataset = ? AND family = ?"
            " AND failed_gate IN ('holdout_sharpe', 'holdout_drawdown') ORDER BY id LIMIT 1", (dataset, family),
        ).fetchone()
        return row["name"] if row else None

    def holdout_looks(self, dataset: str) -> int:
        """How many strategies have been shown the holdout so far."""
        return int(self.db.execute("SELECT COUNT(*) FROM experiments WHERE dataset = ? AND holdout_json IS NOT NULL", (dataset,)).fetchone()[0])

    def record(self, evaluation: Evaluation, run_id: int | None, dataset: str, proposer: str) -> int:
        spec = evaluation.spec
        cur = self.db.execute(
            "INSERT INTO experiments (created_at, run_id, dataset, proposer, spec_hash, family, name, spec_json, status,"
            " failed_gate, train_json, gates_json, holdout_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (now(), run_id, dataset, proposer, spec.spec_hash(), spec.family_hash(), spec.name, spec.model_dump_json(), evaluation.status,
             evaluation.failed_gate, json.dumps(evaluation.train), json.dumps(evaluation.gates_as_dicts()),
             json.dumps(evaluation.holdout) if evaluation.holdout is not None else None),
        )
        self.db.commit()
        return int(cur.lastrowid)

    @staticmethod
    def _experiment(row: sqlite3.Row) -> dict:
        item = dict(row)
        item["spec"] = StrategySpec.model_validate_json(item.pop("spec_json"))
        item["train"] = json.loads(item.pop("train_json"))
        item["gates"] = json.loads(item.pop("gates_json"))
        holdout = item.pop("holdout_json")
        item["holdout"] = json.loads(holdout) if holdout else None
        return item

    def get(self, experiment_id: int) -> dict:
        row = self.db.execute("SELECT * FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
        if row is None:
            raise KeyError(f"no experiment with id {experiment_id}")
        return self._experiment(row)

    def experiments(self, dataset: str | None = None, status: str | None = None, run_id: int | None = None) -> list[dict]:
        """All matching experiments, best in-sample Sharpe first."""
        query, args = "SELECT * FROM experiments WHERE 1 = 1", []
        if run_id is not None:
            query, args = query + " AND run_id = ?", args + [run_id]
        if dataset:
            query, args = query + " AND dataset = ?", args + [dataset]
        if status:
            query, args = query + " AND status = ?", args + [status]
        items = [self._experiment(r) for r in self.db.execute(query + " ORDER BY id", args)]
        return sorted(items, key=lambda e: e["train"].get("sharpe") or 0.0, reverse=True)

    def set_status(self, experiment_id: int, status: str) -> None:
        self.db.execute("UPDATE experiments SET status = ? WHERE id = ?", (status, experiment_id))
        self.db.commit()

    # ---- approvals -----------------------------------------------------

    def add_approval(self, experiment_id: int, approved_by: str, note: str | None) -> None:
        self.db.execute(
            "INSERT INTO approvals (experiment_id, approved_by, approved_at, note) VALUES (?, ?, ?, ?)",
            (experiment_id, approved_by, now(), note),
        )
        self.db.execute("UPDATE experiments SET status = 'approved' WHERE id = ?", (experiment_id,))
        self.db.commit()

    def approval(self, experiment_id: int) -> dict | None:
        row = self.db.execute("SELECT * FROM approvals WHERE experiment_id = ? ORDER BY id DESC LIMIT 1", (experiment_id,)).fetchone()
        return dict(row) if row else None

    # ---- what the research agent is allowed to see -----------------------

    @staticmethod
    def agent_view(item: dict, with_spec: bool = False) -> dict:
        """One experiment as the agents may see it: in-sample numbers, and the
        holdout reduced to pass/fail so the loop cannot optimise against it."""
        out = {"name": item["name"], "rules": describe_spec(item["spec"]), "in_sample": _round(item["train"])}
        if item["status"] == "rejected":
            gate = item["failed_gate"]
            if gate == "holdout_family":
                out["outcome"] = "rejected: passed in-sample, but a close relative already failed the holdout, so this family is closed"
            elif gate and gate.startswith("holdout"):
                out["outcome"] = "rejected: failed the out-of-sample holdout; this family is now closed"
            else:
                out["outcome"] = f"rejected at gate '{gate}'"
            if gate and not gate.startswith("holdout"):
                detail = next((g for g in item["gates"] if g["name"] == gate), None)
                if detail:
                    out["gate_detail"] = f"{detail['detail']}: got {detail['value']:.3f}, needed {detail['threshold']:.3f}"
        else:
            out["outcome"] = f"{item['status']}: passed every gate including the holdout"
        if with_spec:
            out["spec"] = item["spec"].model_dump(mode="json", exclude={"name", "hypothesis"})
        return out

    def research_context(self, dataset: str, top: int = 8, recent: int = 10) -> dict:
        """History for the proposer, built from ``agent_view`` only."""
        items = self.experiments(dataset=dataset)
        view = self.agent_view

        passed = [i for i in items if i["status"] != "rejected"]
        rejected = [i for i in items if i["status"] == "rejected"]
        latest = sorted(items, key=lambda i: i["id"], reverse=True)[:recent]
        return {
            "trials_so_far": len(items),
            "passed_all_gates": [view(i, True) for i in passed[:top]],
            "best_rejected_by_in_sample_sharpe": [view(i, True) for i in rejected[:top]],
            "most_recent": [view(i, False) for i in latest],
            "rejections_by_gate": dict(Counter(("holdout" if i["failed_gate"] in ("holdout_sharpe", "holdout_drawdown") else i["failed_gate"]) for i in rejected)),
            "live_feedback": self.live_feedback(dataset),
            "next_experiments_suggested_by_last_report": self.suggested_experiments(dataset),
        }

    # ---- research reports ----------------------------------------------

    def add_report(self, run_id: int, dataset: str, objective: str, path: str, next_experiments: list[str]) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO reports (run_id, created_at, dataset, objective, path, next_experiments_json) VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, now(), dataset, objective, path, json.dumps(next_experiments)),
        )
        self.db.commit()

    def report(self, run_id: int | None = None) -> dict | None:
        """One run's report record, or the most recent when no run is named."""
        if run_id is None:
            row = self.db.execute("SELECT * FROM reports ORDER BY run_id DESC LIMIT 1").fetchone()
        else:
            row = self.db.execute("SELECT * FROM reports WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["next_experiments"] = json.loads(item.pop("next_experiments_json"))
        return item

    def suggested_experiments(self, dataset: str) -> list[str]:
        """Next experiments from the latest report on this dataset: the lead's notes to its future self."""
        row = self.db.execute("SELECT next_experiments_json FROM reports WHERE dataset = ? ORDER BY run_id DESC LIMIT 1", (dataset,)).fetchone()
        return json.loads(row[0]) if row else []

    def live_feedback(self, dataset: str, limit: int = 5) -> list[dict]:
        rows = self.db.execute(
            "SELECT m.verdict, m.report_json, e.name, e.spec_json FROM monitor_reports m"
            " JOIN deployments d ON d.id = m.deployment_id JOIN experiments e ON e.id = d.experiment_id"
            " WHERE e.dataset = ? AND m.id IN (SELECT MAX(id) FROM monitor_reports GROUP BY deployment_id)"
            " ORDER BY m.id DESC LIMIT ?", (dataset, limit),
        ).fetchall()
        feedback = []
        for row in rows:
            report = json.loads(row["report_json"])
            feedback.append({
                "strategy": row["name"],
                "rules": describe_spec(StrategySpec.model_validate_json(row["spec_json"])),
                "paper_trading_verdict": row["verdict"],
                "days_live": report.get("days"),
                "findings": report.get("findings", []),
            })
        return feedback

    # ---- deployments and the paper ledger --------------------------------

    def create_deployment(self, experiment_id: int, mode: str, equity: float, dataset: dict) -> int:
        cur = self.db.execute(
            "INSERT INTO deployments (experiment_id, created_at, mode, status, initial_equity, cash, dataset_json)"
            " VALUES (?, ?, ?, 'active', ?, ?, ?)",
            (experiment_id, now(), mode, equity, equity, json.dumps(dataset)),
        )
        self.db.execute("UPDATE experiments SET status = 'deployed' WHERE id = ?", (experiment_id,))
        self.db.commit()
        return int(cur.lastrowid)

    def deployment(self, deployment_id: int) -> dict:
        row = self.db.execute("SELECT * FROM deployments WHERE id = ?", (deployment_id,)).fetchone()
        if row is None:
            raise KeyError(f"no deployment with id {deployment_id}")
        item = dict(row)
        item["dataset"] = json.loads(item.pop("dataset_json"))
        pending = item.pop("pending_json")
        item["pending"] = json.loads(pending) if pending else None
        return item

    def deployments(self, status: str | None = None) -> list[dict]:
        rows = self.db.execute("SELECT id FROM deployments ORDER BY id").fetchall()
        items = [self.deployment(r["id"]) for r in rows]
        return [i for i in items if status is None or i["status"] == status]

    def set_deployment_status(self, deployment_id: int, status: str, reason: str | None = None) -> None:
        self.db.execute("UPDATE deployments SET status = ?, status_reason = ? WHERE id = ?", (status, reason, deployment_id))
        self.db.commit()

    def positions(self, deployment_id: int) -> dict[str, float]:
        rows = self.db.execute("SELECT symbol, shares FROM positions WHERE deployment_id = ?", (deployment_id,)).fetchall()
        return {r["symbol"]: r["shares"] for r in rows}

    def save_day(self, deployment_id: int, date: str, cash: float, positions: dict[str, float], fills: list[tuple],
                 equity: float, exposure: float, pending_date: str | None, pending: dict | None) -> None:
        """Write one trading day atomically: fills, positions, equity and the next pending targets."""
        with self.db:
            self.db.execute("DELETE FROM positions WHERE deployment_id = ?", (deployment_id,))
            self.db.executemany(
                "INSERT INTO positions (deployment_id, symbol, shares) VALUES (?, ?, ?)",
                [(deployment_id, s, q) for s, q in positions.items() if abs(q) > 1e-12],
            )
            self.db.executemany(
                "INSERT INTO fills (deployment_id, date, symbol, shares, price, cost) VALUES (?, ?, ?, ?, ?, ?)",
                [(deployment_id, date, *fill) for fill in fills],
            )
            self.db.execute(
                "INSERT INTO equity (deployment_id, date, equity, cash, exposure) VALUES (?, ?, ?, ?, ?)",
                (deployment_id, date, equity, cash, exposure),
            )
            self.db.execute(
                "UPDATE deployments SET cash = ?, last_date = ?, pending_date = ?, pending_json = ? WHERE id = ?",
                (cash, date, pending_date, json.dumps(pending) if pending is not None else None, deployment_id),
            )

    def equity_curve(self, deployment_id: int) -> list[dict]:
        rows = self.db.execute("SELECT date, equity, cash, exposure FROM equity WHERE deployment_id = ? ORDER BY date", (deployment_id,))
        return [dict(r) for r in rows]

    def fills(self, deployment_id: int) -> list[dict]:
        rows = self.db.execute("SELECT date, symbol, shares, price, cost FROM fills WHERE deployment_id = ? ORDER BY id", (deployment_id,))
        return [dict(r) for r in rows]

    def add_monitor_report(self, deployment_id: int, verdict: str, report: dict) -> None:
        self.db.execute(
            "INSERT INTO monitor_reports (deployment_id, created_at, verdict, report_json) VALUES (?, ?, ?, ?)",
            (deployment_id, now(), verdict, json.dumps(report)),
        )
        self.db.commit()

    def latest_monitor_report(self, deployment_id: int) -> dict | None:
        row = self.db.execute("SELECT * FROM monitor_reports WHERE deployment_id = ? ORDER BY id DESC LIMIT 1", (deployment_id,)).fetchone()
        if row is None:
            return None
        return {"verdict": row["verdict"], "created_at": row["created_at"], **json.loads(row["report_json"])}
