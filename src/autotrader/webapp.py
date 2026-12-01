"""A local dashboard: see the desk's state in a browser and run its actions from there.

The server listens on this computer only (127.0.0.1). Every request must carry a
token that is created when the server starts and handed to the page it serves,
so another website open in the same browser cannot read the data or press the
buttons. Actions are a fixed list; each one runs the same ``autotrader`` command
a person would type, as a separate process, and its output is kept so the page
can show it.

Orders can be placed by hand on the OANDA practice account (virtual money). There
is no control for real money anywhere in this module.
"""

from __future__ import annotations

import hmac
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .config import Settings, db_path, home, kill_switch_path
from .deployment import DeploymentBook
from .develop import STATUS_LABELS, StrategyBook
from .oanda import OandaError, OandaPractice
from .registry import Registry
from .store import Catalog

PAGE = Path(__file__).with_name("dashboard.html")
SCHEDULE_LABEL = "com.autotrader.paper-daily"
MAX_OUTPUT = 400_000
MAX_BODY = 64_000
TIMEFRAMES = ("5m", "15m", "30m", "1h")
FAMILIES = ("trend_following", "breakout", "mean_reversion", "momentum")
EFFORTS = ("low", "medium", "high", "xhigh", "max")


class ActionError(ValueError):
    """The request was understood but refused; the message is shown to the person."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---- reading parameters ------------------------------------------------------

def _int(params: dict, key: str, low: int, high: int, default: int | None = None) -> int:
    value = params.get(key, default)
    if isinstance(value, bool) or value is None or value == "":
        raise ActionError(f"'{key}' is needed")
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ActionError(f"'{key}' must be a whole number") from None
    if not low <= number <= high:
        raise ActionError(f"'{key}' must be between {low} and {high}")
    return number


def _float(params: dict, key: str, low: float, high: float, default: float | None = None) -> float:
    value = params.get(key, default)
    if isinstance(value, bool) or value is None or value == "":
        raise ActionError(f"'{key}' is needed")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ActionError(f"'{key}' must be a number") from None
    if not low <= number <= high:                              # also refuses NaN
        raise ActionError(f"'{key}' must be between {low:g} and {high:g}")
    return number


def _choice(params: dict, key: str, allowed: tuple[str, ...], default: str | None = None) -> str:
    value = params.get(key, default)
    if value not in allowed:
        raise ActionError(f"'{key}' must be one of: {', '.join(allowed)}")
    return value


def _text(params: dict, key: str, limit: int = 600, required: bool = True) -> str:
    value = params.get(key) or ""
    if not isinstance(value, str):
        raise ActionError(f"'{key}' must be text")
    value = " ".join(value.split())
    if required and not value:
        raise ActionError(f"'{key}' is needed")
    if len(value) > limit:
        raise ActionError(f"'{key}' is longer than {limit} characters")
    if value.startswith("-"):                                  # never let free text be read as a command option
        raise ActionError(f"'{key}' cannot start with a dash")
    return value


def _symbol(params: dict, key: str = "symbol") -> str:
    value = str(params.get(key) or "").upper().replace("_", "").replace("/", "")
    if not re.fullmatch(r"[A-Z]{6}", value):
        raise ActionError("the currency pair must be six letters, like EURUSD")
    return value


# ---- the fixed list of actions ----------------------------------------------

def _agents(params: dict) -> list[str]:
    return ["--agents", _choice(params, "agents", ("rules", "claude", "auto"), "rules"), "--effort", _choice(params, "effort", EFFORTS, "medium")]


def build_command(action: str, params: dict) -> tuple[str, list[str]]:
    """The command line for one action, and a plain label for it. Anything not listed here cannot be run."""
    p = params
    if action == "kill_switch":
        state = _choice(p, "state", ("on", "off"))
        return f"Turn the kill switch {state}", ["kill-switch", state]
    if action == "data_update":
        return "Update market data", ["data", "update"]
    if action == "data_ingest":
        return f"Download {_symbol(p)}", ["data", "ingest", _symbol(p)]

    # daily ETF portfolios
    if action == "etf_research":
        proposer = _choice(p, "proposer", ("baseline", "claude"), "baseline")
        rounds = _int(p, "iterations", 1, 5, 2)
        return (f"ETF research, {rounds} round{'s' if rounds != 1 else ''} ({'Claude' if proposer == 'claude' else 'built-in'})",
                ["research", "--provider", "yfinance", "--proposer", proposer, "--iterations", str(rounds), "--effort", _choice(p, "effort", EFFORTS, "medium")])
    if action == "etf_approve":
        argv = ["approve", str(_int(p, "id", 1, 10**9)), "--by", _text(p, "by", 80)]
        note = _text(p, "note", 300, required=False)
        return f"Approve ETF strategy {p['id']} for paper trading", argv + (["--note", note] if note else [])
    if action == "etf_deploy":
        return f"Start paper trading ETF strategy {p.get('id')}", ["paper", "deploy", str(_int(p, "id", 1, 10**9))]
    if action == "etf_step":
        return f"Step paper deployment {p.get('id')}", ["paper", "step", str(_int(p, "id", 1, 10**9))]
    if action == "etf_resume":
        return f"Resume paper deployment {p.get('id')}", ["paper", "resume", str(_int(p, "id", 1, 10**9)), "--by", _text(p, "by", 80)]
    if action == "etf_stop":
        return f"Stop paper deployment {p.get('id')}", ["paper", "stop", str(_int(p, "id", 1, 10**9)), "--reason", _text(p, "reason", 300)]
    if action == "etf_monitor":
        return "Check paper deployments against their backtests", ["monitor"]

    # currency rule strategies
    if action == "fx_study":
        return (f"Study {_symbol(p)}", ["study", _symbol(p), "--timeframe", _choice(p, "timeframe", TIMEFRAMES, "15m"),
                                        "--question", _text(p, "question"), *_agents(p)])
    if action == "fx_develop":
        argv = ["develop", _symbol(p), "--timeframe", _choice(p, "timeframe", TIMEFRAMES, "15m"), "--hypothesis", _text(p, "hypothesis"), *_agents(p)]
        if p.get("family"):
            argv += ["--family", _choice(p, "family", FAMILIES)]
        return f"Build a strategy for {_symbol(p)}", argv
    if action == "fx_backtest":
        ids = p.get("ids")
        if not isinstance(ids, list) or not ids or len(ids) > 30:
            raise ActionError("choose between 1 and 30 strategies to backtest")
        argv = ["backtest", *[str(_int({"id": i}, "id", 1, 10**9)) for i in ids], "--spread-bps", f"{_float(p, 'spread_bps', 0.0, 20.0, 1.4):g}", *_agents(p)]
        if p.get("symbol"):
            argv += ["--symbol", _symbol(p)]
        return f"Backtest strategies {', '.join(str(int(i)) for i in ids)}", argv + (["--vary"] if p.get("vary") is True else [])
    if action == "fx_improve":
        return (f"Improve strategy {p.get('id')}", ["improve", str(_int(p, "id", 1, 10**9)), "--iterations", str(_int(p, "iterations", 1, 5, 2)),
                                                    "--spread-bps", f"{_float(p, 'spread_bps', 0.0, 20.0, 1.4):g}", *_agents(p)])
    if action == "fx_check":
        return f"Run stages 01 to 04 for strategy {p.get('id')}", ["deploy", "check", str(_int(p, "id", 1, 10**9))]
    if action == "fx_paper":
        broker = _choice(p, "broker", ("simulated", "oanda_practice"), "simulated")
        return (f"Start paper trading strategy {p.get('id')} ({'OANDA practice' if broker == 'oanda_practice' else 'simulation'})",
                ["deploy", "paper", str(_int(p, "id", 1, 10**9)), "--by", _text(p, "by", 80), "--broker", broker])
    if action == "fx_step":
        return "Step currency deployments", ["deploy", "step"]
    if action == "fx_monitor":
        return "Monitor currency deployments", ["deploy", "monitor"]
    if action in ("fx_pause", "fx_stop"):
        verb = action[3:]
        argv = ["deploy", verb, str(_int(p, "id", 1, 10**9)), "--by", _text(p, "by", 80)]
        reason = _text(p, "reason", 300, required=False)
        return f"{verb.capitalize()} currency deployment {p['id']}", argv + (["--reason", reason] if reason else [])
    if action == "fx_resume":
        return f"Resume currency deployment {p.get('id')}", ["deploy", "resume", str(_int(p, "id", 1, 10**9)), "--by", _text(p, "by", 80)]
    if action == "fx_approve":
        argv = ["deploy", "approve", str(_int(p, "id", 1, 10**9)), "--by", _text(p, "by", 80)]
        note = _text(p, "note", 300, required=False)
        return f"Record stage 06 approval for strategy {p['id']}", argv + (["--note", note] if note else [])
    if action == "broker_check":
        return f"Check the OANDA practice connection ({_symbol(p)})", ["deploy", "broker", "--symbol", _symbol(p)]
    raise ActionError(f"'{action}' is not an action this dashboard can run")


# ---- running commands --------------------------------------------------------

def run_cli(argv: list[str], on_output) -> int:
    """Run one autotrader command as its own process, passing its output on line by line."""
    process = subprocess.Popen([sys.executable, "-u", "-m", "autotrader.cli", *argv], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, errors="replace", env={**os.environ, "PYTHONUNBUFFERED": "1"})
    for line in process.stdout:
        on_output(line)
    return process.wait()


class Jobs:
    """Commands started from the page, with their output. Kept in memory; the newest thirty are remembered."""

    def __init__(self, runner=run_cli) -> None:
        self.runner, self.items, self.lock, self.counter = runner, {}, threading.Lock(), 0

    def start(self, label: str, argv: list[str]) -> dict:
        with self.lock:
            for job in self.items.values():                    # a double click must not run the same thing twice
                if job["status"] == "running" and job["argv"] == argv:
                    return job
            self.counter += 1
            job = {"id": self.counter, "label": label, "argv": argv, "command": "autotrader " + " ".join(_shown(a) for a in argv),
                   "status": "running", "started_at": _now(), "finished_at": None, "returncode": None, "output": ""}
            self.items[job["id"]] = job
            for old in sorted(self.items)[:-30]:
                if self.items[old]["status"] != "running":
                    del self.items[old]
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job

    def _run(self, job: dict) -> None:
        def add(text: str) -> None:
            with self.lock:
                job["output"] = (job["output"] + text)[-MAX_OUTPUT:]

        try:
            code = self.runner(job["argv"], add)
        except Exception as error:                              # the command could not even be started
            add(f"could not run the command: {error}\n")
            code = 1
        with self.lock:
            job.update(status="done" if code == 0 else "failed", returncode=code, finished_at=_now())

    def get(self, job_id: int) -> dict | None:
        with self.lock:
            job = self.items.get(job_id)
            return dict(job) if job else None

    def recent(self) -> list[dict]:
        with self.lock:
            return [{k: v for k, v in job.items() if k != "output"} for job in sorted(self.items.values(), key=lambda j: -j["id"])]


def _shown(argument: str) -> str:
    return argument if re.fullmatch(r"[\w./:=+-]+", argument) else '"' + argument.replace('"', "'") + '"'


# ---- what the page shows -----------------------------------------------------

def _schedule() -> dict:
    """Whether the daily paper-trading schedule is installed on this Mac."""
    plist = Path.home() / "Library" / "LaunchAgents" / f"{SCHEDULE_LABEL}.plist"
    if sys.platform != "darwin" or not plist.is_file():
        return {"installed": False}
    try:
        loaded = subprocess.run(["launchctl", "print", f"gui/{os.getuid()}/{SCHEDULE_LABEL}"], capture_output=True, timeout=5).returncode == 0
    except (OSError, subprocess.SubprocessError):
        loaded = False
    log = home() / "paper-daily.log"
    return {"installed": True, "loaded": loaded, "when": "weekdays at 6:30 pm",
            "last_run": datetime.fromtimestamp(log.stat().st_mtime, timezone.utc).isoformat(timespec="seconds") if log.is_file() else None}


def _etf(registry: Registry) -> dict:
    board = []
    for item in registry.experiments():
        train, holdout = item["train"], item["holdout"] or {}
        approval = registry.approval(item["id"]) if item["status"] in ("approved", "deployed") else None
        board.append({"id": item["id"], "name": item["name"], "family": item["family"], "status": item["status"], "failed_gate": item["failed_gate"],
                      "proposer": item["proposer"], "sharpe": train.get("sharpe"), "holdout_sharpe": holdout.get("sharpe"),
                      "cagr": train.get("cagr"), "holdout_cagr": holdout.get("cagr"), "max_drawdown": train.get("max_drawdown"),
                      "benchmark_cagr": train.get("benchmark_cagr"), "benchmark_holdout_cagr": holdout.get("benchmark_cagr"),
                      "approved_by": approval["approved_by"] if approval else None})
    deployments = []
    for dep in registry.deployments():
        curve = registry.equity_curve(dep["id"])
        equity = curve[-1]["equity"] if curve else dep["initial_equity"]
        deployments.append({
            "id": dep["id"], "experiment_id": dep["experiment_id"], "name": registry.get(dep["experiment_id"])["name"], "status": dep["status"],
            "status_reason": dep["status_reason"], "initial_equity": dep["initial_equity"], "equity": equity, "cash": dep["cash"],
            "return": equity / dep["initial_equity"] - 1, "exposure": curve[-1]["exposure"] if curve else 0.0, "days": len(curve),
            "last_date": dep["last_date"], "pending": dep["pending"] or {}, "pending_date": dep["pending_date"],
            "positions": [{"symbol": s, "shares": n} for s, n in sorted(registry.positions(dep["id"]).items())],
            "fills": registry.fills(dep["id"])[-40:][::-1], "curve": [{"date": c["date"], "equity": c["equity"]} for c in curve[-750:]],
            "monitor": registry.latest_monitor_report(dep["id"])})
    return {"leaderboard": board, "deployments": deployments}


def _fx(book: StrategyBook, dbook: DeploymentBook) -> dict:
    strategies, names = [], {}
    for row in book.all():
        metrics = (row.get("evaluation") or {}).get("metrics") or {}
        names[row["id"]] = (row["name"], row["symbol"], row["timeframe"])
        strategies.append({"id": row["id"], "name": row["name"], "symbol": row["symbol"], "timeframe": row["timeframe"], "family": row["family"],
                           "status": row["status"], "status_label": STATUS_LABELS.get(row["status"], row["status"]), "parent_id": row.get("parent_id"),
                           "net_return": metrics.get("net_return"), "expectancy_bps": metrics.get("expectancy_bps"),
                           "gross_expectancy_bps": metrics.get("gross_expectancy_bps"), "trades": metrics.get("trades"),
                           "profit_factor": metrics.get("profit_factor"), "t_stat": metrics.get("t_stat")})
    deployments = []
    for dep in dbook.deployments():
        name, symbol, timeframe = names.get(dep["strategy_id"], ("?", "?", "?"))
        deployments.append({"id": dep["id"], "strategy_id": dep["strategy_id"], "name": name, "symbol": symbol, "timeframe": timeframe,
                            "mode": dep["mode"], "broker": dep["broker"], "status": dep["status"], "status_reason": dep.get("status_reason"),
                            "started_by": dep.get("started_by"), "last_bar": dep.get("last_bar_ts"), "last_step": dep.get("last_step_at")})
    alerts = [{"deployment_id": a["deployment_id"], "at": a["created_at"], "kind": a["kind"], "severity": a["severity"], "message": a["message"]}
              for a in dbook.alerts()[:30]]
    return {"strategies": strategies, "deployments": deployments, "alerts": alerts, "lessons": len(book.lessons())}


def _reports() -> list[dict]:
    folder = home() / "reports"
    files = sorted(folder.glob("*.md"), key=lambda f: f.stat().st_mtime, reverse=True) if folder.is_dir() else []
    return [{"name": f.name, "modified": datetime.fromtimestamp(f.stat().st_mtime, timezone.utc).isoformat(timespec="seconds")} for f in files[:80]]


def read_report(name: str) -> str:
    if not re.fullmatch(r"[\w.-]+\.md", name or ""):
        raise ActionError("that is not a report name")
    path = home() / "reports" / name
    if not path.is_file():
        raise ActionError("that report no longer exists")
    return path.read_text(errors="replace")[:600_000]


def manual_orders(limit: int = 30) -> list[dict]:
    path = home() / "manual-orders.jsonl"
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text().splitlines()[-limit:]:
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows[::-1]


def snapshot(jobs: Jobs | None = None) -> dict:
    """Everything the page shows, read fresh from the local database."""
    registry, book, dbook, catalog = Registry(db_path()), StrategyBook(db_path()), DeploymentBook(db_path()), Catalog(db_path())
    try:
        data = [{"symbol": e["symbol"], "timeframe": e["timeframe"], "source": e["source"], "first": str(e["first_ts"])[:10], "last": str(e["last_ts"])[:10],
                 "rows": e["rows"], "verdict": e["verdict"], "updated_at": e["updated_at"]} for e in catalog.entries()]
        return {
            "generated_at": _now(),
            "safety": {"kill_switch": kill_switch_path().exists(), "anthropic_key": bool(os.environ.get("ANTHROPIC_API_KEY")),
                       "oanda_keys": bool(os.environ.get("OANDA_API_TOKEN") and os.environ.get("OANDA_ACCOUNT_ID")), "live_broker": False},
            "schedule": _schedule(), "data": data, "etf": _etf(registry), "fx": _fx(book, dbook), "reports": _reports(),
            "manual_orders": manual_orders(), "jobs": jobs.recent() if jobs else [],
        }
    finally:
        for store in (registry, book, dbook, catalog):
            store.close()


# ---- OANDA practice account (virtual money) ---------------------------------

def practice_view(symbols: list[str], client: OandaPractice | None = None) -> dict:
    """Account value, quotes and open positions on the practice account. Reads only."""
    client = client or OandaPractice()
    account = client.account()
    account["id"] = "…" + str(account.get("id") or "")[-3:]     # the page never shows the full account number
    pairs = []
    for symbol in symbols[:6]:
        quote = client.price(symbol)
        mid = (quote["ask"] + quote["bid"]) / 2
        pairs.append({"symbol": symbol, "bid": quote["bid"], "ask": quote["ask"], "spread_bps": (quote["ask"] - quote["bid"]) / mid * 1e4,
                      "tradeable": quote["tradeable"], "position": client.position(symbol)})
    return {"account": account, "pairs": pairs, "checked_at": _now()}


def _automated_on(symbol: str) -> int | None:
    """The id of a practice deployment already trading this pair, if any. Hand orders would confuse its bookkeeping."""
    book, dbook = StrategyBook(db_path()), DeploymentBook(db_path())
    try:
        for dep in dbook.deployments():
            if dep["broker"] == "oanda_practice" and dep["status"] in ("active", "paused") and book.get(dep["strategy_id"])["symbol"] == symbol:
                return dep["id"]
        return None
    finally:
        book.close(), dbook.close()


def _record_manual(row: dict) -> dict:
    row = {"at": _now(), **row}
    with (home() / "manual-orders.jsonl").open("a") as handle:
        handle.write(json.dumps(row) + "\n")
    return row


def practice_order(params: dict, client: OandaPractice | None = None, settings: Settings | None = None) -> dict:
    """Place one market order on the practice account, by hand. Virtual money; a stop is always attached."""
    symbol = _symbol(params)
    direction = 1 if _choice(params, "side", ("buy", "sell")) == "buy" else -1
    units = _int(params, "units", 1, 100_000_000)
    stop_pips = _float(params, "stop_pips", 1.0, 5000.0)
    target_pips = _float(params, "target_pips", 1.0, 20000.0) if params.get("target_pips") not in (None, "") else None
    if params.get("confirm") is not True:
        raise ActionError("the order was not confirmed")
    if kill_switch_path().exists():
        raise ActionError("the kill switch is on, so new orders are blocked; turn it off first")
    automated = _automated_on(symbol)
    if automated is not None:
        raise ActionError(f"deployment {automated} is trading {symbol} on this account; a hand order would put its records out of step")

    client = client or OandaPractice()
    account, quote = client.account(), client.price(symbol)
    if not quote["tradeable"]:
        raise ActionError("OANDA reports the market is not tradeable right now")
    entry = quote["ask"] if direction > 0 else quote["bid"]
    base, counter = symbol[:3], symbol[3:]
    if account["currency"] == counter:
        notional = units * entry
    elif account["currency"] == base:
        notional = float(units)
    else:
        raise ActionError(f"the practice account is in {account['currency']}; sizing {symbol} needs an account in {base} or {counter}")
    limit = (settings or Settings()).rule_limits.max_leverage * account["nav"]
    if notional > limit:
        raise ActionError(f"{units:,} units is worth {notional:,.0f} {account['currency']}, above the desk's limit of {limit:,.0f} "
                          f"({(settings or Settings()).rule_limits.max_leverage:g}x the account's value)")
    pip = 0.01 if symbol.endswith("JPY") else 0.0001
    stop = entry - direction * stop_pips * pip
    target = entry + direction * target_pips * pip if target_pips else None
    request = {"kind": "order", "symbol": symbol, "side": "buy" if direction > 0 else "sell", "units": units, "quote": entry,
               "stop": round(stop, 5), "target": round(target, 5) if target else None}
    try:
        outcome = client.market_order(symbol, direction * units, stop, target)
    except OandaError as error:
        _record_manual({**request, "status": "error", "detail": str(error)})
        raise
    return _record_manual({**request, "status": outcome["status"], "price": outcome.get("price"), "reason": outcome.get("reason")})


def practice_close(params: dict, client: OandaPractice | None = None) -> dict:
    """Close the whole position in one pair on the practice account. Allowed with the kill switch on: it only reduces risk."""
    symbol = _symbol(params)
    if params.get("confirm") is not True:
        raise ActionError("closing the position was not confirmed")
    client = client or OandaPractice()
    held = client.position(symbol)
    if held == 0:
        raise ActionError(f"there is no open {symbol} position on the practice account")
    try:
        outcome = client.close_position(symbol, 1 if held > 0 else -1)
    except OandaError as error:
        _record_manual({"kind": "close", "symbol": symbol, "units": held, "status": "error", "detail": str(error)})
        raise
    return _record_manual({"kind": "close", "symbol": symbol, "units": held, "status": outcome["status"], "price": outcome.get("price"),
                           "pl": outcome.get("pl"), "reason": outcome.get("reason")})


# ---- the web server ----------------------------------------------------------

def _finite(value):
    """Replace infinities and not-a-number with null: browsers refuse them in JSON."""
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    return value


class Dashboard:
    def __init__(self, port: int, jobs: Jobs | None = None, practice_client=None) -> None:
        self.port, self.token, self.nonce = port, secrets.token_urlsafe(32), secrets.token_urlsafe(16)
        self.jobs = jobs or Jobs()
        self.practice_client = practice_client              # tests pass a stand-in; None means the real practice account

    def allowed_hosts(self) -> set[str]:
        return {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}

    def page(self) -> bytes:
        return PAGE.read_text().replace("__TOKEN__", self.token).replace("__NONCE__", self.nonce).encode()

    def act(self, action: str, params: dict) -> dict:
        if action == "practice_order":
            return {"result": practice_order(params, self.practice_client)}
        if action == "practice_close":
            return {"result": practice_close(params, self.practice_client)}
        label, argv = build_command(action, params)
        job = self.jobs.start(label, argv)
        return {"job": job["id"], "label": label}


class Handler(BaseHTTPRequestHandler):
    server_version = "AutoTraderDashboard"

    def log_message(self, *args) -> None:                       # keep the terminal quiet
        pass

    @property
    def app(self) -> Dashboard:
        return self.server.app

    def _send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         f"default-src 'none'; script-src 'nonce-{self.app.nonce}'; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(_finite(payload), default=str).encode(), "application/json")

    def _guard(self, api: bool) -> bool:
        """Refuse anything not addressed to this computer, and any API call without the page's token."""
        if self.headers.get("Host") not in self.app.allowed_hosts():
            self._json(403, {"error": "this dashboard only answers on this computer"})
            return False
        origin = self.headers.get("Origin")
        if origin and origin not in {f"http://{host}" for host in self.app.allowed_hosts()}:
            self._json(403, {"error": "requests from other sites are refused"})
            return False
        if api and not hmac.compare_digest(self.headers.get("X-AutoTrader-Token") or "", self.app.token):
            self._json(403, {"error": "the page's token is missing or out of date; reload the page"})
            return False
        return True

    def do_GET(self) -> None:
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if url.path == "/":
            if self._guard(api=False):
                self._send(200, self.app.page(), "text/html; charset=utf-8")
            return
        if not self._guard(api=True):
            return
        try:
            if url.path == "/api/state":
                self._json(200, snapshot(self.app.jobs))
            elif url.path == "/api/job":
                job = self.app.jobs.get(int((query.get("id") or ["0"])[0]))
                self._json(200, job) if job else self._json(404, {"error": "no such job"})
            elif url.path == "/api/report":
                self._json(200, {"name": (query.get("name") or [""])[0], "text": read_report((query.get("name") or [""])[0])})
            elif url.path == "/api/practice":
                symbols = [_symbol({"symbol": s}) for s in (query.get("symbols") or ["EURUSD"])[0].split(",") if s]
                self._json(200, practice_view(symbols, self.app.practice_client))
            else:
                self._json(404, {"error": "not found"})
        except (ActionError, OandaError, ValueError) as error:
            self._json(400, {"error": str(error)})
        except Exception as error:                              # show the reason rather than a dropped connection
            self._json(500, {"error": f"{type(error).__name__}: {error}"})

    def do_POST(self) -> None:
        if not self._guard(api=True):
            return
        if urlparse(self.path).path != "/api/action":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                raise ActionError("the request was empty or too large")
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict) or not isinstance(body.get("action"), str) or not isinstance(body.get("params", {}), dict):
                raise ActionError("the request was not understood")
            self._json(200, self.app.act(body["action"], body.get("params", {})))
        except (ActionError, OandaError) as error:
            self._json(400, {"error": str(error)})
        except ValueError:
            self._json(400, {"error": "the request was not valid JSON"})
        except Exception as error:
            self._json(500, {"error": f"{type(error).__name__}: {error}"})


def create_server(port: int = 8765, jobs: Jobs | None = None, practice_client=None) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)      # this computer only, never the network
    server.daemon_threads = True
    server.app = Dashboard(server.server_address[1], jobs, practice_client)
    return server


def serve(port: int = 8765, open_browser: bool = True) -> int:
    try:
        server = create_server(port)
    except OSError as error:
        print(f"error: could not start the dashboard on port {port}: {error}", file=sys.stderr)
        return 1
    address = f"http://127.0.0.1:{server.app.port}/"
    print(f"AutoTrader dashboard: {address}")
    print("It answers on this computer only. Press Ctrl+C to stop it.", flush=True)
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(address)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    finally:
        server.server_close()
    return 0
