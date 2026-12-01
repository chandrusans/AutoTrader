"""Code review and tests: prove a strategy does what its rules say before it is backtested.

Three layers. Risk conditions are checked against the desk's hard limits. The
generated code is inspected without running it. Then the strategy is run on
real bars and its trades are checked against every promise the rules make: no
use of future data, entries only inside the window, a stop on every trade, flat
by the time exit, and identical results from the engine and the generated file.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from . import rule_runtime as rt
from .calendars import bar_length
from .config import RuleRiskLimits
from .rule_engine import run_rules
from .rulespec import RuleSpec, clock

_FORBIDDEN_CALLS = {"eval", "exec", "compile", "open", "input", "__import__", "globals", "locals", "getattr", "setattr", "delattr", "breakpoint"}
_ALLOWED_IMPORTS = {"numpy", "pandas"}
LOOK_AHEAD_CUTS = (0.3, 0.45, 0.6, 0.75, 0.9)


@dataclass(frozen=True)
class ReviewCheck:
    name: str
    status: str          # pass, warn or fail
    detail: str


@dataclass
class ReviewReport:
    risk: list[ReviewCheck] = field(default_factory=list)
    code: list[ReviewCheck] = field(default_factory=list)
    behaviour: list[ReviewCheck] = field(default_factory=list)
    logic_faithful: bool = True
    logic_issues: list[str] = field(default_factory=list)
    logic_notes: str = ""
    logic_by: str = ""
    trades: int = 0
    exit_reasons: dict = field(default_factory=dict)

    def all_checks(self) -> list[ReviewCheck]:
        return [*self.risk, *self.code, *self.behaviour]

    def failures(self) -> list[str]:
        failed = [f"{c.name}: {c.detail}" for c in self.all_checks() if c.status == "fail"]
        return failed + ([] if self.logic_faithful else [f"logic review: {issue}" for issue in self.logic_issues or ["rules do not match the hypothesis"]])

    def warnings(self) -> list[str]:
        return [f"{c.name}: {c.detail}" for c in self.all_checks() if c.status == "warn"]

    @property
    def verdict(self) -> str:
        return "backtest_ready" if not self.failures() else "rejected"

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["verdict"] = self.verdict
        return payload


# ---- stage 3: entry, exit and risk conditions ---------------------------------

def check_risk_conditions(spec: RuleSpec, limits: RuleRiskLimits) -> list[ReviewCheck]:
    risk = spec.risk
    kind = {"atr": "an ATR", "percent": "a percentage", "range": "a range"}[risk.stop.type]
    checks = [ReviewCheck("stop", "pass", f"every trade has {kind} stop")]
    over = risk.risk_per_trade > limits.max_risk_per_trade + 1e-12
    checks.append(ReviewCheck("risk_per_trade", "fail" if over else "pass",
                              f"risks {risk.risk_per_trade:.2%} of equity per trade (limit {limits.max_risk_per_trade:.2%})"))
    over = risk.max_leverage > limits.max_leverage + 1e-12
    checks.append(ReviewCheck("leverage", "fail" if over else "pass",
                              f"position capped at {risk.max_leverage:g}x equity (limit {limits.max_leverage:g}x)"))
    over = risk.max_trades_per_day > limits.max_trades_per_day
    checks.append(ReviewCheck("trades_per_day", "fail" if over else "pass",
                              f"at most {risk.max_trades_per_day} trade{'s' if risk.max_trades_per_day != 1 else ''} a day (limit {limits.max_trades_per_day})"))
    ways_out = [name for name, present in (("a target", risk.target), ("a trailing stop", risk.trail_atr), ("an exit rule", spec.long_exit or spec.short_exit),
                                           ("a time exit", risk.time_exit), ("a bar limit", risk.max_bars)) if present]
    checks.append(ReviewCheck("exit", "pass" if ways_out else "fail",
                              "besides the stop, a position closes on " + ", ".join(ways_out) if ways_out
                              else "nothing but the stop ever closes a position, so winners are never taken"))
    bounded = bool(risk.time_exit or risk.max_bars)
    checks.append(ReviewCheck("holding_period", "pass" if bounded else "warn",
                              "holding time is bounded" if bounded else "no time exit or bar limit: positions can be held over nights and weekends"))
    return checks


# ---- stage 5a: reading the code -----------------------------------------------

def review_code(source: str) -> list[ReviewCheck]:
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [ReviewCheck("parses", "fail", f"syntax error on line {error.lineno}: {error.msg}")]
    checks = [ReviewCheck("parses", "pass", f"{len(source.splitlines())} lines of valid Python")]

    imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {(node.module or "").split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    extra = sorted(imported - _ALLOWED_IMPORTS)
    checks.append(ReviewCheck("imports", "fail" if extra else "pass",
                              f"imports beyond numpy and pandas: {', '.join(extra)}" if extra else "imports numpy and pandas only"))

    calls = {node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    dunders = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute) and node.attr.startswith("__")}
    unsafe = sorted((calls & _FORBIDDEN_CALLS) | dunders)
    checks.append(ReviewCheck("safe_calls", "fail" if unsafe else "pass",
                              f"uses {', '.join(unsafe)}" if unsafe else "no file, network, import or dynamic-code calls"))

    def looks_ahead(node: ast.Call) -> bool:
        if not (isinstance(node.func, ast.Attribute) and node.func.attr == "shift" and node.args):
            return False
        arg = node.args[0]
        if isinstance(arg, ast.UnaryOp) and isinstance(arg.op, ast.USub):
            return True
        return isinstance(arg, ast.Constant) and isinstance(arg.value, (int, float)) and arg.value < 0

    forward = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call) and looks_ahead(node)]
    checks.append(ReviewCheck("no_forward_shift", "fail" if forward else "pass",
                              f"shifts data backwards from the future on line {forward[0]}" if forward else "no negative shifts: nothing reads a later bar"))

    defined = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    missing = sorted({"signals", "run", "simulate"} - defined)
    checks.append(ReviewCheck("entry_points", "fail" if missing else "pass",
                              f"missing {', '.join(missing)}" if missing else "defines signals(bars) and run(bars)"))
    return checks


# ---- stage 5b: running the code -----------------------------------------------

def _same(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if len(a) != len(b):
        return False
    if len(a) == 0:
        return True
    exact = ["entry_time", "exit_time", "direction", "exit_reason", "bars_held"]
    close = ["entry_price", "exit_price", "stop_price", "return_bps", "risk_bps", "size"]
    return (a[exact].reset_index(drop=True).equals(b[exact].reset_index(drop=True))
            and np.allclose(a[close].to_numpy(dtype=float), b[close].to_numpy(dtype=float), rtol=1e-9, atol=1e-12, equal_nan=True))


def run_generated(source: str, bars: pd.DataFrame) -> pd.DataFrame:
    """Execute a generated strategy module. Only ever called on code this package compiled."""
    namespace: dict = {}
    exec(compile(source, "<strategy>", "exec"), namespace)
    return namespace["run"](bars)


def check_strategy(spec: RuleSpec, source: str, bars: pd.DataFrame, limits: RuleRiskLimits) -> tuple[list[ReviewCheck], pd.DataFrame]:
    """Run the strategy on these bars and check its trades against its own rules."""
    checks: list[ReviewCheck] = []
    add = lambda name, ok, good, bad, soft=False: checks.append(ReviewCheck(name, "pass" if ok else ("warn" if soft else "fail"), good if ok else bad))
    bars = rt.prepare(bars)
    try:
        trades = run_rules(spec, bars)
    except Exception as error:
        return [ReviewCheck("runs", "fail", f"the strategy raised {type(error).__name__}: {error}")], pd.DataFrame()
    add("runs", True, f"ran over {len(bars):,} bars without error", "")

    try:
        generated = run_generated(source, bars)
        add("generated_code_matches_engine", _same(generated, trades), "the generated module produces the same trades as the engine",
            f"the generated module produced {len(generated)} trades, the engine {len(trades)}")
    except Exception as error:
        add("generated_code_matches_engine", False, "", f"the generated module raised {type(error).__name__}: {error}")
    add("deterministic", _same(run_rules(spec, bars), trades), "two runs give identical trades", "two runs on the same data disagree")

    # No look-ahead: trades that finished before a cut must not change when the data after the cut is removed.
    # Several cuts, because a single one only catches a leak if a trade happens to sit just before it.
    compared, broken_at = 0, None
    for fraction in LOOK_AHEAD_CUTS:
        cut = int(len(bars) * fraction)
        if cut < 2:
            continue
        boundary = bars.index[cut - 1]
        early = run_rules(spec, bars.iloc[:cut])
        early = early[(early["exit_reason"] != "end_of_data") & (early["exit_time"] < boundary)]
        reference = trades[trades["exit_time"] < boundary]
        compared += len(reference)
        if not _same(early, reference):
            broken_at = (fraction, len(early), len(reference))
            break
    add("no_look_ahead", broken_at is None,
        f"trades already closed are unchanged when later data is removed, at {len(LOOK_AHEAD_CUTS)} different cut-off points ({compared:,} comparisons)",
        f"removing the data after {broken_at[0]:.0%} of the history changes earlier trades ({broken_at[1]} versus {broken_at[2]}): the rules use information from the future" if broken_at else "")

    minimum = limits.min_trades_to_judge
    status = "pass" if len(trades) >= minimum else "warn" if len(trades) > 0 else "fail"
    checks.append(ReviewCheck("activity", status, f"{len(trades)} trades" + ("" if status == "pass" else f"; at least {minimum} are needed to judge a strategy" if len(trades) else ": the conditions never fire")))
    if len(trades) == 0:
        return checks, trades

    params = spec.params()
    step = int(bar_length(spec.timeframe).total_seconds() // 60)
    at_entry, at_exit = bars.loc[trades["entry_time"]], bars.loc[trades["exit_time"]]
    signal_minute = at_entry["minute"].to_numpy() - step
    inside = (signal_minute >= params["entry_start"]) & (signal_minute < params["entry_end"])
    add("entries_in_window", bool(inside.all()), f"every signal fell between {spec.entry_window.start} and {spec.entry_window.end} London time",
        f"{int((~inside).sum())} entries were signalled outside the entry window")
    if spec.vol_regime != "any":
        matches = at_entry["vol_regime"].to_numpy() == spec.vol_regime
        add("volatility_filter", bool(matches.all()), f"every trade was on a {spec.vol_regime}-volatility day", f"{int((~matches).sum())} trades were on days outside the {spec.vol_regime}-volatility regime")
    add("no_thin_days", not at_entry["thin"].to_numpy(dtype=bool).any(), "no trade was opened on a holiday or half-session", "trades were opened on thin days")

    direction = trades["direction"].to_numpy()
    allowed = {"long": {1}, "short": {-1}, "both": {1, -1}}[spec.direction]
    add("direction", set(np.unique(direction)) <= allowed, f"trades are {spec.direction if spec.direction != 'both' else 'long and short'} as specified", "trades were taken on a side the rules do not allow")
    if spec.direction == "both":
        longs, shorts = int((direction > 0).sum()), int((direction < 0).sum())
        add("both_sides_trade", longs > 0 and shorts > 0, f"{longs} long and {shorts} short trades", f"{longs} long and {shorts} short trades: one side never fires", soft=True)

    stop_side = np.sign(trades["entry_price"].to_numpy() - trades["stop_price"].to_numpy()) == direction
    sane = stop_side & (trades["risk_bps"].to_numpy() > 0)
    add("stops", bool(sane.all()), "every trade has a stop on the losing side of its entry", f"{int((~sane).sum())} trades have a missing or wrong-sided stop")
    size = trades["size"].to_numpy()
    add("position_size", bool(((size > 0) & (size <= spec.risk.max_leverage + 1e-9)).all()),
        f"largest position {size.max():.2f}x equity, within the {spec.risk.max_leverage:g}x cap", f"a position of {size.max():.2f}x equity exceeds the cap")

    stopped = trades[trades["exit_reason"] == "stop"]
    if len(stopped):
        worst = float(stopped["r_multiple"].min())
        honest = bool((stopped["r_multiple"] <= -1 + 1e-6).all())
        add("stop_losses", honest, f"every stop-out lost at least the planned risk; the worst lost {abs(worst):.1f}x it", "some stop-outs lost less than the stop distance, so stops are filled at impossible prices")
        add("gap_risk", worst >= -3.0, "no stop-out lost more than three times the planned risk", f"a gap through the stop lost {abs(worst):.1f}x the planned risk", soft=True)
    hit = trades[trades["exit_reason"] == "target"]
    if len(hit):
        add("targets", bool((hit["return_bps"] > 0).all()), "every target exit was a winning trade", "some target exits lost money")

    per_day = at_entry["day"].value_counts()
    add("trades_per_day", int(per_day.max()) <= spec.risk.max_trades_per_day, f"never more than {spec.risk.max_trades_per_day} trade{'s' if spec.risk.max_trades_per_day != 1 else ''} in a day", f"{int(per_day.max())} trades were taken in one day")

    if spec.risk.time_exit:
        limit = clock(spec.risk.time_exit)
        same_day = at_entry["day"].to_numpy() == at_exit["day"].to_numpy()
        on_time = same_day & (at_exit["minute"].to_numpy() <= limit)
        late = int((~on_time & (trades["exit_reason"].to_numpy() != "time")).sum())
        overnight = int((~same_day).sum())
        add("flat_by_time_exit", late == 0, f"no position outlived the {spec.risk.time_exit} close" + (f" ({overnight} were closed at the next open after a gap in the data)" if overnight else ""),
            f"{late} positions were still open after {spec.risk.time_exit}")
    if spec.risk.max_bars:
        add("bar_limit", int(trades["bars_held"].max()) <= spec.risk.max_bars, f"no trade was held longer than {spec.risk.max_bars} bars", f"a trade was held {int(trades['bars_held'].max())} bars")
    return checks, trades
