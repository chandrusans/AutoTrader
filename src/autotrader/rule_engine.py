"""Run a ``RuleSpec`` on a research dataset, and compile it to a standalone module.

Both paths go through ``rule_runtime``: the engine calls its functions, and the
generated module carries a verbatim copy of them. The only part written per
strategy is the handful of lines that build the entry and exit conditions.
"""

from __future__ import annotations

import ast
import inspect

import pandas as pd

from . import rule_runtime as rt
from .dataset import ResearchDataset
from .rulespec import BANDS, ONE_WINDOW, PRICES, RANGE_LEVELS, RuleCondition, RuleOperand, RuleSpec, describe_rules

_PRICE_VARIABLE = {"close": "close", "open": "open_", "high": "high", "low": "low"}


def _series(operand: RuleOperand, bars: pd.DataFrame, levels: tuple | None) -> pd.Series | float:
    name, window = operand.name, operand.window
    open_, high, low, close = bars["open"], bars["high"], bars["low"], bars["close"]
    if name == "const":
        return float(operand.value)
    if name in PRICES:
        return bars[name]
    if name in ("sma", "ema", "rsi", "roc", "bb_mid"):
        return getattr(rt, name)(close, window)
    if name in ("atr", "adx"):
        return getattr(rt, name)(high, low, close, window)
    if name == "highest":
        return rt.highest(high, window)
    if name == "lowest":
        return rt.lowest(low, window)
    if name == "move_atr":
        return rt.move_atr(high, low, close, window)
    if name in BANDS:
        return getattr(rt, name)(close, window, float(operand.value))
    if name == "range_high":
        return levels[0]
    if name == "range_low":
        return levels[1]
    raise ValueError(f"unknown indicator {name!r}")


def _evaluate(cond: RuleCondition, bars: pd.DataFrame, levels) -> pd.Series:
    left, right = _series(cond.left, bars, levels), _series(cond.right, bars, levels)
    if not isinstance(left, pd.Series):                       # a constant on the left: make it a series
        left = pd.Series(left, index=bars.index)
    before = right.shift(1) if isinstance(right, pd.Series) else right
    if cond.op == ">":
        return left > right
    if cond.op == "<":
        return left < right
    if cond.op == "crosses_above":
        return (left > right) & (left.shift(1) <= before)
    return (left < right) & (left.shift(1) >= before)


def signals(spec: RuleSpec, bars: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Long entry, short entry, long exit, short exit: one boolean per bar, known at that bar's close."""
    levels = rt.reference_range(bars, *(spec.params()[k] for k in ("range_start", "range_end"))) if spec.reference_range else None
    never = pd.Series(False, index=bars.index)

    def combine(conditions: list[RuleCondition], all_of: bool) -> pd.Series:
        if not conditions:
            return never
        out = _evaluate(conditions[0], bars, levels)
        for cond in conditions[1:]:
            out = (out & _evaluate(cond, bars, levels)) if all_of else (out | _evaluate(cond, bars, levels))
        return out.fillna(False)

    return combine(spec.long_entry, True), combine(spec.short_entry, True), combine(spec.long_exit, False), combine(spec.short_exit, False)


def run_rules(spec: RuleSpec, dataset: ResearchDataset | pd.DataFrame, state: dict | None = None) -> pd.DataFrame:
    """The trades this strategy takes on these bars. Gross of costs. ``state`` receives the position after the last bar."""
    bars = rt.prepare(dataset.bars if isinstance(dataset, ResearchDataset) else dataset)
    return rt.simulate(bars, *signals(spec, bars), spec.params(), state)


# ---- Coding Agent: the same strategy as a standalone Python module -----------

def _comment(text: str) -> str:
    return "".join(ch if ch.isprintable() else " " for ch in text).strip()


def _expression(operand: RuleOperand) -> str:
    name, window = operand.name, int(operand.window)
    if name == "const":
        return repr(float(operand.value))
    if name in PRICES:
        return _PRICE_VARIABLE[name]
    if name in ("sma", "ema", "rsi", "roc", "bb_mid"):
        return f"{name}(close, {window})"
    if name in ("atr", "adx", "move_atr"):
        return f"{name}(high, low, close, {window})"
    if name == "highest":
        return f"highest(high, {window})"
    if name == "lowest":
        return f"lowest(low, {window})"
    if name in BANDS:
        return f"{name}(close, {window}, {float(operand.value)!r})"
    return name                                              # range_high, range_low


def _variable(operand: RuleOperand) -> str | None:
    if operand.name in ONE_WINDOW:
        return f"{operand.name}_{operand.window}"
    if operand.name in BANDS:
        return f"{operand.name}_{operand.window}_{str(float(operand.value)).replace('.', 'p')}"
    return None


def _term(operand: RuleOperand, as_series: bool = False) -> str:
    if operand.name == "const":
        literal = repr(float(operand.value))
        return f"pd.Series({literal}, index=bars.index)" if as_series else literal
    return _variable(operand) or _expression(operand)


def _condition_source(cond: RuleCondition) -> str:
    left = _term(cond.left, as_series=True)
    right = _term(cond.right)
    if cond.op in (">", "<"):
        return f"({left} {cond.op} {right})"
    now, earlier = (">", "<=") if cond.op == "crosses_above" else ("<", ">=")
    before = right if cond.right.name == "const" else f"{right}.shift(1)"
    return f"(({left} {now} {right}) & ({left}.shift(1) {earlier} {before}))"


def _runtime_source() -> str:
    """rule_runtime.py without its module docstring and imports."""
    source = inspect.getsource(rt)
    tree = ast.parse(source)
    first = next(node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom)) and not (isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant)))
    return "\n".join(source.split("\n")[first.lineno - 1:]).rstrip() + "\n"


def render_rules(spec: RuleSpec) -> str:
    """Source of a module exposing ``signals(bars)`` and ``run(bars)`` for this strategy."""
    lines = [f"# {_comment(spec.name)}",
             f"# Generated by AutoTrader from rule spec {spec.spec_hash()} ({spec.family.replace('_', ' ')}). Regenerate rather than edit.",
             "#",
             f"# Hypothesis: {_comment(spec.hypothesis)}",
             "#"]
    lines += [f"# {_comment(line)}" for line in describe_rules(spec)]
    lines += ["#",
              "# Input: bars indexed by UTC timestamp with open, high, low, close. If the research dataset's",
              "# columns (day, minute, vol_regime, thin) are absent, day and minute are derived from the index,",
              "# no day is treated as thin, and a volatility filter other than 'any' will find no trades.",
              "# Output of run(): one row per trade, gross of costs.",
              "",
              "import numpy as np",
              "import pandas as pd",
              "",
              "PARAMS = {"]
    lines += [f"    {key!r}: {value!r}," for key, value in spec.params().items()]
    lines += ["}", "", "", _runtime_source().rstrip("\n"), "", ""]

    lines.append("def signals(bars):")
    lines.append('    """Entry and exit conditions for every bar, each known at that bar\'s close."""')
    lines.append("    bars = prepare(bars)")
    lines.append('    open_, high, low, close = bars["open"], bars["high"], bars["low"], bars["close"]')
    if spec.reference_range:
        lines.append('    range_high, range_low = reference_range(bars, PARAMS["range_start"], PARAMS["range_end"])')
    seen: dict[str, str] = {}
    for operand in spec.operands():
        variable = _variable(operand)
        if variable and variable not in seen:
            seen[variable] = _expression(operand)
            lines.append(f"    {variable} = {seen[variable]}")
    lines.append("    never = pd.Series(False, index=bars.index)")
    for label, conditions, joiner in (("long_entry", spec.long_entry, " & "), ("short_entry", spec.short_entry, " & "),
                                      ("long_exit", spec.long_exit, " | "), ("short_exit", spec.short_exit, " | ")):
        body = joiner.join(_condition_source(c) for c in conditions)
        lines.append(f"    {label} = ({body}).fillna(False)" if conditions else f"    {label} = never")
    lines.append("    return long_entry, short_entry, long_exit, short_exit")
    lines += ["", "",
              "def run(bars):",
              '    """The trades this strategy takes on these bars."""',
              "    bars = prepare(bars)",
              "    return simulate(bars, *signals(bars), PARAMS)",
              ""]
    source = "\n".join(lines)
    ast.parse(source)
    return source
