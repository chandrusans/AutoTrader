"""Coding Agent: compile a strategy spec into a standalone Python module.

The code is produced by this compiler from validated spec fields, not written
by a model, so it is always a faithful translation of the spec. The research
system itself never runs it (it runs the spec through ``signals.py``); the
module is for reading, reviewing and porting. The tests execute it against the
engine to prove both give identical portfolios.
"""

from __future__ import annotations

import ast

from .spec import PRICE_FIELDS, Condition, Operand, StrategySpec, describe_spec, style_of

_EXPRESSIONS = {
    "sma": "close.rolling({w}, min_periods={w}).mean()",
    "ema": "close.ewm(span={w}, min_periods={w}, adjust=False).mean()",
    "roc": "close / close.shift({w}) - 1.0",
    "zscore": "(close - close.rolling({w}, min_periods={w}).mean()) / close.rolling({w}, min_periods={w}).std().replace(0.0, np.nan)",
    "highest": "high.shift(1).rolling({w}, min_periods={w}).max()",
    "lowest": "low.shift(1).rolling({w}, min_periods={w}).min()",
    "volatility": "close.pct_change(fill_method=None).rolling({w}, min_periods={w}).std() * np.sqrt(252)",
    "rsi": "_rsi(close, {w})",
    "atr_pct": "_atr_pct(high, low, close, {w})",
}

_HELPERS = {
    "rsi": '''
def _rsi(close, window):
    """Wilder's relative strength index, 0 to 100."""
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rsi = 100.0 - 100.0 / (1.0 + gain / loss.replace(0.0, np.nan))
    return rsi.where(loss != 0.0, 100.0).where(gain.notna())
''',
    "atr_pct": '''
def _atr_pct(high, low, close, window):
    """Average true range as a fraction of the close."""
    previous = close.shift(1)
    true_range = np.maximum(high - low, np.maximum((high - previous).abs(), (low - previous).abs()))
    return true_range.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean() / close
''',
}

_ENGINE = '''
def _long_states(close, entry, exit_):
    """Per symbol: enter when `entry` is true, leave on `exit_`, the stop loss or the time limit.

    After any exit the entry condition must turn false before the symbol can be bought again.
    """
    prices, entry, exit_ = close.to_numpy(), entry.to_numpy(dtype=bool), exit_.to_numpy(dtype=bool)
    n_days, n_symbols = prices.shape
    holding = np.zeros(n_symbols, dtype=bool)
    armed = np.ones(n_symbols, dtype=bool)
    entry_price = np.full(n_symbols, np.nan)
    held_days = np.zeros(n_symbols, dtype=int)
    states = np.zeros((n_days, n_symbols), dtype=bool)
    for t in range(n_days):
        price = prices[t]
        valid = ~np.isnan(price)
        leaving = holding & (exit_[t] | ~valid)
        if STOP_LOSS_PCT is not None:
            with np.errstate(invalid="ignore"):
                leaving |= holding & (price <= entry_price * (1.0 - STOP_LOSS_PCT))
        if MAX_HOLDING_DAYS is not None:
            leaving |= holding & (held_days >= MAX_HOLDING_DAYS)
        holding &= ~leaving
        armed &= ~leaving
        armed |= ~entry[t]
        entering = ~holding & ~leaving & armed & entry[t] & valid
        holding |= entering
        entry_price[entering] = price[entering]
        held_days[entering] = 0
        held_days[holding] += 1
        states[t] = holding
    return states


def _rebalance_days(dates):
    """First trading day of each period, which is known on the day itself."""
    if REBALANCE == "daily":
        return np.ones(len(dates), dtype=bool)
    calendar = dates.isocalendar()
    period = (calendar.week.to_numpy() + 100 * calendar.year.to_numpy()) if REBALANCE == "weekly" else (dates.month.to_numpy() + 100 * dates.year.to_numpy())
    first = np.ones(len(dates), dtype=bool)
    first[1:] = period[1:] != period[:-1]
    return first


def _portfolio(close, states, rank, regime_ok):
    """Equal-weight the selected names, each at most 1 / MAX_POSITIONS of capital."""
    n_days, n_symbols = states.shape
    rebalance = _rebalance_days(close.index)
    weights = np.zeros((n_days, n_symbols))
    selected = np.zeros(n_symbols, dtype=bool)
    for t in range(n_days):
        if rebalance[t]:
            candidates = states[t].copy()
            if rank is not None:
                candidates &= ~np.isnan(rank[t])
                index = np.flatnonzero(candidates)
                best = index[np.argsort(rank[t][index], kind="stable")][:MAX_POSITIONS]
                selected = np.zeros(n_symbols, dtype=bool)
                selected[best] = True
            else:
                selected = candidates
        else:
            selected = selected & states[t]
        count = int(selected.sum())
        if count and regime_ok[t]:
            weights[t, selected] = 1.0 / max(count, MAX_POSITIONS)
    return pd.DataFrame(weights, index=close.index, columns=close.columns)
'''


def _comment(text: str) -> str:
    """Free text made safe for a single comment line."""
    return "".join(ch if ch.isprintable() else " " for ch in text).strip()


def _variable(operand: Operand) -> str:
    if operand.name in PRICE_FIELDS:
        return "open_" if operand.name == "open" else operand.name
    return f"{operand.name}_{operand.window}"


def _left(operand: Operand) -> str:
    if operand.name == "const":
        return f"pd.DataFrame({float(operand.value)!r}, index=close.index, columns=close.columns)"
    return _variable(operand)


def _right(operand: Operand) -> tuple[str, str]:
    """Expression for today and for yesterday."""
    if operand.name == "const":
        literal = repr(float(operand.value))
        return literal, literal
    name = _variable(operand)
    return name, f"{name}.shift(1)"


def _condition(cond: Condition) -> str:
    left = _left(cond.left)
    right, right_before = _right(cond.right)
    if cond.op in (">", "<"):
        return f"({left} {cond.op} {right})"
    now, before = (">", "<=") if cond.op == "crosses_above" else ("<", ">=")
    return f"(({left} {now} {right}) & ({left}.shift(1) {before} {right_before}))"


def render_python(spec: StrategySpec) -> str:
    """Source of a module exposing ``target_weights(open_, high, low, close, volume, benchmark=None)``."""
    windowed: dict[str, str] = {}
    for operand in spec.operands():
        if operand.name in _EXPRESSIONS:
            windowed[_variable(operand)] = _EXPRESSIONS[operand.name].format(w=int(operand.window))
    used = {operand.name for operand in spec.operands()}

    lines = [
        f"# {_comment(spec.name)}",
        f"# Generated by AutoTrader from strategy spec {spec.spec_hash()} ({style_of(spec)}). Regenerate rather than edit.",
        "#",
        f"# Hypothesis: {_comment(spec.hypothesis)}",
        f"# Rules: {_comment(describe_spec(spec))}",
        "#",
        "# Inputs are daily frames (rows: dates, columns: symbols). The result for each date is the",
        "# portfolio decided at that day's close; trade it at the next day's open.",
        "",
        "import numpy as np",
        "import pandas as pd",
        "",
        f"MAX_POSITIONS = {int(spec.max_positions)}",
        f"STOP_LOSS_PCT = {float(spec.stop_loss_pct)!r}" if spec.stop_loss_pct is not None else "STOP_LOSS_PCT = None",
        f"MAX_HOLDING_DAYS = {int(spec.max_holding_days)}" if spec.max_holding_days is not None else "MAX_HOLDING_DAYS = None",
        f'REBALANCE = "{spec.rebalance}"',
        "",
    ]
    for name in ("rsi", "atr_pct"):
        if name in used:
            lines += _HELPERS[name].strip("\n").split("\n") + ["", ""]
    lines += _ENGINE.strip("\n").split("\n") + ["", ""]

    lines.append("def target_weights(open_, high, low, close, volume, benchmark=None):")
    for name, expression in windowed.items():
        lines.append(f"    {name} = {expression}")
    if windowed:
        lines.append("")
    lines.append("    entry = " + " & ".join(_condition(c) for c in spec.entry))
    lines.append("    exit_ = " + (" | ".join(_condition(c) for c in spec.exit) if spec.exit else "~entry"))
    lines.append("    states = _long_states(close, entry, exit_)")
    lines.append("")
    if spec.ranking is not None:
        sign = "-" if spec.ranking.descending else ""
        lines.append(f"    rank = ({sign}{_left(spec.ranking.by)}).to_numpy(dtype=float)   # lowest value is picked first")
    else:
        lines.append("    rank = None")
    if spec.regime_filter is not None:
        lines.append(f"    regime_ok = {_condition(spec.regime_filter)}[benchmark].to_numpy(dtype=bool)")
    else:
        lines.append("    regime_ok = np.ones(len(close), dtype=bool)")
    lines.append("    return _portfolio(close, states, rank, regime_ok)")
    source = "\n".join(lines) + "\n"
    ast.parse(source)   # the compiler must never emit code that does not parse
    return source
