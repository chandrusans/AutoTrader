"""Strategy Engine, part 1: the declarative strategy specification.

A strategy is data, never code. The research agent can only combine the
indicators and operators below, and every spec is validated before use, so
nothing an LLM writes is ever executed.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

PRICE_FIELDS = ("close", "open", "high", "low", "volume")
WINDOWED = ("sma", "ema", "rsi", "roc", "zscore", "highest", "lowest", "atr_pct", "volatility")

IndicatorName = Literal[
    "close", "open", "high", "low", "volume", "const",
    "sma", "ema", "rsi", "roc", "zscore", "highest", "lowest", "atr_pct", "volatility",
]

INDICATOR_HELP = {
    "close/open/high/low/volume": "the day's bar; window and value are ignored",
    "const": "a fixed number given in value, e.g. 30 for an RSI level",
    "sma": "simple moving average of close over window days",
    "ema": "exponential moving average of close with span window",
    "rsi": "Wilder RSI of close over window days, 0 to 100",
    "roc": "rate of change, close / close[window days ago] - 1",
    "zscore": "(close - sma) / rolling standard deviation of close over window days",
    "highest": "highest high of the previous window days, excluding today",
    "lowest": "lowest low of the previous window days, excluding today",
    "atr_pct": "average true range over window days divided by close",
    "volatility": "annualised standard deviation of daily returns over window days",
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Operand(_Strict):
    """One side of a comparison: an indicator, a price field or a constant."""

    name: IndicatorName
    window: int = Field(0, ge=0, le=400, description="Lookback in trading days; 0 for price fields and const.")
    value: float = Field(0.0, description="Only used when name is 'const'.")

    @model_validator(mode="after")
    def _check(self) -> "Operand":
        if self.name in WINDOWED and self.window < 2:
            raise ValueError(f"{self.name} needs a window of at least 2")
        return self

    def key(self) -> tuple:
        if self.name == "const":
            return ("const", 0, float(self.value))
        if self.name in PRICE_FIELDS:
            return (self.name, 0, 0.0)
        return (self.name, int(self.window), 0.0)


class Condition(_Strict):
    left: Operand
    op: Literal[">", "<", "crosses_above", "crosses_below"]
    right: Operand


class Ranking(_Strict):
    """Cross-sectional selection: keep the best names by one indicator."""

    by: Operand
    descending: bool = Field(True, description="True keeps the highest values, False the lowest.")


class StrategySpec(_Strict):
    """A long-only daily strategy over a fixed universe.

    A symbol becomes a candidate when every entry condition is true, and stops
    being one when any exit condition is true, its stop loss is hit, or it has
    been held too long. With no exit conditions, it exits when the entry
    conditions stop holding. After any exit the entry conditions must turn
    false before the symbol can be entered again.

    On each rebalance day the candidates are ranked (if a ranking is given) and
    the top ``max_positions`` are held at equal weight, each at most
    1 / max_positions. Between rebalances, names that exit are dropped and
    their weight sits in cash. If a regime filter is given and is false for the
    benchmark, the whole portfolio is in cash.
    """

    name: str = Field(min_length=3, max_length=60)
    hypothesis: str = Field(min_length=10, max_length=600, description="Why this should make money.")
    entry: list[Condition] = Field(min_length=1, max_length=4)
    exit: list[Condition] = Field(default_factory=list, max_length=4)
    ranking: Optional[Ranking] = None
    regime_filter: Optional[Condition] = None
    rebalance: Literal["daily", "weekly", "monthly"] = "weekly"
    max_positions: int = Field(5, ge=1, le=30)
    stop_loss_pct: Optional[float] = Field(None, gt=0.0, le=0.5)
    max_holding_days: Optional[int] = Field(None, ge=1, le=500)

    def canonical(self) -> dict:
        """Everything that changes behaviour; the name and hypothesis do not."""
        payload = self.model_dump(mode="json", exclude={"name", "hypothesis"})
        return payload

    def spec_hash(self) -> str:
        blob = json.dumps(self.canonical(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def family_hash(self) -> str:
        """Same for strategies that differ only in their numbers.

        Two specs with the same indicators and operators but different windows,
        thresholds, position counts or rebalance frequency are one family.
        """

        def strip(node):
            if isinstance(node, dict):
                if "window" in node and "value" in node:
                    return {"name": node["name"]}
                return {key: strip(value) for key, value in node.items()}
            if isinstance(node, list):
                return [strip(item) for item in node]
            return node

        payload = strip(self.canonical())
        payload.pop("max_positions", None)
        payload.pop("rebalance", None)
        payload["stop_loss_pct"] = payload.get("stop_loss_pct") is not None
        payload["max_holding_days"] = payload.get("max_holding_days") is not None
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    def operands(self) -> list[Operand]:
        found: list[Operand] = []
        for cond in [*self.entry, *self.exit, *([self.regime_filter] if self.regime_filter else [])]:
            found += [cond.left, cond.right]
        if self.ranking:
            found.append(self.ranking.by)
        return found

    def max_window(self) -> int:
        return max((o.window for o in self.operands()), default=0)

    def n_parameters(self) -> int:
        """Rough count of tunable numbers, a proxy for how easy it is to overfit."""
        count = sum(1 for o in self.operands() if o.name in WINDOWED or o.name == "const")
        count += 1  # max_positions
        count += self.stop_loss_pct is not None
        count += self.max_holding_days is not None
        return int(count)


STYLES = ("trend", "momentum", "breakout", "mean_reversion", "low_volatility")


def style_of(spec: StrategySpec) -> str:
    """A plain label for the kind of idea a spec expresses."""
    entry_left = {c.left.name for c in spec.entry}
    entry_names = entry_left | {c.right.name for c in spec.entry}
    if {"highest", "lowest"} & entry_names:
        return "breakout"
    if any(c.left.name in ("rsi", "zscore") and c.op in ("<", "crosses_below") for c in spec.entry):
        return "mean_reversion"
    if spec.ranking and spec.ranking.by.name in ("volatility", "atr_pct") and not spec.ranking.descending:
        return "low_volatility"
    if "roc" in entry_left:
        return "momentum"
    if {"sma", "ema"} & entry_names:
        return "trend"
    return "other"


def describe_spec(spec: StrategySpec) -> str:
    """One readable line per rule, for reports."""

    def op(o: Operand) -> str:
        if o.name == "const":
            return f"{o.value:g}"
        return o.name if o.name in PRICE_FIELDS else f"{o.name}({o.window})"

    def cond(c: Condition) -> str:
        return f"{op(c.left)} {c.op} {op(c.right)}"

    lines = [f"enter when {' and '.join(cond(c) for c in spec.entry)}"]
    lines.append(f"exit when {' or '.join(cond(c) for c in spec.exit)}" if spec.exit else "exit when entry stops holding")
    if spec.ranking:
        lines.append(f"hold top {spec.max_positions} by {op(spec.ranking.by)} ({'highest' if spec.ranking.descending else 'lowest'})")
    else:
        lines.append(f"hold all candidates, each at most 1/{spec.max_positions}")
    if spec.regime_filter:
        lines.append(f"only when benchmark {cond(spec.regime_filter)}")
    lines.append(f"rebalance {spec.rebalance}")
    if spec.stop_loss_pct:
        lines.append(f"stop loss {spec.stop_loss_pct:.0%}")
    if spec.max_holding_days:
        lines.append(f"max hold {spec.max_holding_days} days")
    return "; ".join(lines)
