"""Formal strategy rules for one instrument: the precise form of a trading idea.

A ``RuleSpec`` leaves nothing to interpretation. It states when to go long and
short, when to get out, where the stop and target sit, during which hours
signals count, how much is risked, and on what bars. Two people (or two runs)
given the same spec and the same data get the same trades.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

FAMILIES = ("trend_following", "breakout", "mean_reversion", "momentum")
Family = Literal["trend_following", "breakout", "mean_reversion", "momentum"]

PRICES = ("close", "open", "high", "low")
ONE_WINDOW = ("sma", "ema", "rsi", "adx", "atr", "roc", "highest", "lowest", "bb_mid", "move_atr")
BANDS = ("bb_upper", "bb_lower")            # window, plus the band width in `value`
RANGE_LEVELS = ("range_high", "range_low")  # the day's reference range

RuleIndicator = Literal[
    "close", "open", "high", "low", "const",
    "sma", "ema", "rsi", "adx", "atr", "roc", "highest", "lowest", "bb_mid", "move_atr",
    "bb_upper", "bb_lower", "range_high", "range_low",
]

RULE_INDICATOR_HELP = {
    "close/open/high/low": "the bar's prices; window and value are ignored",
    "const": "a fixed number given in value",
    "sma, ema": "simple and exponential moving average of close over window bars",
    "rsi": "Wilder RSI of close over window bars, 0 to 100",
    "adx": "average directional index over window bars, 0 to 100: trend strength, not direction",
    "atr": "average true range over window bars, in price units",
    "roc": "rate of change, close / close[window bars ago] - 1",
    "highest, lowest": "highest high / lowest low of the previous window bars, excluding the current bar",
    "bb_mid": "middle Bollinger band: sma of close over window bars",
    "bb_upper, bb_lower": "Bollinger bands: sma over window bars plus or minus value standard deviations",
    "move_atr": "price change over window bars divided by ATR(14): strength relative to noise",
    "range_high, range_low": "high and low of the day's reference range; unavailable until that range has closed",
}


def clock(text: str) -> int:
    """'08:30' as minutes after midnight."""
    match = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)", text.strip())
    if not match:
        raise ValueError(f"{text!r} is not a time like 08:30")
    return int(match.group(1)) * 60 + int(match.group(2))


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RuleOperand(_Strict):
    name: RuleIndicator
    window: int = Field(0, ge=0, le=500, description="Lookback in bars; 0 when the indicator takes none.")
    value: float = Field(0.0, description="The number for 'const', or the band width for bb_upper and bb_lower.")

    @model_validator(mode="after")
    def _check(self) -> "RuleOperand":
        if self.name in ONE_WINDOW + BANDS and self.window < 2:
            raise ValueError(f"{self.name} needs a window of at least 2")
        if self.name in BANDS and not 0.1 <= self.value <= 5.0:
            raise ValueError(f"{self.name} needs a band width in value, between 0.1 and 5")
        return self

    def label(self) -> str:
        if self.name == "const":
            return f"{self.value:g}"
        if self.name in PRICES + RANGE_LEVELS:
            return self.name
        if self.name in BANDS:
            return f"{self.name}({self.window}, {self.value:g})"
        return f"{self.name}({self.window})"


class RuleCondition(_Strict):
    left: RuleOperand
    op: Literal[">", "<", "crosses_above", "crosses_below"]
    right: RuleOperand

    def label(self) -> str:
        return f"{self.left.label()} {self.op.replace('_', ' ')} {self.right.label()}"


class Window(_Strict):
    """A span of the trading day, in London time. Daylight saving follows London's clocks."""

    start: str = Field(description="HH:MM, London time")
    end: str = Field(description="HH:MM, London time")

    @model_validator(mode="after")
    def _check(self) -> "Window":
        if clock(self.start) >= clock(self.end):
            raise ValueError("a window must end after it starts, on the same day")
        return self


class Stop(_Strict):
    """Where the protective stop goes. Every strategy must have one."""

    type: Literal["atr", "percent", "range"] = Field(description="atr: value x ATR at the signal; percent: value as a fraction of entry price; range: the far side of the reference range")
    value: float = Field(0.0, ge=0.0, le=20.0)

    @model_validator(mode="after")
    def _check(self) -> "Stop":
        if self.type == "atr" and not 0.1 <= self.value <= 20:
            raise ValueError("an ATR stop needs a multiple between 0.1 and 20")
        if self.type == "percent" and not 0.0001 <= self.value <= 0.2:
            raise ValueError("a percent stop needs a fraction between 0.0001 and 0.2")
        return self


class Target(_Strict):
    type: Literal["atr", "percent", "r"] = Field(description="atr: value x ATR; percent: fraction of entry price; r: value x the stop distance")
    value: float = Field(gt=0.0, le=50.0)


class Risk(_Strict):
    stop: Stop
    target: Optional[Target] = None
    trail_atr: Optional[float] = Field(None, ge=0.2, le=20.0, description="Trailing stop: after each close, move the stop to this many ATRs behind the close if that is closer")
    time_exit: Optional[str] = Field(None, description="HH:MM London time by which any position is closed; null lets positions run overnight")
    max_bars: Optional[int] = Field(None, ge=1, le=5000, description="Close a position after this many bars")
    risk_per_trade: float = Field(0.005, gt=0.0, le=0.05, description="Fraction of equity lost if the stop is hit")
    max_leverage: float = Field(1.0, gt=0.0, le=20.0, description="Cap on position notional as a multiple of equity")
    max_trades_per_day: int = Field(1, ge=1, le=20)
    atr_window: int = Field(14, ge=2, le=200)

    @field_validator("time_exit")
    @classmethod
    def _valid_time(cls, value):
        if value is not None:
            clock(value)
        return value


class RuleSpec(_Strict):
    """A single-instrument strategy, long and/or short, on bars of one timeframe.

    Long entry conditions must all be true to go long; short entry conditions
    must all be true to go short. If both sides fire on the same bar, nothing
    is traded. Any exit condition closes the position. Signals only count on
    bars inside the entry window, on days matching the volatility filter, and
    while fewer than max_trades_per_day trades have been taken that day.
    """

    name: str = Field(min_length=3, max_length=70)
    hypothesis: str = Field(min_length=10, max_length=600)
    family: Family
    symbol: str = Field(min_length=2, max_length=12)
    timeframe: Literal["5m", "15m", "30m", "1h"] = "15m"
    direction: Literal["long", "short", "both"] = "both"
    long_entry: list[RuleCondition] = Field(default_factory=list, max_length=5)
    short_entry: list[RuleCondition] = Field(default_factory=list, max_length=5)
    long_exit: list[RuleCondition] = Field(default_factory=list, max_length=4)
    short_exit: list[RuleCondition] = Field(default_factory=list, max_length=4)
    entry_window: Window = Window(start="00:00", end="23:59")
    reference_range: Optional[Window] = Field(None, description="The window whose high and low define range_high and range_low")
    vol_regime: Literal["any", "high", "low"] = Field("any", description="Trade only on days entering in this volatility regime")
    risk: Risk

    @model_validator(mode="after")
    def _check(self) -> "RuleSpec":
        if self.direction in ("long", "both") and not self.long_entry:
            raise ValueError("a strategy that can go long needs long entry conditions")
        if self.direction in ("short", "both") and not self.short_entry:
            raise ValueError("a strategy that can go short needs short entry conditions")
        uses_range = any(o.name in RANGE_LEVELS for o in self.operands()) or self.risk.stop.type == "range"
        if uses_range and self.reference_range is None:
            raise ValueError("range_high, range_low and a 'range' stop need a reference_range")
        if self.reference_range and clock(self.reference_range.end) > clock(self.entry_window.start) and uses_range:
            raise ValueError("the entry window must start after the reference range has closed")
        if self.risk.time_exit and clock(self.risk.time_exit) <= clock(self.entry_window.start):
            raise ValueError("the time exit must come after the entry window opens")
        return self

    def conditions(self) -> list[RuleCondition]:
        return [*self.long_entry, *self.short_entry, *self.long_exit, *self.short_exit]

    def operands(self) -> list[RuleOperand]:
        return [side for cond in self.conditions() for side in (cond.left, cond.right)]

    def canonical(self) -> dict:
        payload = self.model_dump(mode="json", exclude={"name", "hypothesis"})
        if payload["risk"].get("trail_atr") is None:
            payload["risk"].pop("trail_atr", None)          # absent and null are the same rule
        return payload

    def spec_hash(self) -> str:
        blob = json.dumps(self.canonical(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def params(self) -> dict:
        """The numbers the runtime needs, as plain values."""
        risk = self.risk
        return {
            "direction": self.direction,
            "entry_start": clock(self.entry_window.start), "entry_end": clock(self.entry_window.end),
            "range_start": clock(self.reference_range.start) if self.reference_range else None,
            "range_end": clock(self.reference_range.end) if self.reference_range else None,
            "vol_regime": self.vol_regime,
            "stop_type": risk.stop.type, "stop_value": float(risk.stop.value),
            "target_type": risk.target.type if risk.target else None,
            "target_value": float(risk.target.value) if risk.target else None,
            "time_exit": clock(risk.time_exit) if risk.time_exit else None,
            "trail_value": float(risk.trail_atr) if risk.trail_atr is not None else None,
            "max_bars": risk.max_bars, "max_trades_per_day": risk.max_trades_per_day,
            "risk_per_trade": float(risk.risk_per_trade), "max_leverage": float(risk.max_leverage),
            "atr_window": risk.atr_window,
        }


def describe_rules(spec: RuleSpec) -> list[str]:
    """The rules in plain sentences, one per line."""
    join = lambda conditions, word: f" {word} ".join(c.label() for c in conditions)
    lines = [f"Instrument and bars: {spec.symbol}, {spec.timeframe}."]
    if spec.reference_range:
        lines.append(f"Reference range: the high and low between {spec.reference_range.start} and {spec.reference_range.end} London time.")
    if spec.direction in ("long", "both"):
        lines.append(f"Go long when {join(spec.long_entry, 'and')}.")
    if spec.direction in ("short", "both"):
        lines.append(f"Go short when {join(spec.short_entry, 'and')}.")
    lines.append(f"Signals count between {spec.entry_window.start} and {spec.entry_window.end} London time"
                 + ("" if spec.vol_regime == "any" else f", only on days that begin in the {spec.vol_regime}-volatility regime")
                 + f", at most {spec.risk.max_trades_per_day} per day. Entry is at the next bar's open.")
    if spec.long_exit and spec.direction in ("long", "both"):
        lines.append(f"Close a long when {join(spec.long_exit, 'or')}.")
    if spec.short_exit and spec.direction in ("short", "both"):
        lines.append(f"Close a short when {join(spec.short_exit, 'or')}.")
    stop = spec.risk.stop
    lines.append("Stop: " + {"atr": f"{stop.value:g} x ATR({spec.risk.atr_window}) from entry",
                             "percent": f"{stop.value:.2%} from entry",
                             "range": "the far side of the reference range"}[stop.type] + ".")
    if spec.risk.target:
        target = spec.risk.target
        lines.append("Target: " + {"atr": f"{target.value:g} x ATR({spec.risk.atr_window}) from entry",
                                   "percent": f"{target.value:.2%} from entry",
                                   "r": f"{target.value:g} times the stop distance"}[target.type] + ".")
    if spec.risk.trail_atr is not None:
        lines.append(f"Trailing stop: after each close the stop moves to {spec.risk.trail_atr:g} x ATR({spec.risk.atr_window}) behind the close, never backwards.")
    if spec.risk.time_exit:
        lines.append(f"Any open position is closed at {spec.risk.time_exit} London time.")
    if spec.risk.max_bars:
        lines.append(f"A position is closed after {spec.risk.max_bars} bars.")
    lines.append(f"Size: risk {spec.risk.risk_per_trade:.2%} of equity to the stop, capped at {spec.risk.max_leverage:g}x equity.")
    return lines
