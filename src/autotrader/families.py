"""The four strategy families, and a rule-based way to turn a sentence into formal rules.

Each family is one well-known construction, stated exactly:

    trend following   EMA 50/200 with ADX as the strength filter
    breakout          the high and low of a session range
    mean reversion    Bollinger Bands with RSI
    momentum          price strength measured in ATRs

``formalize_by_rules`` is the stand-in for the Strategy Researcher when no model
is available. It cannot read nuance, so every choice it makes that the sentence
did not specify is written down as an assumption.
"""

from __future__ import annotations

from .rulespec import RuleSpec


def _o(name: str, window: int = 0, value: float = 0.0) -> dict:
    return {"name": name, "window": window, "value": value}


def _c(left: dict, op: str, right: dict) -> dict:
    return {"left": left, "op": op, "right": right}


def trend_following(symbol: str, timeframe: str) -> dict:
    return {
        "name": "EMA 50/200 trend with ADX filter", "family": "trend_following", "symbol": symbol, "timeframe": timeframe,
        "hypothesis": "When the 50-bar average is above the 200-bar average and ADX shows a strong trend, pullbacks to the 50-bar average resume in the trend's direction.",
        "direction": "both",
        "long_entry": [_c(_o("ema", 50), ">", _o("ema", 200)), _c(_o("adx", 14), ">", _o("const", value=25)), _c(_o("close"), "crosses_above", _o("ema", 50))],
        "short_entry": [_c(_o("ema", 50), "<", _o("ema", 200)), _c(_o("adx", 14), ">", _o("const", value=25)), _c(_o("close"), "crosses_below", _o("ema", 50))],
        "long_exit": [_c(_o("ema", 50), "<", _o("ema", 200))],
        "short_exit": [_c(_o("ema", 50), ">", _o("ema", 200))],
        "entry_window": {"start": "07:00", "end": "20:00"},
        "risk": {"stop": {"type": "atr", "value": 2.5}, "target": {"type": "r", "value": 2.0}, "max_bars": 96, "max_trades_per_day": 2},
    }


def breakout(symbol: str, timeframe: str, session: str = "overnight") -> dict:
    """session 'overnight': range 00:00-08:00, traded in the London morning.
    session 'london': range of the London morning before New York opens, traded in the overlap."""
    if session == "london":
        reference, window, flat, label = {"start": "08:00", "end": "13:00"}, {"start": "13:00", "end": "16:30"}, "20:00", "London-morning"
    else:
        reference, window, flat, label = {"start": "00:00", "end": "08:00"}, {"start": "08:00", "end": "12:00"}, "16:00", "overnight"
    return {
        "name": f"{label.capitalize()} range breakout", "family": "breakout", "symbol": symbol, "timeframe": timeframe,
        "hypothesis": f"A close outside the {label} range marks the start of a directional move that lasts into the rest of the session.",
        "direction": "both",
        "long_entry": [_c(_o("close"), ">", _o("range_high"))],
        "short_entry": [_c(_o("close"), "<", _o("range_low"))],
        "entry_window": window, "reference_range": reference,
        "risk": {"stop": {"type": "atr", "value": 2.0}, "target": {"type": "r", "value": 2.0}, "time_exit": flat, "max_trades_per_day": 1},
    }


def mean_reversion(symbol: str, timeframe: str) -> dict:
    return {
        "name": "Bollinger Band reversal with RSI", "family": "mean_reversion", "symbol": symbol, "timeframe": timeframe,
        "hypothesis": "A close outside the Bollinger Bands with RSI at an extreme is an overreaction that reverts to the middle band.",
        "direction": "both",
        "long_entry": [_c(_o("close"), "<", _o("bb_lower", 20, 2.0)), _c(_o("rsi", 14), "<", _o("const", value=30))],
        "short_entry": [_c(_o("close"), ">", _o("bb_upper", 20, 2.0)), _c(_o("rsi", 14), ">", _o("const", value=70))],
        "long_exit": [_c(_o("close"), ">", _o("bb_mid", 20))],
        "short_exit": [_c(_o("close"), "<", _o("bb_mid", 20))],
        "entry_window": {"start": "07:00", "end": "20:00"},
        "risk": {"stop": {"type": "atr", "value": 2.0}, "max_bars": 32, "max_trades_per_day": 2},
    }


def momentum(symbol: str, timeframe: str) -> dict:
    return {
        "name": "ATR-scaled price strength", "family": "momentum", "symbol": symbol, "timeframe": timeframe,
        "hypothesis": "A move of more than two average true ranges within three hours shows unusual strength that continues for several more bars.",
        "direction": "both",
        "long_entry": [_c(_o("move_atr", 12), ">", _o("const", value=2.0))],
        "short_entry": [_c(_o("move_atr", 12), "<", _o("const", value=-2.0))],
        "entry_window": {"start": "07:00", "end": "19:00"},
        "risk": {"stop": {"type": "atr", "value": 1.5}, "target": {"type": "atr", "value": 3.0}, "max_bars": 16, "max_trades_per_day": 2},
    }


TEMPLATES = {"trend_following": trend_following, "breakout": breakout, "mean_reversion": mean_reversion, "momentum": momentum}

_FAMILY_WORDS = {
    "breakout": ("breakout", "break out", "breaks above", "breaks below", "session high", "session low", "range high", "range low"),
    "trend_following": ("trend", "ema", "adx", "moving average"),
    "mean_reversion": ("mean reversion", "mean-reversion", "revert", "bollinger", "oversold", "overbought", "fade"),
    "momentum": ("momentum", "price strength", "continuation", "strong move"),
}


def formalize_by_rules(hypothesis: str, symbol: str, timeframe: str, family: str | None = None) -> tuple[list[RuleSpec], list[str]]:
    """Formal strategies for a hypothesis, and the assumptions made in writing them."""
    text = hypothesis.lower()
    assumptions: list[str] = []

    families = [family] if family else [name for name, words in _FAMILY_WORDS.items() if any(word in text for word in words)]
    named = bool(families)
    if not families:
        families = list(TEMPLATES)
        assumptions.append("The hypothesis names no strategy family, so one strategy was written for each of the four.")

    wants_long = any(word in text for word in ("above", "long", "buy", "upward", "upside"))
    wants_short = any(word in text for word in ("below", "short", "sell", "downward", "downside"))
    direction = "long" if wants_long and not wants_short else "short" if wants_short and not wants_long else "both"
    if direction != "both":
        assumptions.append(f"The hypothesis speaks of one side only, so the strategy trades {direction} only.")

    regimes = ["any"]
    if "volatil" in text:
        regimes = ["high", "low"]
        assumptions.append("'Depending on volatility' was made testable as two strategies, identical except that one trades only on days "
                           "entering in the high-volatility regime and the other only in the low one (prior 20-day realised volatility "
                           "against its one-year median).")

    specs = []
    for name in families:
        if name == "breakout":
            london = "london" in text and ("session high" in text or "session low" in text or "london-session" in text or "london session" in text)
            payload = breakout(symbol, timeframe, "london" if london else "overnight")
            if london:
                assumptions.append("'London-session high' was read as the high of the London morning before New York opens (08:00 to 13:00 London); "
                                   "breakouts count from 13:00 to 16:30 and positions are closed by 20:00.")
            else:
                assumptions.append("No session was named, so the range is the overnight one (00:00 to 08:00 London), traded until 12:00 and closed by 16:00.")
            assumptions.append("A breakout is a 15-minute close beyond the range, entered at the next bar's open; the stop is 2 ATR and the target twice the stop distance.")
        else:
            payload = TEMPLATES[name](symbol, timeframe)
            assumptions.append(f"The {name.replace('_', ' ')} rules use the family's standard construction and parameters; the hypothesis did not specify them.")
        if named and len(hypothesis.strip()) >= 10:          # otherwise each family keeps its own stated hypothesis
            payload["hypothesis"] = hypothesis.strip()[:600]
        payload["direction"] = direction
        if direction == "long":
            payload.pop("short_entry", None), payload.pop("short_exit", None)
        elif direction == "short":
            payload.pop("long_entry", None), payload.pop("long_exit", None)
        for regime in regimes:
            variant = {**payload, "vol_regime": regime}
            if regime != "any":
                variant["name"] = f"{payload['name']}, {regime} volatility"
            specs.append(RuleSpec.model_validate(variant))
    return specs, list(dict.fromkeys(assumptions))
