"""Research Agents, part 1: the proposer interface and a no-LLM baseline.

A proposer reads the research history and returns new strategy specs. The
baseline needs no API key: it samples classic strategy families and mutates
whatever has done best so far. It is the control the Fable proposer has to beat.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .spec import StrategySpec, style_of
from .validation import perturb


class ProposerError(RuntimeError):
    """The proposer could not produce strategies this round."""


class Proposer(Protocol):
    name: str

    def propose(self, objective: str, context: dict, k: int, data_summary: dict) -> list[StrategySpec]: ...


def _op(name: str, window: int = 0, value: float = 0.0) -> dict:
    return {"name": name, "window": window, "value": value}


def _cond(left: dict, op: str, right: dict) -> dict:
    return {"left": left, "op": op, "right": right}


def _regime(rng: np.random.Generator) -> dict | None:
    if rng.random() < 0.5:
        return None
    return _cond(_op("close"), ">", _op("sma", int(rng.choice([150, 200, 250]))))


def _trend(rng: np.random.Generator) -> dict:
    slow = int(rng.choice([100, 150, 200, 250]))
    fast = int(rng.choice([20, 40, 60]))
    return {
        "name": f"Trend {fast}/{slow}",
        "hypothesis": "Assets above their long-run average tend to keep trending; step aside when the trend breaks.",
        "entry": [_cond(_op("close"), ">", _op("sma", slow)), _cond(_op("sma", fast), ">", _op("sma", slow))],
        "exit": [_cond(_op("close"), "<", _op("sma", slow))],
        "ranking": {"by": _op("roc", int(rng.choice([60, 120]))), "descending": True},
        "regime_filter": None,
        "rebalance": str(rng.choice(["weekly", "monthly"])),
        "max_positions": int(rng.choice([4, 6, 8])),
    }


def _momentum(rng: np.random.Generator) -> dict:
    lookback = int(rng.choice([60, 90, 120, 180, 250]))
    return {
        "name": f"Momentum rotation {lookback}d",
        "hypothesis": "Recent relative winners keep outperforming for some months; rotate into the strongest assets.",
        "entry": [_cond(_op("roc", lookback), ">", _op("const", value=0.0))],
        "exit": [],
        "ranking": {"by": _op("roc", lookback), "descending": True},
        "regime_filter": _regime(rng),
        "rebalance": "monthly",
        "max_positions": int(rng.choice([3, 4, 5])),
        "stop_loss_pct": float(rng.choice([0.1, 0.15])) if rng.random() < 0.4 else None,
    }


def _mean_reversion(rng: np.random.Generator) -> dict:
    window = int(rng.choice([2, 3, 5, 14]))
    low = float(rng.choice([10, 20, 30]))
    return {
        "name": f"Dip buying RSI({window})<{low:g}",
        "hypothesis": "Sharp short-term selloffs inside a long-term uptrend tend to bounce within days.",
        "entry": [_cond(_op("rsi", window), "<", _op("const", value=low)), _cond(_op("close"), ">", _op("sma", 200))],
        "exit": [_cond(_op("rsi", window), ">", _op("const", value=float(rng.choice([55, 65, 75]))))],
        "ranking": {"by": _op("rsi", window), "descending": False},
        "regime_filter": None,
        "rebalance": "daily",
        "max_positions": int(rng.choice([4, 6])),
        "max_holding_days": int(rng.choice([5, 10, 15])),
    }


def _breakout(rng: np.random.Generator) -> dict:
    window = int(rng.choice([20, 55, 100, 150]))
    return {
        "name": f"Breakout {window}d",
        "hypothesis": "New highs after a long base mark the start of trends; ride them until a shorter-term low breaks.",
        "entry": [_cond(_op("close"), ">", _op("highest", window))],
        "exit": [_cond(_op("close"), "<", _op("lowest", max(window // 2, 5)))],
        "ranking": {"by": _op("roc", window), "descending": True},
        "regime_filter": _regime(rng),
        "rebalance": "daily",
        "max_positions": int(rng.choice([5, 8])),
    }


def _low_volatility(rng: np.random.Generator) -> dict:
    window = int(rng.choice([40, 60, 120]))
    return {
        "name": f"Calm uptrends vol({window})",
        "hypothesis": "Among assets in an uptrend, the least volatile deliver better risk-adjusted returns.",
        "entry": [_cond(_op("close"), ">", _op("sma", int(rng.choice([100, 200]))))],
        "exit": [],
        "ranking": {"by": _op("volatility", window), "descending": False},
        "regime_filter": None,
        "rebalance": "monthly",
        "max_positions": int(rng.choice([4, 6])),
    }


TEMPLATES = (_trend, _momentum, _mean_reversion, _breakout, _low_volatility)
TEMPLATE_STYLES = {"trend": _trend, "momentum": _momentum, "mean_reversion": _mean_reversion, "breakout": _breakout, "low_volatility": _low_volatility}


def mutate(spec: StrategySpec, rng: np.random.Generator) -> StrategySpec:
    """A nearby variant: jittered windows plus one structural change."""
    payload = perturb(spec, rng, 0.3).model_dump(mode="json")
    change = rng.integers(0, 4)
    if change == 0:
        payload["max_positions"] = int(min(max(payload["max_positions"] + rng.choice([-2, -1, 1, 2]), 1), 30))
    elif change == 1:
        payload["regime_filter"] = None if payload["regime_filter"] else _cond(_op("close"), ">", _op("sma", 200))
    elif change == 2:
        payload["rebalance"] = str(rng.choice([r for r in ("daily", "weekly", "monthly") if r != payload["rebalance"]]))
    else:
        payload["stop_loss_pct"] = None if payload["stop_loss_pct"] else float(rng.choice([0.08, 0.12, 0.2]))
    payload["name"] = (payload["name"].split(" ~")[0] + f" ~{rng.integers(100, 999)}")[:60]
    return StrategySpec.model_validate(payload)


def _holdout_rejected(item: dict) -> bool:
    outcome = item.get("outcome", "")
    return outcome.startswith("rejected") and "holdout" in outcome


class BaselineProposer:
    """Template sampling plus mutation of the current leaders. No LLM involved."""

    name = "baseline"

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def propose(self, objective: str, context: dict, k: int, data_summary: dict) -> list[StrategySpec]:
        rng = np.random.default_rng([self.seed, int(context.get("trials_so_far", 0))])
        leaders = [
            StrategySpec.model_validate({**item["spec"], "name": item["name"], "hypothesis": "Variant of an earlier leader: " + item["rules"][:500]})
            for item in [*context.get("passed_all_gates", []), *context.get("best_rejected_by_in_sample_sharpe", [])]
            if "spec" in item and not _holdout_rejected(item)   # never mine a family the holdout rejected
        ]
        focus = [s for s in context.get("research_plan", {}).get("focus_styles", []) if s in TEMPLATE_STYLES]
        templates = [TEMPLATE_STYLES[s] for s in focus] or list(TEMPLATES)
        if focus:
            leaders = [leader for leader in leaders if style_of(leader) in focus]
        specs: list[StrategySpec] = []
        seen: set[str] = set()
        attempts = 0
        while len(specs) < k and attempts < k * 20:
            attempts += 1
            if leaders and rng.random() < 0.5:
                candidate = mutate(leaders[int(rng.integers(len(leaders)))], rng)
            else:
                template = templates[int(rng.integers(len(templates)))]
                candidate = StrategySpec.model_validate(template(rng))
            if candidate.spec_hash() not in seen:
                seen.add(candidate.spec_hash())
                specs.append(candidate)
        return specs
