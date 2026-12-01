"""Controlled Deployment: human approval, then simulated paper trading.

Nothing here can reach a real broker. A strategy trades in the internal paper
ledger only after it has passed validation and a named person has approved it.
The ledger follows the same timeline as the backtest: targets decided at one
close are filled at the next open.
"""

from __future__ import annotations

import math
from typing import Callable

import pandas as pd

from .config import Settings
from .data import MarketData
from .registry import Registry
from .risk import Order, apply_limits, pre_trade_violations
from .signals import target_weights

MIN_TRADE_WEIGHT = 0.005   # ignore rebalancing trades smaller than 0.5% of equity


class DeploymentError(RuntimeError):
    """A deployment step was refused."""


def last_closed_day(now: pd.Timestamp | None = None) -> pd.Timestamp:
    """The latest date whose daily bar is final: today once it is 16:30 in New York, otherwise yesterday.

    A data source asked during the session returns today's bar half-formed. Stepping on it would
    book a price that is not the close and the day would never be corrected.
    """
    now = pd.Timestamp.now(tz="America/New_York") if now is None else pd.Timestamp(now).tz_convert("America/New_York")
    today = now.tz_localize(None).normalize()
    return today if (now.hour, now.minute) >= (16, 30) else today - pd.Timedelta(days=1)


def approve(registry: Registry, experiment_id: int, approved_by: str, note: str | None = None) -> None:
    """Record a human sign-off. Only validated strategies can be approved."""
    if not approved_by or not approved_by.strip():
        raise DeploymentError("approval needs the name of the person approving")
    experiment = registry.get(experiment_id)
    if experiment["status"] != "validated":
        raise DeploymentError(
            f"experiment {experiment_id} is '{experiment['status']}'; only a validated strategy can be approved"
        )
    registry.add_approval(experiment_id, approved_by.strip(), note)


def deploy(registry: Registry, experiment_id: int, equity: float, dataset: dict) -> int:
    """Start paper trading an approved strategy. Returns the deployment id."""
    experiment = registry.get(experiment_id)
    if experiment["status"] != "approved" or registry.approval(experiment_id) is None:
        raise DeploymentError(
            f"experiment {experiment_id} is '{experiment['status']}'; it must be approved by a person before deployment"
        )
    if equity <= 0:
        raise DeploymentError("starting equity must be positive")
    return registry.create_deployment(experiment_id, "paper", float(equity), dataset)


def _price(frame, date, symbol) -> float:
    value = frame.at[date, symbol]
    return float(value) if value == value else float("nan")


def step(
    registry: Registry,
    deployment_id: int,
    data: MarketData,
    settings: Settings,
    start: str | None = None,
    log: Callable[[str], None] = print,
    now: pd.Timestamp | None = None,
) -> list[dict]:
    """Advance a paper deployment through every new trading day in ``data`` whose bar is final.

    On each day: fill yesterday's targets at the open, mark the book at the
    close, check the loss limits, then decide the targets for tomorrow. A
    paused deployment is still stepped so that it gets flattened and its
    equity keeps being recorded, but it takes no new positions.
    """
    deployment = registry.deployment(deployment_id)
    if deployment["status"] == "stopped":
        raise DeploymentError(f"deployment {deployment_id} is stopped: {deployment['status_reason'] or 'no reason recorded'}")
    paused = deployment["status"] == "paused"
    experiment = registry.get(deployment["experiment_id"])
    spec = experiment["spec"]

    if deployment["last_date"]:
        days = data.dates[data.dates > deployment["last_date"]]
    elif start:
        days = data.dates[data.dates >= start]
    else:
        days = data.dates[data.dates <= last_closed_day(now)][-1:]
    days = days[days <= last_closed_day(now)]                 # never step a day that is still trading
    if len(days) == 0:
        return []

    # Targets are causal, so one pass over the full history gives every day's decision.
    targets = apply_limits(target_weights(spec, data, settings.benchmark), data, settings.risk)

    cash = float(deployment["cash"])
    positions = registry.positions(deployment_id)
    pending, pending_date = deployment["pending"], deployment["pending_date"]
    curve = registry.equity_curve(deployment_id)
    previous_equity = curve[-1]["equity"] if curve else float(deployment["initial_equity"])
    peak = max([float(deployment["initial_equity"]), *[row["equity"] for row in curve]])
    rate = settings.costs.rate
    reports: list[dict] = []

    for date in days:
        day = str(date.date())
        fills: list[tuple] = []
        note = ""

        # 1. Fill the targets decided at the previous close, at today's open.
        if pending is not None:
            opens = {s: _price(data.open, date, s) for s in set(positions) | set(pending)}
            tradable = {s for s, p in opens.items() if not math.isnan(p) and p > 0}
            equity_open = cash + sum(q * opens[s] for s, q in positions.items() if s in tradable)
            current = {s: positions.get(s, 0.0) * opens[s] / equity_open for s in tradable}
            wanted = {s: float(pending.get(s, 0.0)) for s in tradable}
            orders = [
                Order(s, wanted[s] - current.get(s, 0.0), wanted[s])
                for s in sorted(tradable)
                if abs(wanted[s] - current.get(s, 0.0)) >= MIN_TRADE_WEIGHT or (wanted[s] == 0.0 and current.get(s, 0.0) > 0.0)
            ]
            problems = pre_trade_violations(orders, settings.risk)
            if problems:
                note = "orders blocked: " + "; ".join(problems)
                log(f"  {day} {note}")
            else:
                budget = equity_open * (1.0 - rate * sum(abs(o.weight_change) for o in orders))
                for order in orders:
                    price = opens[order.symbol]
                    new_shares = order.target_weight * budget / price
                    delta = new_shares - positions.get(order.symbol, 0.0)
                    cost = abs(delta * price) * rate
                    cash -= delta * price + cost
                    positions[order.symbol] = new_shares
                    fills.append((order.symbol, delta, price, cost))
                positions = {s: q for s, q in positions.items() if abs(q) > 1e-12}

        # 2. Mark to the close.
        closes = {s: _price(data.close, date, s) for s in positions}
        invested = sum(q * closes[s] for s, q in positions.items() if not math.isnan(closes[s]))
        equity = cash + invested
        day_return = equity / previous_equity - 1.0
        peak = max(peak, equity)
        drawdown = 1.0 - equity / peak

        # 3. Loss limits. A breach flattens the book and waits for a person.
        halt_reason = None
        if not paused:
            if day_return <= -settings.risk.daily_loss_halt:
                halt_reason = f"daily loss {day_return:.1%} breached the {settings.risk.daily_loss_halt:.0%} limit on {day}"
            elif drawdown >= settings.risk.drawdown_halt:
                halt_reason = f"drawdown {drawdown:.1%} breached the {settings.risk.drawdown_halt:.0%} limit on {day}"
            if halt_reason:
                paused = True
                registry.set_deployment_status(deployment_id, "paused", halt_reason)
                log(f"  {day} PAUSED: {halt_reason}. The book is closed at the next open; 'paper resume' puts it back in service.")

        # 4. Decide tomorrow's targets from today's close. Paused means flat.
        if paused:
            pending = {}
        else:
            row = targets.loc[date]
            pending = {s: float(w) for s, w in row.items() if w > 0}
        pending_date = day

        exposure = invested / equity if equity else 0.0
        registry.save_day(deployment_id, day, cash, positions, fills, equity, exposure, pending_date, pending)
        reports.append({"date": day, "equity": equity, "return": day_return, "fills": len(fills), "exposure": exposure, "note": note})
        previous_equity = equity

    return reports


def resume(registry: Registry, deployment_id: int, resumed_by: str) -> None:
    """A person puts a paused deployment back into service."""
    if not resumed_by or not resumed_by.strip():
        raise DeploymentError("resuming needs the name of the person responsible")
    deployment = registry.deployment(deployment_id)
    if deployment["status"] != "paused":
        raise DeploymentError(f"deployment {deployment_id} is {deployment['status']}, not paused")
    registry.set_deployment_status(deployment_id, "active", f"resumed by {resumed_by.strip()}")


def stop(registry: Registry, deployment_id: int, reason: str) -> None:
    """Retire a deployment for good."""
    deployment = registry.deployment(deployment_id)
    registry.set_deployment_status(deployment_id, "stopped", reason)
    registry.set_status(deployment["experiment_id"], "retired")
