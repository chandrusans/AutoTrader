"""Live monitoring: is a deployed strategy still the strategy that was validated?

    in:   execution logs (fills, slippage, cost)
          strategy performance (return, drawdown)
          risk and exposure (position, leverage, concentration)
    out:  alerts (threshold breaches)
          market regime changes (trend, volatility)
          system health (data, errors)

When performance deteriorates the deployment is paused, the likely reason is
diagnosed, and a research ticket and a lesson are written so the improvement
loop starts from what went wrong. A new version earns its place from stage 01
again; approval never carries over.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from typing import Callable

import numpy as np
import pandas as pd

from .config import Settings, kill_switch_path
from .dataset import build_dataset
from .deployment import DeploymentBook
from .develop import StrategyBook
from .experiments import neighbour_moves
from .rule_backtest import FxCosts, backtest_rules, drawdown
from .store import BarStore, Catalog


def _r(value, digits: int = 4):
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return round(float(value), digits)


def review_deployment(deployment_id: int, store: BarStore, catalog: Catalog, book: StrategyBook, dbook: DeploymentBook, settings: Settings,
                      costs: FxCosts = FxCosts(), now: datetime | None = None, log: Callable[[str], None] = print) -> dict:
    cfg = settings.deploy
    deployment = dbook.deployment(deployment_id)
    row = book.get(deployment["strategy_id"])
    spec = row["spec"]
    now = now or datetime.now(timezone.utc)
    alerts: list[tuple[str, str, str]] = []                     # kind, severity, message
    add = lambda kind, severity, message: alerts.append((kind, severity, message))

    validated = (dbook.stage(row["id"], "monte_carlo") or {}).get("result", {})
    in_sample = (dbook.stage(row["id"], "backtest") or {}).get("result", {})
    expected = validated.get("expected") or {"expectancy_bps": (in_sample.get("metrics") or {}).get("expectancy_bps"), "win_rate": (in_sample.get("metrics") or {}).get("win_rate"),
                                             "trade_std_bps": in_sample.get("trade_std_bps"), "weak_periods": in_sample.get("weak_periods", []), "high_vol_share_of_days": None}
    resampled = validated.get("resampled", {})

    # ---- system health: can we trust what we are looking at? ----
    entry = catalog.get(row["symbol"])
    health = {"data_quality": entry["verdict"] if entry else "missing", "kill_switch": kill_switch_path().exists(), "last_step": deployment["last_step_at"]}
    dataset = None
    if entry is None or entry["verdict"] == "fail":
        add("health", "critical", f"market data for {row['symbol']} is {'missing' if entry is None else 'failing validation'}; the strategy is running blind")
    else:
        bars = store.read(entry["symbol"], entry["timeframe"])
        dataset = build_dataset(bars, row["symbol"], row["timeframe"])
        age = (now - bars.index[-1].to_pydatetime()).total_seconds() / 3600
        health.update({"last_bar": str(bars.index[-1]), "data_age_hours": _r(age, 1)})
        if age > cfg.stale_data_hours:
            add("health", "warning", f"market data is {age:.0f} hours old (limit {cfg.stale_data_hours:.0f}); run 'autotrader data update'")
        if entry["verdict"] == "warn":
            add("health", "info", "market data passed validation with warnings; see 'autotrader data quality'")
    if health["kill_switch"]:
        add("health", "warning", "the kill switch is on: no orders are being sent")
    blocked = dbook.executions(deployment_id, status="blocked")
    health["signals_not_taken"] = len(blocked)

    # ---- execution logs and performance ----
    fills = pd.DataFrame(dbook.executions(deployment_id))
    n = len(fills)
    performance: dict = {"trades": n}
    execution: dict = {"fills": n, "orders_sent": len(dbook.orders(deployment_id))}
    if deployment["broker"] != "simulated":
        sent = dbook.orders(deployment_id)
        slips = []
        for order in sent:
            detail = json.loads(order["detail"]) if order["detail"] else {}
            if order["status"] == "filled" and order["action"] == "enter" and detail.get("price") and detail.get("reference_close"):
                slips.append(order["direction"] * (detail["price"] - detail["reference_close"]) / detail["reference_close"] * 1e4)
        execution["broker"] = {"name": deployment["broker"], "orders": len(sent), "filled": sum(o["status"] == "filled" for o in sent),
                               "not_sent": sum(o["status"].startswith("not sent") for o in sent),
                               "failed": sum(o["status"].startswith(("error", "cancelled", "rejected")) for o in sent),
                               "entry_slippage_bps_vs_signal_close": _r(float(np.mean(slips)), 2) if slips else None}
        if execution["broker"]["failed"]:
            add("health", "warning", f"{execution['broker']['failed']} practice orders were rejected, cancelled or failed; see 'autotrader deploy log'")
    exposure: dict = {"position_now": (deployment["position"] or {}).get("direction", 0), "instruments": 1,
                      "concentration": "one instrument: all exposure is in " + row["symbol"]}
    z = win_z = None
    if n:
        net = fills["net_bps"].to_numpy(dtype=float)
        equity = fills["equity_after"].to_numpy(dtype=float)
        cost = (fills["spread_bps"] + fills["commission_bps"] + fills["slippage_bps"]).to_numpy(dtype=float)
        dd = drawdown(equity)
        performance.update({"net_return": _r(equity[-1] - 1.0), "max_drawdown": _r(dd), "expectancy_bps": _r(net.mean(), 3), "win_rate": _r(float((net > 0).mean()), 3),
                            "expected_expectancy_bps": expected.get("expectancy_bps"), "expected_win_rate": expected.get("win_rate"),
                            "drawdown_p95_in_validation": resampled.get("drawdown_p95")})
        execution.update({"average_cost_bps": _r(cost.mean(), 3), "assumed_cost_bps": _r(costs.round_trip_bps, 3), "average_slippage_bps": _r(fills["slippage_bps"].mean(), 3)})
        exposure.update({"average_position_size": _r(fills["size"].mean(), 3), "largest_position_size": _r(fills["size"].max(), 3),
                         "leverage_limit": settings.rule_limits.max_leverage, "worst_trade_pct_of_equity": _r(fills["pnl"].min())})
        std, mean = expected.get("trade_std_bps"), expected.get("expectancy_bps")
        if n >= 5 and std and mean is not None:
            z = (net.mean() - mean) / (std / math.sqrt(n))
            performance["shortfall_z"] = _r(z, 2)
        wr = expected.get("win_rate")
        if n >= 10 and wr and 0 < wr < 1:
            win_z = ((net > 0).mean() - wr) / math.sqrt(wr * (1 - wr) / n)
            performance["win_rate_z"] = _r(win_z, 2)

        if z is not None and z <= cfg.degraded_z and n >= 10:
            add("degradation", "critical", f"expectancy is {net.mean():+.2f} bps a trade against {mean:+.2f} expected: {abs(z):.1f} standard errors short over {n} trades")
        elif z is not None and z <= cfg.alert_z:
            add("threshold", "warning", f"expectancy is {net.mean():+.2f} bps a trade against {mean:+.2f} expected ({abs(z):.1f} standard errors short)")
        if win_z is not None and win_z <= cfg.alert_z:
            add("threshold", "warning", f"win rate is {(net > 0).mean():.0%} against {wr:.0%} in validation")
        limit = resampled.get("drawdown_p95")
        if dd >= cfg.drawdown_halt:
            add("degradation", "critical", f"drawdown {dd:.1%} has reached the {cfg.drawdown_halt:.0%} limit")
        elif limit and dd >= 1.25 * limit:
            add("degradation", "critical", f"drawdown {dd:.1%} is beyond what 95% of resampled histories showed ({limit:.1%})")
        elif limit and dd >= limit:
            add("threshold", "warning", f"drawdown {dd:.1%} has reached the 95th percentile seen in validation ({limit:.1%})")
        if cost.mean() > cfg.cost_overrun * costs.round_trip_bps:
            add("threshold", "warning", f"trading costs average {cost.mean():.2f} bps a trade against {costs.round_trip_bps:.2f} assumed")
        if fills["size"].max() > settings.rule_limits.max_leverage + 1e-9:
            add("threshold", "critical", f"a position of {fills['size'].max():.2f}x equity exceeded the {settings.rule_limits.max_leverage:g}x limit")

    # ---- market regime changes ----
    regime: dict = {}
    if dataset is not None:
        days = dataset.days[(dataset.days["weekday"] < 5) & ~dataset.days["thin"]]
        start_day = pd.Timestamp(deployment["start_ts"]).tz_convert("Europe/London").normalize().tz_localize(None)
        live_days = days[days.index >= start_day]
        known = live_days[live_days["vol_regime"] != "unknown"]
        regime.update({"volatility_now": str(days["vol_regime"].iloc[-1]), "trend_now": str(days["trend"].iloc[-1]), "days_live": int(len(live_days))})
        share_before = expected.get("high_vol_share_of_days")
        if len(known) >= 10 and share_before is not None:
            share_now = float((known["vol_regime"] == "high").mean())
            regime.update({"high_volatility_share_live": _r(share_now, 2), "high_volatility_share_in_validation": _r(share_before, 2)})
            if abs(share_now - share_before) >= 0.25:
                add("regime", "warning", f"high-volatility days are {share_now:.0%} of the live period against {share_before:.0%} in validation: the market has changed character")
        for weak in expected.get("weak_periods") or []:
            current = {"volatility_regime": regime["volatility_now"], "trend": regime["trend_now"]}.get(weak["dimension"])
            if current == weak["condition"]:
                add("regime", "warning", f"the market is now in a condition the strategy lost in during validation: {weak['dimension'].replace('_', ' ')} = {weak['condition']} "
                                         f"({weak['expectancy_bps']:+.2f} bps a trade)")

    # ---- verdict ----
    critical = [a for a in alerts if a[1] == "critical"]
    degraded = any(a[0] == "degradation" for a in critical)
    verdict = "degraded" if degraded else "watch" if critical or any(a[1] == "warning" for a in alerts) else "too_early" if n < 5 else "healthy"
    for kind, severity, message in alerts:
        dbook.alert(deployment_id, kind, severity, message)

    diagnosis, ticket = None, None
    if degraded:
        diagnosis = diagnose(deployment, row, dataset, alerts, performance, execution, regime, costs, settings)
        ticket = dbook.open_ticket(deployment_id, row["id"], diagnosis)
        if deployment["status"] == "active":
            dbook.update_deployment(deployment_id, status="paused", status_reason="monitoring: " + "; ".join(a[2] for a in critical if a[0] == "degradation"),
                                    paused_at=deployment["last_bar_ts"] or deployment["active_from"])
        book.set_status(row["id"], "degraded", row["evaluation"])
        book.add_lesson(row["symbol"], row["timeframe"], book.root_of(row["id"]), row["id"], row["id"], "live",
                        "In deployment: " + " ".join(c["evidence"] for c in diagnosis["causes"]), "", "degraded",
                        {"change": "deployment", "causes": [c["cause"] for c in diagnosis["causes"]], "trades": n,
                         "expectancy_live_bps": performance.get("expectancy_bps"), "expectancy_expected_bps": performance.get("expected_expectancy_bps")})
        log(f"  DEGRADED: deployment paused, research ticket #{ticket} opened")
    return {"deployment_id": deployment_id, "strategy_id": row["id"], "strategy": spec.name, "mode": deployment["mode"], "verdict": verdict,
            "performance": performance, "execution": execution, "exposure": exposure, "regime": regime, "health": health,
            "alerts": [{"kind": k, "severity": s, "message": m} for k, s, m in alerts], "diagnosis": diagnosis, "ticket": ticket}


def diagnose(deployment: dict, row: dict, dataset, alerts, performance: dict, execution: dict, regime: dict, costs: FxCosts, settings: Settings) -> dict:
    """Why did it deteriorate? Market change, execution, parameter decay, or nothing that can be named."""
    causes = []
    for kind, _, message in alerts:
        if kind == "regime":
            causes.append({"cause": "market change", "evidence": message[0].upper() + message[1:] + "."})
    average, assumed = execution.get("average_cost_bps"), execution.get("assumed_cost_bps")
    if average and assumed and average > settings.deploy.cost_overrun * assumed:
        causes.append({"cause": "execution", "evidence": f"Costs averaged {average:.2f} bps a trade against {assumed:.2f} assumed, which alone removes {average - assumed:.2f} bps of edge."})
    if dataset is not None:
        start_day = str(pd.Timestamp(deployment["start_ts"]).tz_convert("Europe/London").date())
        recent = backtest_rules(row["spec"], dataset, costs, from_day=start_day).metrics
        best_label, best_value = None, None
        for label, factor, neighbour in neighbour_moves(row["spec"]):
            value = backtest_rules(neighbour, dataset, costs, from_day=start_day).metrics
            if value["trades"] >= 10 and value["expectancy_bps"] is not None and (best_value is None or value["expectancy_bps"] > best_value):
                best_label, best_value = f"{label} x{factor:g}", value["expectancy_bps"]
        base = recent.get("expectancy_bps")
        if base is not None and best_value is not None and base < 0 < best_value and best_value - base >= 1.0:
            causes.append({"cause": "parameter decay", "evidence": f"Since deployment the rules as written made {base:+.2f} bps a trade while a nearby setting ({best_label}) "
                                                                   f"made {best_value:+.2f}: the parameters may no longer fit the market."})
    if not causes:
        causes.append({"cause": "unexplained", "evidence": "No market, execution or parameter cause stands out. A shortfall larger than validation allowed for is itself "
                                                           "evidence that the backtest overstated the edge."})
    return {
        "detected": [m for k, s, m in alerts if k == "degradation"],
        "causes": causes,
        "performance": performance,
        "next_steps": [
            "The deployment is paused and takes no new trades. Do not resume it without understanding the cause.",
            f"Return to research: 'autotrader improve {row['id']}' reads this diagnosis and proposes changed rules, filters or parameters.",
            "Retest before approval: any new version starts at stage 01 and must pass every stage, including paper trading and a new approval.",
        ],
    }
