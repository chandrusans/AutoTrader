"""The research desk's people: a lead orchestrator and its specialists.

Each agent has a role prompt, a structured output, and a rule-based stand-in.
With Claude available the agent interprets what its tool computed; without it
(or if the call fails) the stand-in writes a plainer version from the same
numbers, so the desk always produces a report.

Agents only ever receive training-period numbers and pass/fail outcomes.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from typing import Callable, Literal

from pydantic import BaseModel, ConfigDict

from .llm import LLMError, StructuredLLM
from .spec import STYLES

Style = Literal["trend", "momentum", "breakout", "mean_reversion", "low_volatility"]

CAPABILITIES = (
    "Daily bars only (no intraday). Long-only, no leverage, no short selling. A fixed universe of symbols loaded "
    "for this run. Strategies are rule specs built from: sma, ema, rsi, roc, zscore, highest/lowest (breakouts), "
    "atr_pct, volatility; with optional cross-sectional ranking, a benchmark regime filter, stop loss and time "
    "limit. Strategy styles the desk knows: trend, momentum, breakout, mean_reversion, low_volatility."
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ResearchPlan(_Strict):
    interpretation: str
    focus_styles: list[Style]
    unsupported: list[str]
    tasks: list[str]
    questions_for_market_analyst: list[str]


class MarketView(_Strict):
    summary: str
    regime: str
    opportunities: list[str]
    cautions: list[str]


class QuantView(_Strict):
    summary: str
    findings: list[str]
    statistical_cautions: list[str]


class StrategyRisk(_Strict):
    experiment_id: int
    name: str
    rating: Literal["low", "moderate", "high"]
    weaknesses: list[str]


class RiskView(_Strict):
    summary: str
    strategies: list[StrategyRisk]


class LeadReview(_Strict):
    findings: list[str]
    next_experiments: list[str]
    recommendation: str


@dataclass(frozen=True)
class Agent:
    role: str
    system: str
    output: type[BaseModel]

    def run(self, llm: StructuredLLM | None, payload: dict, fallback: Callable[[], BaseModel],
            log: Callable[[str], None] = print) -> tuple[BaseModel, str]:
        """Returns the agent's output and who produced it (a model id or 'rules')."""
        if llm is None:
            return fallback(), "rules"
        try:
            result = llm.ask(self.system, json.dumps(payload, sort_keys=True, indent=1), self.output, label=self.role.lower())
            return result, llm.model
        except LLMError as error:
            log(f"  {self.role}: model call failed ({error}); using the rule-based version")
            return fallback(), "rules (model call failed)"


_SHARED = (
    " You work from the JSON you are given and nothing else. Every number you quote must come from it; if "
    "something is not in the data, say it is unknown rather than estimating. All figures are from the training "
    "period: a holdout exists that nobody on the desk may see, and you are told only whether a strategy passed "
    "it. Write plainly for a person who will act on what you say."
)

LEAD_PLAN = Agent("Lead Orchestrator", (
    "You are the lead orchestrator of a systematic trading research desk. A person gives you a research "
    "objective; you turn it into a plan your specialists will carry out: a market analyst, a strategy "
    "researcher, a quant analyst, a coding agent, a backtest agent and a risk reviewer.\n\n"
    f"What the desk can do: {CAPABILITIES}\n\n"
    "Read the objective against those limits. In 'interpretation', restate what will actually be researched in "
    "this run. In 'unsupported', list in plain words each thing the objective asks for that the desk cannot do "
    "(a timeframe, an instrument not in the universe, shorting, leverage), with the closest thing it can do; "
    "never quietly substitute. In 'focus_styles', name the strategy styles the objective calls for, or leave it "
    "empty when the objective does not prefer any. In 'tasks', give the ordered steps for this run, one line "
    "each. In 'questions_for_market_analyst', ask what you need to know about the market before hypotheses are "
    "written. If earlier reports suggested next experiments, let them shape the plan."
), ResearchPlan)

MARKET_ANALYST = Agent("Market Analyst", (
    "You are the market analyst on a systematic trading research desk. You are given a statistical brief of the "
    "universe (trend state, returns, volatility, regime history of the benchmark, breadth, correlations) and "
    "the lead's questions. Say what kind of market this history is, which conditions look suitable for which "
    "strategy styles, and what should make the researchers careful. 'regime' is one short phrase. Keep "
    "'opportunities' and 'cautions' to the few that matter, each tied to a number in the brief." + _SHARED
), MarketView)

QUANT_ANALYST = Agent("Quant Analyst", (
    "You are the quant analyst on a systematic trading research desk. You are given statistics on the "
    "strategies tested this run: how many passed, in-sample Sharpe distribution, results by style, which gates "
    "rejected what, the luck hurdle implied by the number of trials, and how correlated the surviving "
    "strategies are with each other. Say what the evidence supports and what it does not. Treat highly "
    "correlated survivors as one finding, not several, and be explicit about multiple-testing risk." + _SHARED
), QuantView)

RISK_REVIEWER = Agent("Risk Reviewer", (
    "You are the risk reviewer on a systematic trading research desk. For each candidate strategy you are given "
    "its drawdown episodes, results split by benchmark trend and by market turbulence, tail losses, benchmark "
    "correlation and downside beta, concentration, and a list of rule-based flags. Your job is to find how each "
    "strategy could hurt the person trading it. List concrete weaknesses with the numbers behind them, and rate "
    "each strategy's risk low, moderate or high. Do not soften a weakness because the strategy passed its "
    "gates. Return one entry per strategy, using the experiment_id and name you were given." + _SHARED
), RiskView)

LEAD_REVIEW = Agent("Lead Orchestrator", (
    "You are the lead orchestrator of a systematic trading research desk, reviewing your specialists' work at "
    "the end of a run. You are given your plan, the market analyst's view, the results table, the quant "
    "analyst's view and the risk reviewer's view.\n\n"
    "Write 'findings': what this run established, most important first, with numbers. Write 'next_experiments': "
    "specific, testable ideas for the next run, each answering a weakness or gap found in this one and each "
    "different from what was already tried; do not propose retuning a family the holdout closed. Write "
    "'recommendation': what the person should do next. Approving a strategy for paper trading is their decision "
    "alone; say which candidates deserve their review and why, or say plainly that none do." + _SHARED
), LeadReview)


# ---- rule-based stand-ins ---------------------------------------------------

_STYLE_WORDS = {
    "breakout": ("breakout", "break out", "new high", "donchian", "channel"),
    "momentum": ("momentum", "rotation", "relative strength", "winners"),
    "trend": ("trend", "moving average", "crossover"),
    "mean_reversion": ("mean reversion", "mean-reversion", "reversion", "dip", "oversold", "pullback"),
    "low_volatility": ("low vol", "low-vol", "defensive", "calm", "minimum volatility"),
}
_CURRENCIES = {"USD", "EUR", "JPY", "GBP", "CHF", "AUD", "CAD", "NZD", "SEK", "NOK", "CNH", "MXN", "ZAR", "SGD", "HKD"}
_NOT_TICKERS = {"ETF", "ETFS", "RSI", "SMA", "EMA", "ATR", "ROC", "USA", "AI", "OK", "FX", "THE", "AND", "FOR", "USD"}


def plan_by_rules(objective: str, universe: list[str]) -> ResearchPlan:
    text = objective.lower()
    focus = [style for style, words in _STYLE_WORDS.items() if any(word in text for word in words)]

    unsupported = []
    timeframe = re.search(r"\b(\d+)\s*-?\s*(minute|min|m|hour|hr|h|second|sec|s)s?\b", text)
    if timeframe or any(word in text for word in ("intraday", "tick", "scalp")):
        asked = f"{timeframe.group(1)}-{timeframe.group(2)} bars" if timeframe else "intraday data"
        unsupported.append(f"{asked}: the desk trades daily bars only, so this run uses daily bars")
    if re.search(r"\bshort(s|ing| selling)?\b|long[/-]short", text):
        unsupported.append("short selling: strategies are long-only")
    if "leverag" in text or "margin" in text:
        unsupported.append("leverage: exposure is capped at 100% of capital")
    if any(word in text for word in ("option", "futures", "swap")):
        unsupported.append("derivatives: the desk trades the loaded symbols directly")
    loaded = {s.upper().replace("=X", "") for s in universe} | {s.upper() for s in universe}
    for token in dict.fromkeys(re.findall(r"\$?\b[A-Z]{2,6}\b", objective)):
        symbol = token.lstrip("$")
        is_pair = len(symbol) == 6 and symbol[:3] in _CURRENCIES and symbol[3:] in _CURRENCIES
        if symbol in loaded or symbol in _NOT_TICKERS or not (is_pair or token.startswith("$") or 3 <= len(symbol) <= 5):
            continue
        hint = f"{symbol}=X" if is_pair else symbol
        unsupported.append(f"{symbol}: not in the loaded universe, so it is not traded in this run (load it with --universe {hint})")

    named = ", ".join(s.replace("_", " ") for s in focus)
    subject = f"{named} strategies" if focus else "strategies of every style"
    return ResearchPlan(
        interpretation=f"Research {subject} on daily bars across the {len(universe)} loaded symbols, long-only.",
        focus_styles=focus,
        unsupported=unsupported,
        tasks=[
            "Retrieve and inspect the historical data.",
            "Identify the market conditions the universe has been through.",
            f"Generate {named} hypotheses." if focus else "Generate hypotheses across every strategy style.",
            "Convert each hypothesis into an executable rule specification.",
            "Compile each specification to Python.",
            "Backtest, validate and risk-review the results.",
        ],
        questions_for_market_analyst=[
            "How much of the history was spent in uptrends versus downtrends, and how did returns differ?",
            "Is volatility unusually high or low now, and how correlated are the assets?",
        ],
    )


def market_view_by_rules(brief: dict) -> MarketView:
    bench, breadth, corr = brief["benchmark"], brief["breadth"], brief["correlation"]
    up = bench["share_of_days_in_uptrend"] or 0.0
    article = "an" if bench["regime_now"] == "uptrend" else "a"
    regime = f"{bench['symbol']} in {article} {bench['regime_now']} for {bench['days_in_current_regime']} trading days"
    summary = (
        f"From {brief['history_start']} to {brief['as_of']}, {bench['symbol']} spent {up:.0%} of days above its 200-day "
        f"average, returning {bench['annual_return_in_uptrends']:.1%} a year in uptrends and "
        f"{bench['annual_return_in_downtrends']:.1%} in downtrends. {breadth['share_of_assets_in_uptrend_now']:.0%} of "
        f"assets are in uptrends now. Average pairwise correlation is {corr['average_pairwise_full_history']:.2f}."
    )
    opportunities, cautions = [], []
    gap = (bench["annual_return_in_uptrends"] or 0) - (bench["annual_return_in_downtrends"] or 0)
    if gap > 0.05:
        opportunities.append(f"Trend state has mattered: the benchmark earned {gap:.1%} a year more in uptrends than in downtrends, which favours trend and regime filters.")
    if (brief["dispersion_of_12m_returns"] or 0) > 0.12:
        opportunities.append(f"Assets have diverged (12-month returns differ by {brief['dispersion_of_12m_returns']:.0%} standard deviation), which gives ranking strategies something to choose between.")
    if (bench["volatility_in_downtrends"] or 0) > 1.3 * (bench["volatility_in_uptrends"] or 1):
        opportunities.append(f"Downtrends are far more volatile ({bench['volatility_in_downtrends']:.0%} versus {bench['volatility_in_uptrends']:.0%}), so stepping aside in them cuts risk more than return.")
    if (corr["average_pairwise_last_250_days"] or 0) > (corr["average_pairwise_full_history"] or 0) + 0.1:
        cautions.append(f"Correlations have risen recently ({corr['average_pairwise_last_250_days']:.2f} versus {corr['average_pairwise_full_history']:.2f} over the full history): diversification is weaker than it looks.")
    if (bench["volatility_20d_percentile"] or 0) > 0.8:
        cautions.append(f"Benchmark volatility is in the top {1 - bench['volatility_20d_percentile']:.0%} of its history; recent behaviour may not be typical.")
    years = max((date.fromisoformat(brief["as_of"]) - date.fromisoformat(brief["history_start"])).days / 365.25, 1.0)
    if bench["regime_switches"] / years > 3:
        cautions.append(f"The benchmark changed trend state {bench['regime_switches']} times in {years:.0f} years; filters keyed to it will whipsaw.")
    if up > 0.7:
        cautions.append(f"The history is dominated by uptrends ({up:.0%} of days), so there are few bear-market days to test against.")
    return MarketView(summary=summary, regime=regime, opportunities=opportunities, cautions=cautions)


def quant_view_by_rules(stats: dict) -> QuantView:
    sharpe = stats["in_sample_sharpe"]
    findings, cautions = [], []
    summary = (
        f"{stats['tested_this_run']} strategies tested, {stats['passed_every_gate']} passed every gate. "
        f"Best in-sample Sharpe {sharpe['best']}, median {sharpe['median']}."
        if stats["tested_this_run"] else "No strategies were tested this run."
    )
    for style, counts in stats["by_style"].items():
        findings.append(f"{style.replace('_', ' ')}: {counts.get('validated', 0)} of {counts['tested']} passed every gate"
                        + (f", {counts['holdout']} stopped at the holdout" if counts.get("holdout") else ""))
    if stats["rejections_by_gate"]:
        gate, count = max(stats["rejections_by_gate"].items(), key=lambda kv: kv[1])
        findings.append(f"The gate that rejected most was '{gate}' ({count} strategies).")
    overlap = stats["overlap_among_passed"]
    if overlap:
        findings.append(f"The {overlap['strategies_compared']} strategies that passed behave like about "
                        f"{overlap['effective_independent_strategies']} independent ones (average correlation {overlap['average_pairwise_correlation']:.2f}).")
        if (overlap["average_pairwise_correlation"] or 0) > 0.7:
            cautions.append("The survivors are highly correlated: treat them as one idea found several times, not as separate confirmations.")
        if overlap["near_duplicate_pairs"]:
            count = len(overlap["near_duplicate_pairs"])
            cautions.append(f"{count} pair{' is a near-duplicate' if count == 1 else 's are near-duplicates'} (correlation above 0.9).")
    if stats["luck_hurdle_sharpe"]:
        cautions.append(f"After {stats['trials_on_this_dataset']} trials on this data, luck alone would produce an in-sample Sharpe near "
                        f"{stats['luck_hurdle_sharpe']}; results close to that are weak evidence.")
    if stats["passed_every_gate"] and stats["tested_this_run"] and stats["passed_every_gate"] / stats["tested_this_run"] > 0.5:
        cautions.append("More than half the strategies passed. Either this universe trends strongly or the gates are too loose for it.")
    return QuantView(summary=summary, findings=findings, statistical_cautions=cautions)


def risk_view_by_rules(reviews: list[dict]) -> RiskView:
    strategies = []
    for item in reviews:
        flags = item["review"]["flags"]
        rating = "low" if len(flags) <= 1 else "moderate" if len(flags) <= 3 else "high"
        strategies.append(StrategyRisk(experiment_id=item["experiment_id"], name=item["name"], rating=rating,
                                       weaknesses=flags or ["no rule-based flags were raised; this is not proof of safety"]))
    if not strategies:
        return RiskView(summary="No candidate strategies to review.", strategies=[])
    common = {}
    for strategy in strategies:
        for weakness in strategy.weaknesses:
            key = weakness.split(":")[0].split("(")[0].strip()
            common[key] = common.get(key, 0) + 1
    shared = [key for key, count in common.items() if count >= max(2, len(strategies) // 2 + 1)]
    summary = f"Reviewed {len(strategies)} candidates: " + ", ".join(
        f"{sum(s.rating == r for s in strategies)} {r}" for r in ("low", "moderate", "high")) + " risk."
    if shared:
        summary += " Shared across most of them: " + "; ".join(shared) + "."
    return RiskView(summary=summary, strategies=strategies)


def lead_review_by_rules(plan: ResearchPlan, results: list[dict], stats: dict, risk: RiskView,
                         styles_tried: dict[str, int], closed_styles: list[str]) -> LeadReview:
    passed = [r for r in results if r["outcome"].startswith(("validated", "approved", "deployed"))]
    findings = []
    if passed:
        best = max(passed, key=lambda r: r["in_sample"].get("sharpe") or 0)
        findings.append(f"{len(passed)} of {len(results)} strategies passed every gate, including the holdout. The strongest in-sample is "
                        f"#{best['id']} {best['name']} (Sharpe {best['in_sample'].get('sharpe') or 0:.2f}, max drawdown {best['in_sample'].get('max_drawdown') or 0:.1%}).")
    else:
        findings.append(f"None of the {len(results)} strategies tested passed every gate.")
    overlap = stats.get("overlap_among_passed")
    if overlap:
        findings.append(f"The survivors amount to about {overlap['effective_independent_strategies']} independent strategies, not {overlap['strategies_compared']}.")
    weak = [s for s in risk.strategies if s.rating != "low"]
    if weak:
        findings.append(f"{len(weak)} of {len(risk.strategies)} reviewed candidates carry moderate or high risk flags.")

    experiments = []
    wanted = plan.focus_styles or list(STYLES)
    for style in wanted:
        if style in closed_styles:
            continue
        if styles_tried.get(style, 0) < 3:
            experiments.append(f"Test more {style.replace('_', ' ')} ideas: only {styles_tried.get(style, 0)} tried so far on this data.")
    for style in closed_styles:
        experiments.append(f"Stop retuning the {style.replace('_', ' ')} family the holdout rejected; a structurally different {style.replace('_', ' ')} rule would be a new test.")
    text = " ".join(w for s in risk.strategies for w in s.weaknesses)
    if "downtrend" in text:
        experiments.append("Add a benchmark regime filter to the candidates that lose money in downtrends and re-test them as new strategies.")
    if "turbulent" in text:
        experiments.append("Test a volatility condition (for example entry only when 20-day volatility is below a threshold) on candidates whose edge fades in turbulent markets.")
    if "concentrated" in text:
        experiments.append("Raise max_positions on the concentrated candidates to spread exposure across more symbols.")
    if "benchmark exposure" in text or "falls with the market" in text:
        experiments.append("Look for ideas with low benchmark correlation, such as ranking by low volatility or trading only non-equity assets.")
    if overlap and (overlap["average_pairwise_correlation"] or 0) > 0.7:
        experiments.append("The survivors are near-copies of each other: the next run should aim for a strategy uncorrelated with them rather than another variant.")
    if not passed:
        experiments.append("Nothing survived: widen the search to styles not yet tried before tuning any that failed.")
    for item in plan.unsupported:
        if "daily bars only" in item:
            experiments.append("To research intraday strategies, the desk first needs an intraday data provider and intraday cost model.")

    if passed:
        low = [s for s in risk.strategies if s.rating == "low"]
        pick = (low or risk.strategies or [None])[0]
        recommendation = (f"Read the report for #{pick.experiment_id} {pick.name} (risk rated {pick.rating}) with 'autotrader show {pick.experiment_id}' "
                          "and decide whether it deserves paper trading. " if pick else "Review the strategies that passed. ")
        recommendation += "Approval is your call; nothing is deployed until you approve it by name."
    else:
        recommendation = "Nothing is ready for approval. Run another research round using the next experiments below."
    return LeadReview(findings=findings, next_experiments=experiments[:8], recommendation=recommendation)
