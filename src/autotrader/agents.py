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


# ---- market studies ---------------------------------------------------------

StudyName = Literal["trend", "volatility", "session", "momentum", "breakout", "regime"]

STUDY_MENU = (
    "trend (direction and strength of daily moves), volatility (level, clustering, time of day), session "
    "(behaviour in the Asia, London, overlap and New York parts of the day), momentum (does a move continue "
    "from bar to bar, hour to hour, session to session, day to day), breakout (London-morning breaks of the "
    "overnight range, split by the volatility regime going into the day), regime (when volatility regimes "
    "changed and how long they last)"
)


class StudyPlan(_Strict):
    interpretation: str
    studies: list[StudyName]
    unsupported: list[str]
    tasks: list[str]


class StudyFindings(_Strict):
    answer: str
    findings: list[str]
    hypotheses_to_test: list[str]
    cautions: list[str]


LEAD_STUDY_PLAN = Agent("Lead Orchestrator", (
    "You are the lead orchestrator of a systematic trading research desk. A person asks a question about a "
    "market; you decide which of the desk's studies will answer it. The studies available are: "
    f"{STUDY_MENU}.\n\n"
    "In 'interpretation', restate the question as what will actually be measured. In 'studies', choose the "
    "studies needed to answer it, including any that supply context the answer depends on; do not run "
    "everything by default. In 'unsupported', list in plain words anything the question asks for that these "
    "studies cannot measure. In 'tasks', give the ordered steps for this investigation, one line each."
), StudyPlan)

MARKET_STUDY = Agent("Market Analyst", (
    "You are the market analyst on a systematic trading research desk. You are given a question, the data "
    "quality report for the series, and the results of the studies the lead chose. Answer the question.\n\n"
    "'answer' is a direct reply in a few sentences, leading with yes, no or not established, and giving the "
    "numbers, sample sizes and t-statistics that decide it. Distinguish an effect from a difference in scale: "
    "volatile periods have larger moves by definition, so compare results in range widths as well as basis "
    "points. 'findings' are the other things worth knowing, one per line. 'hypotheses_to_test' are specific "
    "trading rules the evidence makes worth testing; if the evidence supports none, say so in one item rather "
    "than inventing one. 'cautions' are the reasons to doubt the answer: sample size, the number of comparisons "
    "made, costs, data limitations. These are descriptions of the past, not backtests; do not present them as "
    "expected returns." + _SHARED
), StudyFindings)

_STUDY_WORDS = {
    "trend": ("trend", "direction", "drift"),
    "volatility": ("volatil", "risk", "uncertain", "vol "),
    "session": ("session", "london", "new york", "asia", "tokyo", "time of day", "hour"),
    "momentum": ("momentum", "continuation", "continue", "follow-through", "persist"),
    "breakout": ("breakout", "break out", "range expansion", "range break"),
    "regime": ("regime", "structural", "shift"),
}


def study_plan_by_rules(question: str, symbol: str, timeframe: str) -> StudyPlan:
    text = question.lower() + " "
    chosen = [name for name, words in _STUDY_WORDS.items() if any(word in text for word in words)]
    if "breakout" in chosen:                       # the breakout study conditions on these two
        chosen += [name for name in ("volatility", "regime") if name not in chosen]
    if not chosen:
        chosen = list(_STUDY_WORDS)
    order = list(_STUDY_WORDS)
    chosen = sorted(set(chosen), key=order.index)
    unsupported = []
    if re.search(r"\bshort(s|ing| selling)?\b|leverag", text):
        unsupported.append("position sizing, shorting and leverage: studies measure market behaviour, not strategy returns")
    if any(word in text for word in ("news", "announcement", "nfp", "fomc", "ecb")):
        unsupported.append("news and scheduled announcements: no event calendar is loaded, so results are not split around them")
    names = ", ".join(chosen)
    return StudyPlan(
        interpretation=f"Measure {names} behaviour in {symbol} on {timeframe} bars.",
        studies=chosen,
        unsupported=unsupported,
        tasks=[
            "Load the stored series and confirm it passed data validation.",
            "Identify market conditions: " + ", ".join(n for n in chosen if n != "breakout") + "." if len(chosen) > 1 or "breakout" not in chosen else "Identify market conditions.",
            "Analyze breakout patterns by volatility regime." if "breakout" in chosen else "Measure the patterns the question asks about.",
            "Test whether the differences are larger than chance would produce.",
            "Write the research report.",
        ],
    )


def _t(stats: dict | None) -> float:
    return float(stats["t"]) if stats and stats.get("t") is not None else 0.0


def _describe_mean(stats: dict, unit: str = " bps") -> str:
    if not stats or stats.get("mean") is None:
        return "no data"
    t = f", t = {stats['t']:.2f}" if stats.get("t") is not None else ""
    return f"{stats['mean']:+.1f}{unit} (n = {stats['n']}{t})"


def study_findings_by_rules(question: str, results: dict, meta: dict) -> StudyFindings:
    findings, hypotheses, cautions = [], [], []
    answer = ""

    breakout = results.get("breakout")
    if breakout and breakout.get("all_days", {}).get("breakouts"):
        high, low, gap = breakout["high_volatility"], breakout["low_volatility"], breakout["high_minus_low"]
        raw, scaled = gap["follow_through_bps"], gap["follow_through_in_range_widths"]
        if high.get("breakouts", 0) >= 5 and low.get("breakouts", 0) >= 5 and raw["difference"] is not None:
            real_raw, real_scaled = abs(_t(raw)) >= 2, abs(_t(scaled)) >= 2
            lead = ("Yes." if real_raw and real_scaled else
                    "Only in scale." if real_raw else
                    "Yes, relative to the size of the range." if real_scaled else "Not established.")
            answer = (
                f"{lead} London-morning breakouts of the overnight range followed through by "
                f"{_describe_mean(high['follow_through_bps'])} in high-volatility periods and "
                f"{_describe_mean(low['follow_through_bps'])} in low-volatility periods. The difference is "
                f"{raw['difference']:+.1f} bps (95% interval {raw['ci_low']:+.1f} to {raw['ci_high']:+.1f}, t = {raw['t']:.2f}), which is "
                f"{'larger than chance would explain' if real_raw else 'within what chance alone would produce'}. "
                f"Measured in overnight-range widths, which removes the effect of volatile days simply moving more, the difference is "
                f"{scaled['difference']:+.2f} (t = {scaled['t']:.2f}): {'a real difference in behaviour' if real_scaled else 'no reliable difference in behaviour'}."
            )
            net_high, net_low = high["follow_through_after_costs_bps"], low["follow_through_after_costs_bps"]
            findings.append(f"After an assumed {breakout['assumed_round_trip_cost_bps']:g} bp round-trip cost, follow-through was "
                            f"{_describe_mean(net_high)} in high volatility and {_describe_mean(net_low)} in low volatility.")
            findings.append(f"Breakouts happened on {breakout['all_days']['share_of_days_with_a_breakout']:.0%} of days; "
                            f"{high['share_that_came_back_inside_the_range']:.0%} came back inside the range in high volatility and "
                            f"{low['share_that_came_back_inside_the_range']:.0%} in low volatility.")
            for label, net in (("high", net_high), ("low", net_low)):
                if _t(net) >= 2:
                    hypotheses.append(f"Enter in the direction of the first 15-minute close outside the London midnight-to-08:00 range, only when "
                                      f"prior 20-day volatility is {'above' if label == 'high' else 'below'} its one-year median; exit at 16:00 London.")
                elif _t(net) <= -2:
                    hypotheses.append(f"Fade London-morning breakouts in {label}-volatility periods: follow-through after costs was reliably negative.")
            if not hypotheses:
                hypotheses.append("The evidence does not support a London breakout rule in either volatility regime after costs; do not build one on it.")
        else:
            answer = "Not established: there were too few breakouts in one or both volatility regimes to compare them."

    trend = results.get("trend")
    if trend:
        findings.append(f"Trend: the price moved {trend['total_return']:+.1%} over the period at {trend['annual_volatility']:.1%} annual volatility. "
                        f"Twenty-day trend efficiency averaged {trend['trend_efficiency_20d']:.2f} (0 is noise, 1 a straight line), and day-to-day "
                        f"returns show {trend['day_to_day']['reading']}.")
    volatility = results.get("volatility")
    if volatility:
        regimes = volatility["by_regime"]
        split = (f" It averaged {regimes['high']['average_volatility']:.1%} in high-volatility periods and {regimes['low']['average_volatility']:.1%} in low ones."
                 if "high" in regimes and "low" in regimes else "")
        cluster = volatility["clustering"]["next_day"]
        findings.append(f"Volatility: {volatility['average_annualised_volatility']:.1%} annualised on average.{split} It clusters "
                        f"(correlation with the next day {cluster['correlation']}), and the most active London hours are "
                        f"{', '.join(f'{h:02d}:00' for h in volatility['most_active_london_hours'])}.")
    session = results.get("session")
    if session:
        parts = {name: session[name] for name in ("asia", "london", "overlap", "new_york")}
        busiest = max(parts, key=lambda n: parts[n]["average_move_per_bar_bps"] or 0)
        drifting = [f"{name.replace('_', ' ')} {_describe_mean(p['net_move_bps'])}" for name, p in parts.items() if abs(_t(p["net_move_bps"])) >= 2]
        findings.append(f"Sessions: price moves fastest in the {busiest.replace('_', ' ')} part of the day "
                        f"({parts[busiest]['average_move_per_bar_bps']} bps per bar). "
                        + ("Reliable net drift: " + "; ".join(drifting) + "." if drifting else "No part of the day has a reliable net drift."))
    momentum = results.get("momentum")
    if momentum:
        notable = [f"{name.replace('_', ' ')}: {test['reading']} (correlation {test['correlation']}, t = {test['t']})"
                   for name, test in momentum.items() if test.get("t") is not None and abs(test["t"]) >= 2]
        findings.append("Momentum: " + ("; ".join(notable) + "." if notable else "no reliable continuation or reversal at any horizon tested."))
        for name, test in momentum.items():
            if name.startswith(("asia_into", "london_morning")) and test.get("t") is not None and abs(test["t"]) >= 3:
                first, second = name.split("_into_")
                verb = "in the same direction as" if test["t"] > 0 else "against"
                hypotheses.append(f"Trade the {second.replace('_', ' ')} {verb} the {first.replace('_', ' ')} move (correlation {test['correlation']}, n = {test['n']}).")
    regime = results.get("regime")
    if regime and "regime_now" in regime:
        findings.append(f"Regimes: volatility is {regime['regime_now']} now, {regime['days_in_current_regime']} days into the current spell. "
                        f"It changed regime {regime['regime_changes']} times, and {regime['share_of_days_in_high_volatility']:.0%} of days were high-volatility.")

    if not answer:
        answer = findings[0] if findings else "The studies produced no results."

    cautions.append(f"These are in-sample descriptions of {meta['first_day']} to {meta['last_day']}. The last {meta['holdout_days']} days are held "
                    "back and were not looked at; confirm anything here on them before trusting it.")
    if meta.get("tests", 0) > 5:
        cautions.append(f"{meta['tests']} statistical tests were run. At the usual 5% level about {max(1, round(meta['tests'] * 0.05))} "
                        "would look significant by chance alone.")
    if breakout and "assumed_round_trip_cost_bps" in (breakout or {}):
        cautions.append("Prices are one side of the quote, so the spread is not in them; costs are an assumption, and they are larger around the open and in fast markets.")
    for line in meta.get("quality_problems", []):
        cautions.append(f"Data quality: {line}")
    if not hypotheses:
        hypotheses.append("Nothing in these studies is strong enough to justify a trading rule yet.")
    return StudyFindings(answer=answer, findings=findings, hypotheses_to_test=hypotheses, cautions=cautions)


# ---- from hypothesis to formal rules ----------------------------------------

from .rulespec import RULE_INDICATOR_HELP, RuleSpec  # noqa: E402  (kept beside the agents that use it)


class Formalization(_Strict):
    assumptions: list[str]
    strategies: list[RuleSpec]


class LogicReview(_Strict):
    faithful: bool
    issues: list[str]
    notes: str


def formalizer_prompt() -> str:
    indicators = "\n".join(f"- {name}: {text}" for name, text in RULE_INDICATOR_HELP.items())
    return f"""You are the strategy researcher on a systematic trading research desk. You are given a trading \
hypothesis in plain language and must turn it into formal strategy rules: precise, reproducible, and testable. \
A vague idea is not a strategy; your output is what gets coded and backtested, exactly as written.

# The rule format

{RuleSpec.__doc__.strip()}

Operands are {{"name", "window", "value"}}; set window and value to 0 when unused:
{indicators}

Operators: ">", "<", "crosses_above", "crosses_below". All times are London time (HH:MM). Conditions are \
evaluated at a bar's close and entries are filled at the next bar's open. Every strategy must have a stop. \
Use null for target, trail_atr, time_exit, max_bars and reference_range when not wanted, and an empty list for a side \
that is not traded.

# The four families

- trend_following: EMA 50/200 for direction with ADX as the strength filter.
- breakout: a close beyond the high or low of a session range (set reference_range, use range_high / range_low).
- mean_reversion: Bollinger Bands with RSI, exiting toward the middle band.
- momentum: price strength measured in ATRs (move_atr), with ATR-based stop and target.
Use the family's standard construction unless the hypothesis says otherwise.

# How to formalise

Write the fewest strategies that test the hypothesis. When the hypothesis says behaviour differs between two \
conditions, write one strategy per condition, identical in every other respect, so that the comparison is the \
test. Do not tune parameters or add filters the hypothesis does not call for: you are stating the idea \
exactly, not improving it. Every choice the hypothesis left open (which hours, which stop, which side, what \
'high volatility' means) goes in 'assumptions' as one plain sentence each, so the person can see what was \
decided on their behalf. Use the symbol and timeframe you are given. Give each strategy a short distinct name \
and repeat the hypothesis in its hypothesis field.

# Risk limits

The request's 'risk_limits' are the desk's hard limits. A strategy whose risk_per_trade, max_leverage or \
max_trades_per_day exceeds one of them is rejected before it is ever tested, so set all three at or inside the \
limits. If the hypothesis asks for more than a limit allows, use the limit and say so in 'assumptions'."""


FORMALIZER = Agent("Strategy Researcher", formalizer_prompt(), Formalization)

CODE_REVIEWER = Agent("Code Reviewer", (
    "You are the code reviewer on a systematic trading research desk. You are given a trading hypothesis, the "
    "assumptions made in formalising it, the formal rules written from it, and the results of the automated "
    "checks already run on the code. The automated checks cover mechanics (no look-ahead, stops, windows, "
    "determinism). Your job is the part they cannot do: decide whether these rules actually test this "
    "hypothesis.\n\n"
    "Set 'faithful' to false if the rules test something materially different from what the hypothesis says, "
    "leave out a condition it depends on, or contain a logical error (an exit that can never fire, a window "
    "that closes before its range is known, long and short rules that are not mirror images when they should "
    "be). List each such problem in 'issues' as one specific sentence. An undisclosed assumption is an issue; "
    "a disclosed one is not. Do not comment on whether the strategy is likely to be profitable: that is what "
    "the backtest is for. 'notes' is one or two sentences summarising your view." + _SHARED
), LogicReview)


def logic_review_by_rules(hypothesis: str, spec: RuleSpec, assumptions: list[str]) -> LogicReview:
    """Blunt consistency checks between a sentence and its rules."""
    text = hypothesis.lower()
    issues = []
    start, end = spec.entry_window.start, spec.entry_window.end
    if "volatil" in text and spec.vol_regime == "any":
        issues.append("The hypothesis depends on volatility, but the rules trade in every volatility regime.")
    if "london" in text and not ("07:00" <= start and end <= "17:00"):
        issues.append(f"The hypothesis is about the London session, but signals count from {start} to {end} London time.")
    if any(word in text for word in ("breakout", "break out", "breaks above", "breaks below")) and spec.family != "breakout":
        issues.append(f"The hypothesis describes a breakout, but the rules are a {spec.family.replace('_', ' ')} strategy.")
    one_sided_long = "above" in text and "below" not in text and "short" not in text
    if one_sided_long and spec.direction != "long":
        issues.append("The hypothesis only speaks of moves above a level, but the rules also trade short.")
    if spec.direction == "both" and len(spec.long_entry) != len(spec.short_entry):
        issues.append("The long and short entry rules have different numbers of conditions, so they are not mirror images.")
    if spec.risk.time_exit and spec.risk.time_exit <= end:
        issues.append(f"Signals are accepted until {end}, but positions are closed at {spec.risk.time_exit}: late entries are closed at once.")
    if spec.risk.target and spec.risk.target.type == "r" and spec.risk.target.value < 1:
        issues.append("The target is closer than the stop, so the strategy needs to win most trades just to break even.")
    notes = ("The rules are consistent with the hypothesis as far as these rule-based checks can tell; they cannot judge meaning."
             if not issues else "The rules do not match the hypothesis in the ways listed.")
    return LogicReview(faithful=not issues, issues=issues, notes=notes)


# ---- evaluating backtests ----------------------------------------------------

class QuantEvaluation(_Strict):
    summary: str
    selection: str
    weaknesses: list[str]
    overfitting: list[str]
    next_experiments: list[str]


QUANT_EVALUATOR = Agent("Quant Analyst", (
    "You are the quant analyst on a systematic trading research desk. A set of strategies has just been "
    "backtested on the training period, net of costs. You are given, for each: the key metrics (net return, "
    "profit factor, maximum drawdown, expectancy, trade count, risk exposure), the gates it passed and failed, "
    "its rank, its results split by volatility regime, session, trend, direction and year, its weak conditions, "
    "how its expectancy held up in consecutive stretches and at higher costs, and, where computed, how it "
    "changed when each parameter was nudged.\n\n"
    "Select on evidence and robustness, not on the highest historical return. A strategy that failed a gate is "
    "not a candidate, whatever its return. In 'summary', say what the batch shows in two or three sentences. In "
    "'selection', name the candidates and why, or say plainly that none qualifies and which gate decided it. In "
    "'weaknesses', give the conditions where the strategies lose, with the numbers. In 'overfitting', give the "
    "signs that a result may not be real: parameter sensitivity, one good stretch carrying the total, an edge "
    "smaller than its costs, the number of things compared. In 'next_experiments', propose specific tests that "
    "follow from a weakness found here; do not propose re-tuning a parameter until a strategy passes, and if the "
    "evidence says the idea has no edge, recommend dropping it." + _SHARED
), QuantEvaluation)


def _pct(value) -> str:
    return "n/a" if value is None else f"{value:+.1%}"


def evaluation_by_rules(batch: dict) -> QuantEvaluation:
    """A plain reading of the batch from its numbers."""
    rows = batch["strategies"]
    candidates = [r for r in rows if r["verdict"] == "candidate"]
    best = rows[0] if rows else None
    weaknesses, overfitting, experiments = [], [], []
    if not rows:
        return QuantEvaluation(summary="Nothing was backtested.", selection="No candidates.", weaknesses=[], overfitting=[], next_experiments=[])

    profitable = [r for r in rows if (r["metrics"].get("expectancy_bps") or 0) > 0]
    gross_only = [r for r in rows if (r["metrics"].get("gross_t_stat") or 0) >= 2 and (r["metrics"].get("expectancy_bps") or 0) <= 0]
    summary = (f"{len(rows)} strategies were backtested on {batch['training_days']} training days at {batch['round_trip_cost_bps']:g} bps a round trip. "
               f"{len(profitable)} had positive expectancy after costs and {len(candidates)} passed every gate.")
    if candidates:
        names = ", ".join(f"#{r['id']} {r['name']}" for r in candidates)
        selection = (f"Candidates: {names}. They passed every gate: enough trades, positive expectancy beyond the luck hurdle of t = "
                     f"{batch['t_hurdle']:.2f}, profit factor, drawdown, consistency across stretches, doubled costs and nearby parameters.")
    else:
        failed = {}
        for r in rows:
            for gate in r["gates"]:
                if not gate["passed"]:
                    failed[gate["name"]] = failed.get(gate["name"], 0) + 1
        decisive = ", ".join(f"{name} ({count})" for name, count in sorted(failed.items(), key=lambda kv: -kv[1])[:4])
        selection = (f"No strategy qualifies. The top-ranked, #{best['id']} {best['name']}, returned {_pct(best['metrics'].get('net_return'))} with profit factor "
                     f"{best['metrics'].get('profit_factor')}; rank 1 means least bad here, not good. Gates failed most often: {decisive}.")

    for r in rows[:3]:
        for weak in r["weak_periods"][:2]:
            weaknesses.append(f"#{r['id']} {r['name']}: loses in {weak['dimension'].replace('_', ' ')} = {weak['condition']} "
                              f"({weak['expectancy_bps']:+.2f} bps over {weak['trades']} trades) while making money elsewhere.")
        everywhere = r.get("loses_in_every_condition_of") or []
        if everywhere and not r["weak_periods"]:
            weaknesses.append(f"#{r['id']} {r['name']}: loses in every condition of " + ", ".join(e.replace("_", " ") for e in everywhere)
                              + ". There is no period where it works, so no filter will rescue it.")
    if gross_only:
        overfitting.append(f"{len(gross_only)} strategies have a reliable edge before costs and lose it after: the edge is smaller than the {batch['round_trip_cost_bps']:g} bps it costs to trade.")
    for r in rows:
        sens = r.get("sensitivity")
        if sens and sens.get("fragile"):
            overfitting.append(f"#{r['id']} {r['name']} is fragile: only {sens['share_holding']:.0%} of nearby parameter settings keep half its expectancy "
                               f"(most sensitive to {sens['most_sensitive']}).")
        folds = [f for f in r.get("folds", []) if f is not None]
        if folds and (r["metrics"].get("expectancy_bps") or 0) > 0 and sum(f > 0 for f in folds) <= len(folds) // 2:
            overfitting.append(f"#{r['id']} {r['name']} made its money in {sum(f > 0 for f in folds)} of {len(folds)} stretches of the history.")
    tried = batch.get("strategies_compared", len(rows))
    if tried > 1:
        overfitting.append(f"{tried} strategies have been tried on this market, so the bar for significance was raised to t = {batch['t_hurdle']:.2f}; "
                           "the best of several is expected to look good by chance.")

    families = sorted({r["family"] for r in rows})
    if candidates:
        experiments.append("Take the candidates to out-of-sample validation on the held-back days without changing them.")
    elif gross_only and not profitable:
        experiments.append("The edge before costs is real but thinner than costs. Test versions that trade less often and hold longer (a higher timeframe, a wider target), so each trade's move is large relative to the cost.")
    elif not profitable:
        experiments.append(f"Drop these {', '.join(f.replace('_', ' ') for f in families)} rules on this instrument and timeframe: none shows a reliable edge even before costs, and variations did not change that.")
        experiments.append("If the idea is still worth pursuing, test it where it is more likely to hold: another instrument, a higher timeframe, or a different definition of the setup.")
    seen = set()
    for r in rows[:3]:
        for weak in r["weak_periods"][:3]:
            key = (weak["dimension"], weak["condition"])
            if key in seen or not profitable:
                continue
            seen.add(key)
            if weak["dimension"] == "volatility_regime":
                other = "high" if weak["condition"] == "low" else "low"
                experiments.append(f"Test the same rules restricted to {other}-volatility days: {weak['condition']}-volatility days lost {abs(weak['expectancy_bps']):.2f} bps a trade.")
            elif weak["dimension"] == "direction":
                other = "short" if weak["condition"] == "long" else "long"
                experiments.append(f"Test a {other}-only version: the {weak['condition']} side lost {abs(weak['expectancy_bps']):.2f} bps a trade.")
            elif weak["dimension"] == "session":
                experiments.append(f"Narrow the entry window to exclude the {weak['condition'].replace('_', ' ')} part of the day, where entries lost {abs(weak['expectancy_bps']):.2f} bps a trade.")
            elif weak["dimension"] == "trend":
                experiments.append(f"Add a trend condition: trades taken when the daily trend was {weak['condition']} lost {abs(weak['expectancy_bps']):.2f} bps each.")
    if profitable and not candidates:
        experiments.append("Do not re-tune the strategies with positive expectancy to get them over the gates; test them unchanged on another instrument or period instead.")
    return QuantEvaluation(summary=summary, selection=selection, weaknesses=weaknesses[:6], overfitting=overfitting[:6],
                           next_experiments=list(dict.fromkeys(experiments))[:6])


# ---- improving a strategy from its results -----------------------------------

class ProposedImprovement(_Strict):
    area: Literal["entry", "exit", "parameters", "market_filter", "risk"]
    discovery: str
    hypothesis: str
    strategy: RuleSpec


class ImprovementPlan(_Strict):
    analysis: str
    proposals: list[ProposedImprovement]


def improver_prompt() -> str:
    return formalizer_prompt().split("# How to formalise")[0] + """# Your task now: improve a strategy from its results

You are given one strategy, its backtest evaluation on the training period (key metrics, the gates it passed \
and failed, results split by volatility regime, session, trend, direction, year and exit reason, how it held \
up in consecutive stretches, and what happened when each parameter was nudged), and the lessons from every \
change already tried on this strategy's line.

Propose new versions. Each proposal is one discovery, one hypothesis and one modified strategy:
- 'discovery': a specific fact from the evaluation, with its numbers, that motivates the change.
- 'hypothesis': what changing the rules should do and why, stated so that the backtest can refute it.
- 'area': entry (alternative entry rules), exit (targets, trailing, time), parameters (a value moved toward a \
range the nudges show is robust), market_filter (volatility, trend, session, direction) or risk (stop, \
position limits).
- 'strategy': the full modified rules. Change one thing from the strategy you were given, so the comparison \
with it means something. Keep the symbol and timeframe.

Every version tested raises the bar the whole line must clear, and a filter chosen because the strategy lost \
there in-sample will look better in-sample whether or not it is real: only the unseen data settles it, and a \
line gets one look. So prefer few changes with a reason behind them over many guesses, do not repeat a change \
the lessons show already failed, and do not chase a parameter value that only works at one setting. If the \
evaluation shows no edge anywhere to build on, return no proposals and say so in 'analysis'."""


IMPROVER = Agent("Strategy Researcher", improver_prompt(), ImprovementPlan)
