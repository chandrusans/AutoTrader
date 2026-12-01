"""The research desk: one lead orchestrator, six specialists, one objective.

    Lead Orchestrator   plans the run from the objective
    Market Analyst      trends, volatility and regimes in the universe
    Strategy Researcher proposes hypotheses as strategy specs
    Coding Agent        compiles each spec to Python
    Backtest Agent      backtests and validates every spec
    Quant Analyst       statistics across the run's results
    Risk Reviewer       drawdown, exposure and weaknesses of the candidates
    Lead Orchestrator   reviews everything and writes the next experiments

The order is fixed in code; the agents decide what to say, not what runs. The
lead's next experiments are stored and handed to the following run's plan.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import agents as roles
from .analysis import market_brief, quant_review, risk_review
from .codegen import render_python
from .config import Settings
from .data import MarketData, describe
from .llm import StructuredLLM
from .orchestrator import ResearchLoop
from .proposers import BaselineProposer, Proposer
from .registry import Registry
from .spec import style_of
from .validation import split_point

MAX_CANDIDATES = 5


@dataclass
class DeskResult:
    run_id: int
    objective: str
    plan: roles.ResearchPlan
    brief: dict
    market: roles.MarketView
    experiments: list[dict]
    candidates: list[dict]            # the experiments that got code and a risk review
    code: dict[int, str]
    quant_stats: dict
    quant: roles.QuantView
    risk_reviews: list[dict]
    risk: roles.RiskView
    review: roles.LeadReview
    summary: dict
    credits: dict[str, str] = field(default_factory=dict)   # role -> who did the work
    usage: list[dict] = field(default_factory=list)
    report_path: Path | None = None


class ResearchDesk:
    def __init__(
        self,
        data: MarketData,
        registry: Registry,
        settings: Settings,
        dataset: str,
        proposer: Proposer,
        llm: StructuredLLM | None = None,
        fallback: Proposer | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        self.data = data
        self.registry = registry
        self.settings = settings
        self.dataset = dataset
        self.proposer = proposer
        self.llm = llm
        self.fallback = fallback if fallback is not None else BaselineProposer()
        self.log = log

    def run(self, objective: str, iterations: int, per_iteration: int) -> DeskResult:
        log, llm, settings = self.log, self.llm, self.settings
        train = self.data.window(end=split_point(self.data, settings.validation.holdout_fraction))
        credits: dict[str, str] = {}

        # 1. Lead Orchestrator: turn the objective into a plan.
        log("Lead Orchestrator: planning the run")
        history = self.registry.research_context(self.dataset, top=5, recent=5)
        plan, credits["Lead Orchestrator (plan)"] = roles.LEAD_PLAN.run(
            llm,
            {"objective": objective, "universe": self.data.symbols, "training_period": describe(train),
             "benchmark": settings.benchmark, "history": history},
            lambda: roles.plan_by_rules(objective, self.data.symbols), log,
        )
        log(f"  {plan.interpretation}")
        for item in plan.unsupported:
            log(f"  not supported: {item}")
        for number, task in enumerate(plan.tasks, 1):
            log(f"  {number}. {task}")

        # 2. Market Analyst: what kind of market is this?
        log("\nMarket Analyst: trends, volatility and regimes")
        brief = market_brief(train, settings.benchmark)
        market, credits["Market Analyst"] = roles.MARKET_ANALYST.run(
            llm, {"brief": brief, "questions_from_lead": plan.questions_for_market_analyst},
            lambda: roles.market_view_by_rules(brief), log,
        )
        log(f"  {market.summary}")

        # 3-5. Strategy Researcher proposes, Backtest Agent tests, in rounds.
        log("\nStrategy Researcher and Backtest Agent: hypotheses, then experiments")
        loop = ResearchLoop(
            self.data, self.registry, self.proposer, settings, self.dataset, fallback=self.fallback, log=log,
            extra_context={"research_plan": plan.model_dump(), "market_view": market.model_dump()},
        )
        summary = loop.run(objective, iterations, per_iteration)
        experiments = self.registry.experiments(run_id=summary["run_id"])
        sources = sorted({e["proposer"] for e in experiments}) or [self.proposer.name]
        credits["Strategy Researcher"] = ", ".join(getattr(self.proposer, "model", s) if s == "claude" else f"{s} rules" for s in sources)
        credits["Backtest Agent"] = "backtest and validation engine"

        # Candidates for code and risk review: what passed, or the best of the rest.
        passed = [e for e in experiments if e["status"] != "rejected"]
        candidates = (passed or experiments)[:MAX_CANDIDATES if passed else 3]

        # 4. Coding Agent: every candidate as a standalone Python module.
        log(f"\nCoding Agent: compiling {len(candidates)} candidate strategies to Python")
        code = {e["id"]: render_python(e["spec"]) for e in candidates}
        credits["Coding Agent"] = "spec-to-Python compiler"

        # 6. Quant Analyst: what do the results add up to?
        log("Quant Analyst: statistics across the run")
        stats = quant_review(experiments, self.registry.count_trials(self.dataset), train, settings)
        quant, credits["Quant Analyst"] = roles.QUANT_ANALYST.run(llm, stats, lambda: roles.quant_view_by_rules(stats), log)
        log(f"  {quant.summary}")

        # 7. Risk Reviewer: how could each candidate hurt?
        log("Risk Reviewer: drawdown, exposure and weaknesses")
        reviews = [
            {"experiment_id": e["id"], **self.registry.agent_view(e), "review": risk_review(e["spec"], train, settings)}
            for e in candidates
        ]
        risk, credits["Risk Reviewer"] = roles.RISK_REVIEWER.run(
            llm, {"candidates": reviews}, lambda: roles.risk_view_by_rules(reviews), log,
        )
        risk = self._complete_risk_view(risk, reviews)
        log(f"  {risk.summary}")

        # 8. Lead Orchestrator: review the work and set the next experiments.
        log("\nLead Orchestrator: reviewing the specialists' work")
        everything = self.registry.experiments(dataset=self.dataset)
        styles_tried = dict(Counter(style_of(e["spec"]) for e in everything))
        closed = sorted({style_of(e["spec"]) for e in everything if e["failed_gate"] in ("holdout_sharpe", "holdout_drawdown")})
        results = [{"id": e["id"], "style": style_of(e["spec"]), **self.registry.agent_view(e)} for e in experiments]
        review, credits["Lead Orchestrator (review)"] = roles.LEAD_REVIEW.run(
            llm,
            {"objective": objective, "plan": plan.model_dump(), "market_view": market.model_dump(), "results": results,
             "quant_statistics": stats, "quant_view": quant.model_dump(), "risk_view": risk.model_dump(),
             "styles_tried_on_this_dataset": styles_tried, "styles_with_a_family_closed_by_the_holdout": closed},
            lambda: roles.lead_review_by_rules(plan, results, stats, risk, styles_tried, closed), log,
        )
        for finding in review.findings:
            log(f"  - {finding}")

        return DeskResult(
            run_id=summary["run_id"], objective=objective, plan=plan, brief=brief, market=market,
            experiments=experiments, candidates=candidates, code=code, quant_stats=stats, quant=quant,
            risk_reviews=reviews, risk=risk, review=review, summary=summary, credits=credits,
            usage=list(llm.usage) if llm is not None else [],
        )

    @staticmethod
    def _complete_risk_view(risk: roles.RiskView, reviews: list[dict]) -> roles.RiskView:
        """Keep only the candidates that were actually reviewed, and fill in any the model skipped."""
        by_rules = {s.experiment_id: s for s in roles.risk_view_by_rules(reviews).strategies}
        given = {s.experiment_id: s for s in risk.strategies if s.experiment_id in by_rules}
        ordered = [given.get(experiment_id, fallback) for experiment_id, fallback in by_rules.items()]
        return roles.RiskView(summary=risk.summary, strategies=ordered)
