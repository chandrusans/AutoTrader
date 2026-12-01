"""The research loop: propose, backtest, validate, record, repeat.

Each iteration hands the proposer the registry's history, tests what comes
back, and stores the outcome, which becomes the next iteration's history.
"""

from __future__ import annotations

from collections import Counter
from typing import Callable

from .config import Settings
from .data import MarketData, describe
from .proposers import BaselineProposer, Proposer, ProposerError
from .registry import Registry
from .validation import evaluate, split_point


class ResearchLoop:
    def __init__(
        self,
        data: MarketData,
        registry: Registry,
        proposer: Proposer,
        settings: Settings,
        dataset: str,
        fallback: Proposer | None = None,
        log: Callable[[str], None] = print,
        extra_context: dict | None = None,
    ) -> None:
        self.data = data
        self.registry = registry
        self.proposer = proposer
        self.settings = settings
        self.dataset = dataset
        self.fallback = fallback if fallback is not None else BaselineProposer()
        self.log = log
        self.extra_context = extra_context or {}   # the lead's plan and the market view, shown to the proposer

    def _data_summary(self) -> dict:
        split = split_point(self.data, self.settings.validation.holdout_fraction)
        summary = describe(self.data.window(end=split))
        summary["benchmark"] = self.settings.benchmark
        return summary

    def _propose(self, objective: str, k: int):
        context = {**self.registry.research_context(self.dataset), **self.extra_context}
        summary = self._data_summary()
        try:
            return self.proposer.name, self.proposer.propose(objective, context, k, summary)
        except ProposerError as error:
            if self.fallback is None or self.fallback.name == self.proposer.name:
                raise
            self.log(f"  {self.proposer.name} proposer failed ({error}); using {self.fallback.name} for this round")
            return self.fallback.name, self.fallback.propose(objective, context, k, summary)

    def run(self, objective: str, iterations: int, per_iteration: int) -> dict:
        run_id = self.registry.start_run(objective, self.proposer.name, self.dataset, self.settings.to_dict())
        outcomes: Counter = Counter()
        validated: list[int] = []
        tested = 0

        for iteration in range(1, iterations + 1):
            self.log(f"\nIteration {iteration}/{iterations}: {self.registry.count_trials(self.dataset)} strategies tried so far")
            source, specs = self._propose(objective, per_iteration)
            analysis = getattr(self.proposer, "last_analysis", "") if source == self.proposer.name else ""
            if analysis:
                self.log(f"  {source}: {analysis}")
            for problem in getattr(self.proposer, "last_invalid", []) if source == self.proposer.name else []:
                self.log(f"  discarded invalid proposal: {problem}")

            for spec in specs:
                if self.registry.has_spec(spec.spec_hash(), self.dataset):
                    self.log(f"  skip   {spec.name}: already tested")
                    outcomes["duplicate"] += 1
                    continue
                closed = self.registry.holdout_failure_in_family(spec.family_hash(), self.dataset)
                try:
                    result = evaluate(spec, self.data, self.settings, self.registry.count_trials(self.dataset) + 1, closed_family=closed)
                except Exception as error:  # a spec that cannot be simulated is a failed proposal, not a crash
                    self.log(f"  error  {spec.name}: {error}")
                    outcomes["error"] += 1
                    continue
                experiment_id = self.registry.record(result, run_id, self.dataset, source)
                tested += 1
                sharpe = result.train.get("sharpe") or 0.0
                if result.status == "validated":
                    validated.append(experiment_id)
                    outcomes["validated"] += 1
                    self.log(f"  PASS   #{experiment_id} {spec.name}: in-sample Sharpe {sharpe:.2f}, holdout Sharpe {result.holdout['sharpe']:.2f}")
                else:
                    outcomes[f"rejected:{result.failed_gate}"] += 1
                    self.log(f"  reject #{experiment_id} {spec.name}: in-sample Sharpe {sharpe:.2f}, failed '{result.failed_gate}'")

        summary = {"run_id": run_id, "tested": tested, "validated": validated, "outcomes": dict(outcomes),
                   "holdout_looks_total": self.registry.holdout_looks(self.dataset)}
        self.registry.finish_run(run_id, summary)
        return summary
