"""Research Agents, part 2: Claude as the research lead.

Claude reads the experiment history and proposes new strategy specs as
structured JSON. It never sees prices or holdout results and nothing it writes
is executed: proposals are validated against the spec schema and then put
through the same gates as any other strategy.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from .config import Settings
from .proposers import ProposerError
from .spec import INDICATOR_HELP, StrategySpec

DEFAULT_MODEL = "claude-fable-5-2"
# Models that accept the server-side refusal fallback parameter.
_FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5"}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_UNSUPPORTED_SCHEMA_KEYS = {
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "minLength", "maxLength", "minItems", "maxItems", "pattern", "default", "title",
}


class ProposalBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    analysis: str
    proposals: list[StrategySpec]


def api_schema() -> dict:
    """The proposal schema in the subset of JSON Schema structured outputs accept.

    Numeric and length limits are dropped here and enforced by pydantic when the
    response is validated.
    """

    def clean(node):
        if isinstance(node, dict):
            out = {k: clean(v) for k, v in node.items() if k not in _UNSUPPORTED_SCHEMA_KEYS}
            if out.get("type") == "object" and "properties" in out:
                out["required"] = list(out["properties"])
                out["additionalProperties"] = False
            return out
        if isinstance(node, list):
            return [clean(item) for item in node]
        return node

    return clean(ProposalBatch.model_json_schema())


def has_credentials() -> bool:
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    return (Path.home() / ".config" / "anthropic").is_dir()


def system_prompt(settings: Settings) -> str:
    v, r, c = settings.validation, settings.risk, settings.costs
    indicators = "\n".join(f"- {name}: {text}" for name, text in INDICATOR_HELP.items())
    return f"""You are the research lead of a systematic trading research program. Each round you read the \
history of everything tried so far and propose the next strategies to test. Your proposals are backtested and \
validated automatically; you get the results back next round. The goal is strategies that hold up on data \
nobody has looked at yet, so a proposal that merely fits the past is a failure even if its backtest looks good.

# What a strategy is

A strategy is a JSON spec, not code. It is long-only, trades daily bars over a fixed universe, and never uses \
leverage or shorting.

{StrategySpec.__doc__.strip()}

Operands you can compare (each is {{"name", "window", "value"}}; set window to 0 and value to 0 when unused):
{indicators}

Operators: ">", "<", "crosses_above", "crosses_below". Entry conditions are combined with AND, exit conditions \
with OR. The regime filter is one condition evaluated on the benchmark only. Use null for ranking, \
regime_filter, stop_loss_pct or max_holding_days when you do not want them.

Limits: windows 2 to 400, 1 to 4 entry conditions, at most 4 exit conditions, max_positions 1 to 30, \
stop_loss_pct between 0 and 0.5, max_holding_days 1 to 500.

# How proposals are tested

Signals are computed at the close and executed at the next open. Costs are {c.commission_bps + c.slippage_bps:g} \
basis points per unit of turnover. No position may exceed {r.max_position_weight:.0%} of capital, and the book \
goes flat for {r.halt_cooloff_days} days after a {r.drawdown_halt:.0%} drawdown.

A strategy must pass every gate, in order, on the training period:
1. Screening: Sharpe at least {v.min_sharpe:g}, max drawdown at most {v.max_drawdown:.0%}, at least \
{v.min_trades} trades, average exposure at least {v.min_exposure:.0%}.
2. Consistency: positive Sharpe in at least {v.min_fold_pass_fraction:.0%} of {v.n_folds} consecutive sub-periods.
3. Robustness: with every window randomly moved by up to {v.perturbation_jitter:.0%}, at least \
{v.min_perturbation_pass_fraction:.0%} of variants keep at least {v.perturbation_keep_fraction:.0%} of the Sharpe.
4. Cost stress: Sharpe stays positive with costs multiplied by {v.cost_stress_multiple:g}.
5. Bootstrap: the {v.bootstrap_quantile:.0%} quantile of the block-bootstrapped Sharpe is above zero.
6. Luck: the Sharpe must beat what the best of all strategies tried so far would show by chance. This hurdle \
rises with every trial, including yours, so a round of near-duplicates makes the bar higher for no new information.
Only then is it run once on a holdout period you never see. You are told whether it passed, not by how much. \
The holdout gives one look per family: once a strategy fails it, every strategy with the same indicators and \
operators (differing only in windows, thresholds, position count or rebalance frequency) is rejected without a \
second look. Retuning a family the holdout rejected is wasted effort; a structurally different idea is not.

# What good research looks like here

Start from a reason the edge should exist (a behaviour, a risk premium, a structural flow) and write that as the \
hypothesis. Prefer few parameters and round, conventional values: a rule that only works at one precise window \
will fail the robustness gate, and tuning a number to rescue a failed idea is how overfitting starts. Read the \
gate that rejected each earlier strategy and respond to that specific weakness. When something passed, a \
different idea is worth more than a close variant of it, because a portfolio of unrelated edges is the real \
objective. If paper trading feedback is present, treat a degraded live strategy as evidence about its whole \
family. If the history suggests the current direction is exhausted, say so in your analysis and change direction.

# Output

Return JSON with "analysis" (a short paragraph: what the history shows and why you chose these proposals) and \
"proposals" (the strategy specs). Give each strategy a short distinct name."""


def user_message(objective: str, context: dict, k: int, data_summary: dict) -> str:
    return (
        f"Research objective: {objective}\n\n"
        f"Data available for training (the holdout is hidden): {json.dumps(data_summary, sort_keys=True)}\n\n"
        f"Research history:\n{json.dumps(context, sort_keys=True, indent=1)}\n\n"
        f"Propose {k} new strategies to test this round."
    )


class ClaudeProposer:
    name = "claude"

    def __init__(self, settings: Settings, model: str | None = None, effort: str = "high", client=None) -> None:
        self.settings = settings
        self.model = model or os.environ.get("AUTOTRADER_MODEL", DEFAULT_MODEL)
        self.effort = effort
        self._client = client
        self.last_analysis: str = ""
        self.last_invalid: list[str] = []
        self.last_usage: dict = {}

    def _get_client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    def _request(self, objective: str, context: dict, k: int, data_summary: dict):
        client = self._get_client()
        params = dict(
            model=self.model,
            max_tokens=32000,
            system=[{"type": "text", "text": system_prompt(self.settings), "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user_message(objective, context, k, data_summary)}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": api_schema()}},
        )
        # Streaming keeps long thinking turns from hitting the HTTP timeout.
        if self.model in _FALLBACK_MODELS:
            # If a safety classifier declines the request, the API re-runs it on a fallback model.
            stream = client.beta.messages.stream(betas=[_FALLBACK_BETA], fallbacks="default", **params)
        else:
            stream = client.messages.stream(**params)
        with stream as events:
            return events.get_final_message()

    def propose(self, objective: str, context: dict, k: int, data_summary: dict) -> list[StrategySpec]:
        import anthropic

        try:
            message = self._request(objective, context, k, data_summary)
        except anthropic.AuthenticationError as error:
            raise ProposerError("Anthropic credentials were rejected; check ANTHROPIC_API_KEY") from error
        except anthropic.RateLimitError as error:
            raise ProposerError("Anthropic rate limit reached; try again later") from error
        except anthropic.APIStatusError as error:
            raise ProposerError(f"Anthropic API error {error.status_code}: {error.message}") from error
        except anthropic.APIConnectionError as error:
            raise ProposerError("could not reach the Anthropic API") from error
        except anthropic.AnthropicError as error:  # missing credentials and other client-side failures
            raise ProposerError(f"Anthropic client error: {error}") from error

        if message.stop_reason == "refusal":
            raise ProposerError("the model declined this request")
        if message.stop_reason == "max_tokens":
            raise ProposerError("the model ran out of output tokens before finishing")
        usage = getattr(message, "usage", None)
        self.last_usage = {
            "model": getattr(message, "model", self.model),
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
        }
        text = next((block.text for block in message.content if block.type == "text"), None)
        if not text:
            raise ProposerError("the model returned no text")
        return self.parse(text, k)

    def parse(self, text: str, k: int) -> list[StrategySpec]:
        """Validate each proposal on its own, so one bad spec does not sink the batch."""
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as error:
            raise ProposerError(f"the model returned invalid JSON: {error}") from error
        if not isinstance(payload, dict) or not isinstance(payload.get("proposals"), list):
            raise ProposerError("the model's response has no list of proposals")
        self.last_analysis = str(payload.get("analysis", ""))
        self.last_invalid = []
        specs: list[StrategySpec] = []
        for raw in payload["proposals"]:
            try:
                specs.append(StrategySpec.model_validate(raw))
            except ValidationError as error:
                name = raw.get("name", "?") if isinstance(raw, dict) else "?"
                self.last_invalid.append(f"{name}: {error.errors()[0]['msg']}")
        if not specs:
            raise ProposerError("none of the model's proposals were valid specs: " + "; ".join(self.last_invalid))
        return specs[:k]
