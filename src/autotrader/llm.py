"""One place that talks to Claude: structured JSON in, validated objects out.

Every agent in the system goes through ``StructuredLLM``. It streams (long
thinking turns would otherwise hit HTTP timeouts), asks for JSON constrained to
a schema, and turns every failure into an ``LLMError`` the caller can recover
from.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from pydantic import BaseModel, ValidationError

DEFAULT_MODEL = "claude-fable-5-2"
# Models that accept the server-side refusal fallback parameter.
_FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5"}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_UNSUPPORTED_SCHEMA_KEYS = {
    "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "minLength", "maxLength", "minItems", "maxItems", "pattern", "default", "title",
}


class LLMError(RuntimeError):
    """The model call failed or returned something unusable."""


def to_api_schema(model: type[BaseModel]) -> dict:
    """A pydantic model's schema in the subset structured outputs accept.

    Numeric and length limits are dropped here and enforced by pydantic when
    the response is validated.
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

    return clean(model.model_json_schema())


def has_credentials() -> bool:
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    return (Path.home() / ".config" / "anthropic").is_dir()


class StructuredLLM:
    def __init__(self, model: str | None = None, effort: str = "high", client=None) -> None:
        self.model = model or os.environ.get("AUTOTRADER_MODEL", DEFAULT_MODEL)
        self.effort = effort
        self._client = client
        self.usage: list[dict] = []

    def _get_client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    def _request(self, system: str, user: str, schema: dict, max_tokens: int):
        client = self._get_client()
        params = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
        )
        if self.model in _FALLBACK_MODELS:
            # If a safety classifier declines the request, the API re-runs it on a fallback model.
            stream = client.beta.messages.stream(betas=[_FALLBACK_BETA], fallbacks="default", **params)
        else:
            stream = client.messages.stream(**params)
        with stream as events:
            return events.get_final_message()

    def ask_json(self, system: str, user: str, schema: dict, label: str = "", max_tokens: int = 32000) -> dict:
        """Send one request and return the parsed JSON object."""
        import anthropic

        try:
            message = self._request(system, user, schema, max_tokens)
        except anthropic.AuthenticationError as error:
            raise LLMError("Anthropic credentials were rejected; check ANTHROPIC_API_KEY") from error
        except anthropic.RateLimitError as error:
            raise LLMError("Anthropic rate limit reached; try again later") from error
        except anthropic.APIStatusError as error:
            raise LLMError(f"Anthropic API error {error.status_code}: {error.message}") from error
        except anthropic.APIConnectionError as error:
            raise LLMError("could not reach the Anthropic API") from error
        except anthropic.AnthropicError as error:  # missing credentials and other client-side failures
            raise LLMError(f"Anthropic client error: {error}") from error

        if message.stop_reason == "refusal":
            raise LLMError("the model declined this request")
        if message.stop_reason == "max_tokens":
            raise LLMError("the model ran out of output tokens before finishing")
        usage = getattr(message, "usage", None)
        self.usage.append({
            "label": label,
            "model": getattr(message, "model", self.model),
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
        })
        text = next((block.text for block in message.content if block.type == "text"), None)
        if not text:
            raise LLMError("the model returned no text")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as error:
            raise LLMError(f"the model returned invalid JSON: {error}") from error
        if not isinstance(payload, dict):
            raise LLMError("the model's response is not a JSON object")
        return payload

    def ask(self, system: str, user: str, output: type[BaseModel], label: str = "") -> BaseModel:
        """Send one request and return it validated as ``output``."""
        payload = self.ask_json(system, user, to_api_schema(output), label)
        try:
            return output.model_validate(payload)
        except ValidationError as error:
            raise LLMError(f"the model's response did not match the expected shape: {error.errors()[0]['msg']}") from error
