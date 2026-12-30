"""Request/response schemas (OpenAI chat-completions compatible subset)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


MAX_MESSAGES = 500
MAX_OUTPUT_TOKENS = 32_768
# Optional OpenAI parameters that are forwarded upstream and are part of the cache key.
FORWARDED_PARAMS = ("stop", "response_format", "top_p", "seed", "presence_penalty", "frequency_penalty")
# Parameters the gateway cannot honour (it returns one text answer): rejected rather than silently ignored.
UNSUPPORTED_PARAMS = ("tools", "tool_choice", "functions", "function_call", "logprobs", "top_logprobs", "logit_bias")


class Tier(StrEnum):
    SMALL = "small"
    LARGE = "large"

    @property
    def other(self) -> "Tier":
        return Tier.LARGE if self is Tier.SMALL else Tier.SMALL


class Outcome(StrEnum):
    """How one deployment fared for one request. The values are part of the public API (`gateway.attempts`)."""
    OK = "ok"
    ERROR = "error"
    RATE_LIMITED = "rate_limited"
    COOLDOWN = "cooldown"
    CIRCUIT_OPEN = "circuit_open"
    QUALITY_ESCALATION = "quality_escalation"


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = "auto"  # "auto" = let the gateway decide; "small"/"large" = force a tier
    messages: list[ChatMessage] = Field(min_length=1, max_length=MAX_MESSAGES)
    temperature: float | None = Field(default=None, ge=0, le=2, allow_inf_nan=False)
    max_tokens: int | None = Field(default=None, ge=1, le=MAX_OUTPUT_TOKENS)
    stream: bool = False
    stop: str | list[str] | None = None
    response_format: dict[str, Any] | None = None
    top_p: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    seed: int | None = None
    presence_penalty: float | None = Field(default=None, ge=-2, le=2, allow_inf_nan=False)
    frequency_penalty: float | None = Field(default=None, ge=-2, le=2, allow_inf_nan=False)
    n: Literal[1] | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_unsupported(cls, data: Any) -> Any:
        if isinstance(data, dict):
            used = [k for k in UNSUPPORTED_PARAMS if data.get(k) is not None]
            if used:
                raise ValueError(f"unsupported parameter(s): {', '.join(used)}")
        return data

    @field_validator("stop", "response_format")
    @classmethod
    def _encodable(cls, v: Any) -> Any:
        json.dumps(v, ensure_ascii=False, allow_nan=False).encode()
        return v

    def forwarded_params(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in FORWARDED_PARAMS if getattr(self, k) is not None}

    # Text that cannot be encoded as UTF-8 (lone surrogates) would only fail later, while calling the provider.
    @field_validator("model")
    @classmethod
    def _utf8_model(cls, v: str) -> str:
        v.encode()      # UnicodeEncodeError is a ValueError -> 422
        return v

    @field_validator("messages")
    @classmethod
    def _utf8_messages(cls, v: list[ChatMessage]) -> list[ChatMessage]:
        for m in v:
            m.role.encode()
            m.content.encode()
        return v

    @field_validator("messages")
    @classmethod
    def require_user_message(cls, messages: list[ChatMessage]) -> list[ChatMessage]:
        if not any(message.role == "user" for message in messages):
            raise ValueError("messages must contain at least one user message")
        return messages

    def last_user_text(self) -> str:
        for m in reversed(self.messages):
            if m.role == "user":
                return m.content
        return ""

    def cache_context(self) -> str:
        """Everything besides the final user message that changes what a correct answer is: the system prompt, the
        prior turns, max_tokens and a forced tier. The cache namespace hashes this, so requests that differ in any of
        it can never be served each other's answers."""
        qi = next((i for i in range(len(self.messages) - 1, -1, -1) if self.messages[i].role == "user"), None)
        history = [[m.role, m.content] for i, m in enumerate(self.messages) if i != qi]
        return json.dumps({"h": history, "max_tokens": self.max_tokens,
                           "tier": self.model if self.model in ("small", "large") else "auto",
                           "params": self.forwarded_params()},
                          ensure_ascii=False, sort_keys=True)


@dataclass
class ProviderResult:
    content: str
    prompt_tokens: int
    completion_tokens: int
    model: str


@dataclass
class Classification:
    score: float          # 0.0 (trivial) .. 1.0 (very hard)
    tier: Tier
    reasons: list[str]


@dataclass
class Attempt:
    """One deployment's turn at a request (a skip, a failure, a 429, an escalation or the success)."""
    deployment: str
    outcome: Outcome
    error: str | None = None
    retry_after_s: float | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass(kw_only=True)   # keyword-only: a dozen same-typed fields are too easy to transpose positionally
class GatewayResult:
    content: str
    served_by: str        # deployment name, or "cache"
    tier: Tier
    cache_hit: bool = False
    cache_similarity: float | None = None
    complexity: float
    reasons: list[str]
    attempts: list[Attempt] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    baseline_cost_usd: float   # what the same call would cost on the large model
    latency_ms: float
    trace_id: str


# ---- HTTP response schemas (OpenAI chat-completions shape plus a `gateway` block); they feed the generated OpenAPI docs
class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class GatewayMeta(BaseModel):
    """How the gateway served the request: the routing decision, failovers, cost and trace id."""
    tier: Tier
    served_by: str
    complexity: float
    reasons: list[str]
    cache_hit: bool
    cache_similarity: float | None
    attempts: list[dict[str, Any]]
    cost_usd: float
    baseline_cost_usd: float
    latency_ms: float
    trace_id: str

    @classmethod
    def from_result(cls, res: GatewayResult) -> "GatewayMeta":
        return cls(tier=res.tier, served_by=res.served_by, complexity=res.complexity, reasons=res.reasons,
                   cache_hit=res.cache_hit, cache_similarity=res.cache_similarity,
                   attempts=[a.to_dict() for a in res.attempts], cost_usd=res.cost_usd,
                   baseline_cost_usd=res.baseline_cost_usd, latency_ms=round(res.latency_ms, 1), trace_id=res.trace_id)


def usage_of(res: GatewayResult) -> Usage:
    return Usage(prompt_tokens=res.prompt_tokens, completion_tokens=res.completion_tokens,
                 total_tokens=res.prompt_tokens + res.completion_tokens)


class Choice(BaseModel):
    index: int = 0
    finish_reason: str = "stop"
    message: ChatMessage


class ChatCompletionResponse(BaseModel):
    object: str = "chat.completion"
    model: str
    choices: list[Choice]
    usage: Usage
    gateway: GatewayMeta

    @classmethod
    def from_result(cls, res: GatewayResult) -> "ChatCompletionResponse":
        return cls(model=res.served_by, usage=usage_of(res), gateway=GatewayMeta.from_result(res),
                   choices=[Choice(message=ChatMessage(role="assistant", content=res.content))])


class ErrorResponse(BaseModel):
    error: str
    attempts: list[dict[str, Any]] = []
    request_id: str = ""
