"""Provider boundary (C8A §9.1). Nothing outside ``aether.analyst.providers`` imports a provider SDK.

One :meth:`AnalystProvider.generate` call is **exactly one** provider request. Adapters contain no retry
logic, disable every SDK/HTTP-client retry and use ``timeout_s`` as the request timeout. Retries exist only
in the orchestrator (C8A §9.4). Content blocks are not errors: an adapter whose provider documents a block
condition returns it with ``finish_state = "blocked"`` (the validator's P0 ``provider_blocked``); an adapter with no
documented block condition never reports ``blocked`` (``provider.gemini.v1``, Stage 8 C5).

The interface is vendor-neutral (Stage 8). Gemini is the first implemented provider. ``(provider, provider_tier,
model_id)`` is operational configuration: it enters the request identity but never alters packet, schema, validator,
renderer, persistence or API semantics. A provider is usable only if it declares every capability the frozen contract
requires (:func:`require_capabilities`, C6); a missing capability fails closed.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol

FinishState = Literal["stop", "max_tokens", "blocked", "other"]
ErrorKind = Literal["rate_limited", "server_error", "timeout", "network", "auth", "invalid_request"]
RETRYABLE_KINDS: Final = frozenset({"rate_limited", "server_error", "timeout", "network"})  # C8A §9.4
ProviderTier = Literal["free", "paid", "not_applicable"]
PROVIDER_TIERS: Final = frozenset({"free", "paid", "not_applicable"})  # Stage 8 C1; replaces llm_tier


@dataclass(frozen=True)
class ProviderCapabilities:
    """Exactly the capabilities the frozen contract requires (Stage 8 C6). No speculative flags."""

    structured_output_json_schema: bool  # the analyst.v2 JSON Schema can be sent as the response format
    system_instruction: bool  # the policy prompt is sent as a separate system instruction, never mixed into data
    single_request: bool  # one generate() is exactly one provider request: no SDK/HTTP retries
    continuation_disable: bool  # no automatic continuation or multi-hop decoding
    max_output_tokens: bool  # the configured output-token cap is honoured


REQUIRED_CAPABILITIES: Final = tuple(ProviderCapabilities.__dataclass_fields__)


class CapabilityError(Exception):
    """The provider lacks a required capability; the configuration is unusable (fail closed)."""

    def __init__(self, missing: tuple[str, ...]) -> None:
        super().__init__("provider lacks required capabilities: " + ", ".join(missing))
        self.missing = missing


def capability_gaps(provider: object) -> tuple[str, ...]:
    """The required capabilities ``provider`` does not declare as satisfied (empty = usable)."""
    caps = getattr(provider, "capabilities", None)
    if not isinstance(caps, ProviderCapabilities):
        return REQUIRED_CAPABILITIES
    return tuple(name for name in REQUIRED_CAPABILITIES if getattr(caps, name) is not True)


def require_capabilities(provider: object) -> None:
    missing = capability_gaps(provider)
    if missing:
        raise CapabilityError(missing)


@dataclass(frozen=True)
class ProviderRequest:
    system_instruction: str
    user_json: str
    response_json_schema: Mapping[str, Any]
    model_config: Mapping[str, Any]
    timeout_s: float


@dataclass(frozen=True)
class ProviderResponse:
    raw_text: str
    finish_state: FinishState
    provider_response_id: str | None
    model_version: str | None
    tokens_in: int | None
    tokens_out: int | None
    tokens_thinking: int | None
    latency_ms: int | None


class ProviderError(Exception):
    """A transport or provider failure. ``kind`` decides retryability (C8A §9.4); never a content block."""

    def __init__(self, kind: ErrorKind, *, retry_after_s: float | None = None, http_status: int | None = None) -> None:
        super().__init__(kind)
        self.kind: ErrorKind = kind
        self.retry_after_s = retry_after_s
        self.http_status = http_status

    @property
    def retryable(self) -> bool:
        return self.kind in RETRYABLE_KINDS


class AnalystProvider(Protocol):
    provider: str  # "fake" | "gemini"
    provider_tier: str  # ProviderTier
    adapter_version: str
    model_id: str
    capabilities: ProviderCapabilities

    def generate(self, request: ProviderRequest) -> ProviderResponse: ...
