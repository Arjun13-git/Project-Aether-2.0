"""``provider.fake.v1`` — scripted, deterministic, offline provider (C8A §9.2).

Used by unit and integration tests and CI. It never touches the network. Each :meth:`FakeProvider.generate`
call consumes exactly one script step, records the exact :class:`ProviderRequest` it received, and (with a
:class:`FakeClock`) advances simulated time, so retry, repair and deadline behaviour can be tested with
exact provider-call counts.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from aether.analyst.provider import (
    ErrorKind,
    FinishState,
    ProviderCapabilities,
    ProviderError,
    ProviderRequest,
    ProviderResponse,
)

FAKE_ADAPTER_VERSION: Final = "provider.fake.v1"
FAKE_MODEL_ID: Final = "fake-analyst-1"
FAKE_CAPABILITIES: Final = ProviderCapabilities(
    structured_output_json_schema=True, system_instruction=True, single_request=True, continuation_disable=True,
    max_output_tokens=True,
)  # fmt: skip


class FakeClock:
    """Deterministic monotonic clock; ``sleep`` advances it instead of waiting."""

    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@dataclass(frozen=True)
class Respond:
    """Return ``raw`` (or the result of ``build(request)``) with ``finish_state`` after ``elapsed_s``."""

    raw: str | None = None
    finish_state: FinishState = "stop"
    elapsed_s: float = 0.0
    build: Callable[[ProviderRequest], str] | None = None


@dataclass(frozen=True)
class Fail:
    """Raise a provider error. ``elapsed_s=None`` with ``kind="timeout"`` consumes the full request timeout."""

    kind: ErrorKind
    retry_after_s: float | None = None
    http_status: int | None = None
    elapsed_s: float | None = None


Step = Respond | Fail


class FakeScriptExhausted(AssertionError):
    """The orchestrator made more provider calls than the script allows (a test failure, never caught as OK)."""


@dataclass
class FakeProvider:
    script: Sequence[Step]
    clock: FakeClock | None = None
    provider: str = "fake"
    provider_tier: str = "not_applicable"  # Stage 8 C1: the offline provider has no data-use tier
    adapter_version: str = FAKE_ADAPTER_VERSION
    model_id: str = FAKE_MODEL_ID
    capabilities: ProviderCapabilities = FAKE_CAPABILITIES
    requests: list[ProviderRequest] = field(default_factory=list)

    @property
    def calls(self) -> int:
        return len(self.requests)

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        if len(self.requests) >= len(self.script):
            raise FakeScriptExhausted(f"provider call {len(self.requests) + 1} has no scripted step")
        step = self.script[len(self.requests)]
        self.requests.append(request)
        if isinstance(step, Fail):
            elapsed = request.timeout_s if step.elapsed_s is None and step.kind == "timeout" else (step.elapsed_s or 0.0)
            self._advance(min(elapsed, request.timeout_s))
            raise ProviderError(step.kind, retry_after_s=step.retry_after_s, http_status=step.http_status)
        if step.elapsed_s > request.timeout_s:  # a real adapter times out instead of returning late
            self._advance(request.timeout_s)
            raise ProviderError("timeout")
        self._advance(step.elapsed_s)
        raw = step.build(request) if step.build is not None else step.raw
        if raw is None:
            raise ValueError("Respond needs raw or build")
        n = len(self.requests)
        return ProviderResponse(
            raw_text=raw,
            finish_state=step.finish_state,
            provider_response_id=f"fake-response-{n}",
            model_version=f"{self.model_id}@fixed",
            tokens_in=len(request.user_json) // 4,
            tokens_out=len(raw) // 4,
            tokens_thinking=0,
            latency_ms=int(step.elapsed_s * 1000),
        )

    def _advance(self, seconds: float) -> None:
        if self.clock is not None and seconds:
            self.clock.advance(seconds)


def minimal_valid_answer(request: ProviderRequest) -> str:
    """A deterministic, minimal valid ``analyst.v2`` answer for the packet inside ``request.user_json``:
    the outcome statement(s), every blocking caveat and, when truncated, the truncation notice."""
    doc = json.loads(request.user_json)
    packet = doc["packet"]
    coverage = next(e["evidence_id"] for e in packet["evidence"] if e["kind"] == "coverage_statistic")

    def claim(claim_type: str) -> dict[str, Any]:
        return {
            "claim_type": claim_type,
            "section": "summary",
            "evidence_ids": [coverage],
            "event_evidence_id": None,
            "category": None,
            "index": None,
            "statistic": None,
            "period": None,
        }

    claims = [claim("run_outcome")]
    if packet["run"]["outcome"] != "completed":
        claims.append(claim("run_not_compared"))
    unanswered = []
    if packet["events"]["selection"]["events_truncated"]:
        unanswered.append({"topic": "events_not_in_packet", "reason_code": "events_truncated"})
    return json.dumps(
        {
            "contract": doc["contract"],
            "packet_sha256": doc["packet_sha256"],
            "claims": claims,
            "caveat_codes": sorted(lim["code"] for lim in packet["limitations"] if lim["blocking"]),
            "unanswered": unanswered,
        },
        sort_keys=True,
    )
