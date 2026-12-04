"""Analyst session model, request key and the session-store port (C8A §10, §11; D5, D6).

Stage 5 defines the orchestration contract against :class:`SessionStore`; the PostGIS implementation
(migration ``0003_phase3_analyst``) is Stage 6. A store must provide:

- the canonical packet bytes with their hash (D5), never a re-serialisation;
- at most one non-failed session per ``(request_key, generation)`` (D6 cache);
- an atomic ``queued → running`` claim, so a re-executed job makes no provider call (C8A §9.4);
- immutable attempt records and a single terminal write.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Literal, Protocol

from aether.analyst import canonical
from aether.analyst.packet import AnalystPacket
from aether.analyst.render import RenderedAssessment

SessionStatus = Literal["queued", "running", "completed", "invalid_output", "failed"]
TERMINAL: Final = frozenset({"completed", "invalid_output", "failed"})
FailureReason = Literal[
    "provider_unavailable", "rate_limited", "provider_error", "deadline_exceeded", "interrupted", "cancelled", "internal_error"
]
FAILURE_REASONS: Final = frozenset(
    {"provider_unavailable", "rate_limited", "provider_error", "deadline_exceeded", "interrupted", "cancelled", "internal_error"}
)


@dataclass(frozen=True)
class RequestIdentity:
    """Every input that reaches the model or decides acceptance (C8A §10)."""

    analysis_run_id: str
    packet_sha256: str
    task: str
    versions: Mapping[str, str]  # contract, packet, policy, prompt, prompt_sha256, vocabulary, validator
    response_schema_sha256: str
    provider: str
    provider_tier: str  # Stage 8 C2: explicit, never folded into model_config
    adapter_version: str
    model_id: str
    model_config: Mapping[str, Any]
    generation: int = 1

    def canonical(self) -> dict[str, Any]:
        return {
            "analysis_run_id": self.analysis_run_id,
            "packet_sha256": self.packet_sha256,
            "task": self.task,
            "versions": dict(self.versions),
            "response_schema_sha256": self.response_schema_sha256,
            "provider": self.provider,
            "provider_tier": self.provider_tier,
            "adapter_version": self.adapter_version,
            "model_id": self.model_id,
            "model_config": dict(self.model_config),
            "generation": self.generation,
        }

    @property
    def request_key(self) -> str:
        return hashlib.sha256(canonical.canonical_bytes(self.canonical())).hexdigest()


@dataclass(frozen=True)
class AttemptRecord:
    """One logical attempt (C8A §11 ``analyst_messages``); immutable once written."""

    attempt: int  # 1 or 2
    request_sha256: str
    raw_output: str | None  # None when the attempt never produced a response
    output_sha256: str | None
    finish_state: str | None
    validation: Mapping[str, Any] | None
    provider_response_id: str | None
    model_version: str | None
    tokens_in: int | None
    tokens_out: int | None
    tokens_thinking: int | None
    latency_ms: int | None
    transport_retries: int


@dataclass
class AnalystSession:
    id: str
    identity: RequestIdentity
    packet: AnalystPacket
    status: SessionStatus = "queued"
    error: Mapping[str, str] | None = None
    attempts: list[AttemptRecord] = field(default_factory=list)
    answer_sha256: str | None = None
    assessment: RenderedAssessment | None = None

    @property
    def request_key(self) -> str:
        return self.identity.request_key


class SessionStore(Protocol):
    def find_reusable(self, request_key: str, generation: int) -> AnalystSession | None:
        """The existing non-failed session for this key and generation, if any (D6)."""

    def create(self, identity: RequestIdentity, packet: AnalystPacket) -> AnalystSession:
        """A new ``queued`` session; stores the canonical packet bytes and checks their hash (D5)."""

    def get(self, session_id: str) -> AnalystSession: ...

    def claim(self, session_id: str) -> bool:
        """Atomically ``queued → running``. False when the session was not ``queued``."""

    def add_attempt(self, session_id: str, record: AttemptRecord) -> None: ...

    def finish(
        self,
        session_id: str,
        status: SessionStatus,
        *,
        error: Mapping[str, str] | None = None,
        answer_sha256: str | None = None,
        assessment: RenderedAssessment | None = None,
    ) -> None:
        """The single terminal write (a running session becomes completed / invalid_output / failed)."""
