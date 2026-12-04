"""Analyst orchestration: request key and cache (D6), session state machine, retry/deadline budget (C8A §9.4),
single semantic repair (C8A §6.3), validation and rendering.

``submit`` runs at request time: it computes the request key and returns an existing non-failed session
(cache hit) or creates a ``queued`` one. ``execute`` runs once per job: it claims the session
(``queued → running``; anything else makes **no** provider call), then:

    attempt 1 ──(transport retries, shared R_max = 3)──► validate
       pass ─────────────────────────────────────────► render ─► completed
       integrity failure ────────────────────────────► invalid_output (no repair)
       repairable failure, a call may start ─────────► attempt 2 (repair) ─► validate
            pass ─► render ─► completed ;  any failure ─► invalid_output
       repairable failure, no call may start ────────► failed deadline_exceeded

All times use one injectable monotonic clock. ``job_deadline`` is the worker's job deadline J
(claim + 120 s); the global analyst deadline is D = J − 10 s and the provider window ends at W = J − 20 s.
No provider call starts unless ≥ 10 s remain before W, each call's timeout is ``min(40 s, W − now)``, and at
most 2 attempts + 3 transport retries = 5 provider requests are ever made per session.
"""

from __future__ import annotations

import hashlib
import random
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Final

from aether.analyst import prompt
from aether.analyst.packet import AnalystPacket
from aether.analyst.provider import AnalystProvider, ProviderError, ProviderRequest, ProviderResponse
from aether.analyst.render import RenderError, render
from aether.analyst.schema import response_json_schema, response_json_schema_bytes, response_json_schema_sha256
from aether.analyst.session import AnalystSession, AttemptRecord, RequestIdentity, SessionStatus, SessionStore
from aether.analyst.validator import ScopeOracle, ValidationResult, validate
from aether.analyst.versions import (
    ANALYST_V2_SCHEMA_SHA256,
    CONTRACT_VERSION,
    PACKET_VERSION,
    POLICY_VERSION,
    PROMPT_SHA256,
    PROMPT_VERSION,
    TASK,
    VALIDATOR_VERSION,
    VOCABULARY_VERSION,
)
from aether.domain.errors import InvariantViolation

# C8A §9.4 budget (frozen).
T_CALL: Final = 40.0
T_MIN: Final = 10.0
WINDOW_BEFORE_JOB_DEADLINE: Final = 20.0  # W = J − 20 s
DEADLINE_BEFORE_JOB_DEADLINE: Final = 10.0  # D = J − 10 s
R_MAX: Final = 3
A_MAX: Final = 2
RETRY_AFTER_MAX: Final = 20.0
BACKOFF_CAP: Final = 8.0
MAX_PROVIDER_REQUESTS: Final = A_MAX + R_MAX


class _Terminal(Exception):
    def __init__(self, reason: str, retries: int = 0) -> None:
        super().__init__(reason)
        self.reason, self.retries = reason, retries


@dataclass
class _Budget:
    window_end: float
    clock: Callable[[], float]
    retries_used: int = 0
    calls: int = 0

    def can_start(self) -> bool:
        return self.window_end - self.clock() >= T_MIN


def versions_in_key() -> dict[str, str]:
    return {
        "contract": CONTRACT_VERSION,
        "packet": PACKET_VERSION,
        "policy": POLICY_VERSION,
        "prompt": PROMPT_VERSION,
        "prompt_sha256": PROMPT_SHA256,
        "vocabulary": VOCABULARY_VERSION,
        "validator": VALIDATOR_VERSION,
    }


class AnalystOrchestrator:
    def __init__(
        self,
        provider: AnalystProvider,
        store: SessionStore,
        *,
        model_config: Mapping[str, Any],
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[], float] | None = None,
        scope: ScopeOracle | None = None,
    ) -> None:
        if prompt.system_instruction_sha256() != PROMPT_SHA256:
            raise InvariantViolation("prompt_sha_mismatch", "prompt file differs from the pinned analyst.prompt.v1 sha256")
        if response_json_schema_sha256() != ANALYST_V2_SCHEMA_SHA256:
            raise InvariantViolation("schema_sha_mismatch", "analyst.v2 schema differs from the pinned sha256")
        self.provider, self.store = provider, store
        self.model_config = dict(model_config)
        self.clock, self.sleep = clock, sleep
        rng = random.Random()
        self.jitter = jitter or (lambda: rng.uniform(0.5, 1.5))
        self.scope = scope
        self._system = prompt.system_instruction()
        self._schema = response_json_schema()
        self._schema_bytes = response_json_schema_bytes()

    # --- request time ---------------------------------------------------------------------------------

    def identity(self, packet: AnalystPacket) -> RequestIdentity:
        return RequestIdentity(
            analysis_run_id=packet.analysis_run_id,
            packet_sha256=packet.packet_sha256,
            task=TASK,
            versions=versions_in_key(),
            response_schema_sha256=ANALYST_V2_SCHEMA_SHA256,
            provider=self.provider.provider,
            provider_tier=self.provider.provider_tier,
            adapter_version=self.provider.adapter_version,
            model_id=self.provider.model_id,
            model_config=self.model_config,
            generation=1,
        )

    def submit(self, packet: AnalystPacket) -> tuple[AnalystSession, bool]:
        """Return ``(session, cached)``: an existing non-failed session for the same key, or a new queued one."""
        _check_packet(packet)
        ident = self.identity(packet)
        existing = self.store.find_reusable(ident.request_key, ident.generation)
        if existing is not None:
            return existing, True
        return self.store.create(ident, packet), False

    # --- job time ---------------------------------------------------------------------------------------

    def execute(self, session_id: str, *, job_deadline: float, cancelled: Callable[[], bool] = lambda: False) -> AnalystSession:
        if not self.store.claim(session_id):  # reaper requeue / duplicate: zero provider calls
            current = self.store.get(session_id)
            if current.status == "running":
                self.store.finish(session_id, "failed", error=_err("interrupted", "job re-executed after the session started"))
            return self.store.get(session_id)
        session = self.store.get(session_id)
        deadline = job_deadline - DEADLINE_BEFORE_JOB_DEADLINE
        budget = _Budget(window_end=job_deadline - WINDOW_BEFORE_JOB_DEADLINE, clock=self.clock)
        packet = session.packet
        try:
            _check_packet(packet)
            if packet.packet_sha256 != session.identity.packet_sha256:
                raise InvariantViolation("packet_mismatch", "stored packet differs from the session's packet hash")
        except InvariantViolation as exc:
            return self._finish(session_id, deadline, "failed", error=_err("internal_error", exc.message))

        first = self._request(prompt.user_content(packet))
        try:
            resp1, retries1 = self._call(first, budget, cancelled)
        except _Terminal as t:
            self._record_unanswered(session_id, 1, first, t.retries)
            return self._finish(session_id, deadline, "failed", error=_err(t.reason))
        res1 = self._validate(session_id, 1, first, resp1, retries1, packet)
        if res1.passed:
            return self._complete(session_id, deadline, packet, res1, resp1)
        if res1.failure_class == "integrity":
            return self._finish(session_id, deadline, "invalid_output", error=_codes(res1))
        if not budget.can_start():  # C8A §6.3 step 4
            return self._finish(
                session_id, deadline, "failed", error=_err("deadline_exceeded", "no time left for the repair attempt")
            )

        second = self._request(prompt.repair_content(packet, resp1.raw_text, res1.repair_errors()))
        try:
            resp2, retries2 = self._call(second, budget, cancelled)
        except _Terminal as t:
            self._record_unanswered(session_id, 2, second, t.retries)
            return self._finish(session_id, deadline, "failed", error=_err(t.reason))
        res2 = self._validate(session_id, 2, second, resp2, retries2, packet)
        if res2.passed:
            return self._complete(session_id, deadline, packet, res2, resp2)
        return self._finish(session_id, deadline, "invalid_output", error=_codes(res2))

    # --- internals ----------------------------------------------------------------------------------------

    def _request(self, user_json: str) -> ProviderRequest:
        return ProviderRequest(self._system, user_json, self._schema, dict(self.model_config), timeout_s=T_CALL)

    def _call(self, base: ProviderRequest, budget: _Budget, cancelled: Callable[[], bool]) -> tuple[ProviderResponse, int]:
        """One logical attempt: provider requests with transport retries from the shared budget (C8A §9.4)."""
        retries_here = 0
        while True:
            if cancelled():
                raise _Terminal("cancelled", retries_here)
            if not budget.can_start():
                raise _Terminal("deadline_exceeded", retries_here)
            timeout = min(T_CALL, budget.window_end - self.clock())
            budget.calls += 1
            if budget.calls > MAX_PROVIDER_REQUESTS:  # unreachable by construction; fail closed if it ever is
                raise InvariantViolation("provider_request_limit", "more than five provider requests in one session")
            try:
                return self.provider.generate(replace(base, timeout_s=timeout)), retries_here
            except ProviderError as exc:
                if not exc.retryable:
                    raise _Terminal("provider_error", retries_here) from exc
                reason = "rate_limited" if exc.kind == "rate_limited" else "provider_unavailable"
                if budget.retries_used >= R_MAX:
                    raise _Terminal(reason, retries_here) from exc
                if exc.retry_after_s is not None and exc.retry_after_s > RETRY_AFTER_MAX:
                    raise _Terminal(reason, retries_here) from exc
                k = budget.retries_used + 1
                backoff = exc.retry_after_s if exc.retry_after_s is not None else min(2 ** (k - 1) * self.jitter(), BACKOFF_CAP)
                if self.clock() + backoff + T_MIN > budget.window_end:
                    raise _Terminal(reason, retries_here) from exc
                self.sleep(backoff)
                budget.retries_used += 1
                retries_here += 1

    def _validate(
        self, session_id: str, attempt: int, request: ProviderRequest, resp: ProviderResponse, retries: int, packet: AnalystPacket
    ) -> ValidationResult:
        result = validate(packet, resp.raw_text, resp.finish_state, self.scope)
        self.store.add_attempt(
            session_id,
            AttemptRecord(
                attempt=attempt,
                request_sha256=prompt.request_sha256(request.system_instruction, request.user_json, self._schema_bytes),
                raw_output=resp.raw_text,
                output_sha256=hashlib.sha256(resp.raw_text.encode("utf-8")).hexdigest(),
                finish_state=resp.finish_state,
                validation=result.to_dict(),
                provider_response_id=resp.provider_response_id,
                model_version=resp.model_version,
                tokens_in=resp.tokens_in,
                tokens_out=resp.tokens_out,
                tokens_thinking=resp.tokens_thinking,
                latency_ms=resp.latency_ms,
                transport_retries=retries,
            ),
        )
        return result

    def _record_unanswered(self, session_id: str, attempt: int, request: ProviderRequest, retries: int) -> None:
        """An attempt that ended without a provider response is still recorded for audit."""
        self.store.add_attempt(
            session_id,
            AttemptRecord(
                attempt=attempt,
                request_sha256=prompt.request_sha256(request.system_instruction, request.user_json, self._schema_bytes),
                raw_output=None,
                output_sha256=None,
                finish_state=None,
                validation=None,
                provider_response_id=None,
                model_version=None,
                tokens_in=None,
                tokens_out=None,
                tokens_thinking=None,
                latency_ms=None,
                transport_retries=retries,
            ),
        )

    def _complete(
        self, session_id: str, deadline: float, packet: AnalystPacket, result: ValidationResult, resp: ProviderResponse
    ) -> AnalystSession:
        try:
            assessment = render(packet, result)  # only a passed validation result ever reaches the renderer
        except RenderError as exc:
            return self._finish(session_id, deadline, "failed", error=_err("internal_error", exc.message))
        answer_sha = hashlib.sha256(resp.raw_text.encode("utf-8")).hexdigest()
        return self._finish(session_id, deadline, "completed", answer_sha256=answer_sha, assessment=assessment)

    def _finish(self, session_id: str, deadline: float, status: SessionStatus, **kw: Any) -> AnalystSession:
        if self.clock() > deadline:  # C8A §9.4: past D nothing else is committed
            self.store.finish(
                session_id, "failed", error=_err("deadline_exceeded", "global analyst deadline passed before commit")
            )
        else:
            self.store.finish(session_id, status, **kw)
        return self.store.get(session_id)


def _check_packet(packet: AnalystPacket) -> None:
    if hashlib.sha256(packet.canonical_json).hexdigest() != packet.packet_sha256:
        raise InvariantViolation("packet_hash_mismatch", "packet bytes do not match packet_sha256")
    if packet.packet_version != PACKET_VERSION:
        raise InvariantViolation("packet_version", f"packet version {packet.packet_version!r} is not {PACKET_VERSION}")


def _err(code: str, message: str = "") -> dict[str, str]:
    return {"code": code, "message": message or code}


def _codes(result: ValidationResult) -> dict[str, str]:
    return {"code": "invalid_output", "message": ",".join(result.codes)}
