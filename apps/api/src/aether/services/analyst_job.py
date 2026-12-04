"""``analyst_turn`` job execution: the durable wrapper around the Stage 5 orchestrator (C8A §9.4, §11; S6-2, S6-4,
S6-5, S6-9, S6-10).

The orchestrator does all provider calls, retries, repair, deadlines, validation and rendering. This module only:

1. loads the session named by the job payload ``{"analyst_session_id"}``;
2. fails closed with zero provider calls if no provider is configured, the provider lacks a required capability
   (Stage 8 C6), or the worker's request identity (including ``provider_tier``) differs from
   the session's (S6-9) — packet-hash integrity is checked by the orchestrator before any call;
3. runs :meth:`AnalystOrchestrator.execute` with the worker's job deadline and cancellation/timeout checkpoint;
4. guarantees a terminal session and job: a worker job timeout becomes ``deadline_exceeded`` (C8A §9.4 (c)), any
   unexpected exception ``internal_error``.

It never raises to the worker, so the generic queue never retries or rewrites an analyst job (S6-5).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from typing import Any

from sqlalchemy import Engine, text

from aether.analyst.orchestrator import AnalystOrchestrator
from aether.analyst.provider import AnalystProvider, capability_gaps
from aether.analyst.session import TERMINAL
from aether.domain.errors import AetherError
from aether.services.analyst_persistence import PgSessionStore, _finish_job

log = logging.getLogger("aether.analyst")


def execute(
    engine: Engine,
    job: Mapping[str, Any],
    *,
    heartbeat: Any,
    analyst_provider: AnalystProvider | None = None,
    analyst_model_config: Mapping[str, Any] | None = None,
    analyst_clock: Callable[[], float] | None = None,
    analyst_sleep: Callable[[float], None] | None = None,
    **_other_deps: Any,
) -> str:
    """Run one analyst session to a terminal state. Returns the session's terminal status."""
    store = PgSessionStore(engine)
    session_id = str(job["payload"]["analyst_session_id"])
    try:
        session = store.get(session_id)
    except AetherError as exc:  # stored identity or packet cannot be trusted: zero provider calls
        status = _terminalise(store, session_id, "internal_error", exc.message)
        _close_orphan_job(engine, job, status)
        return status

    if analyst_provider is None or analyst_model_config is None:
        return _fail_unstarted(store, engine, job, session_id, "no analyst provider is configured for this worker")
    missing = capability_gaps(analyst_provider)
    if missing:  # Stage 8 C6: fail closed, zero provider calls
        return _fail_unstarted(store, engine, job, session_id, "provider lacks required capabilities: " + ", ".join(missing))

    kw: dict[str, Any] = {}
    if analyst_clock is not None:
        kw["clock"] = analyst_clock
    if analyst_sleep is not None:
        kw["sleep"] = analyst_sleep
    orchestrator = AnalystOrchestrator(analyst_provider, store, model_config=analyst_model_config, **kw)

    if session.status == "queued" and orchestrator.identity(session.packet).request_key != session.request_key:
        return _fail_unstarted(store, engine, job, session_id, "worker request identity differs from the session (S6-9)")

    calls = [0]

    def checkpoint() -> bool:
        # Called before every provider call. A new stage name per call makes the heartbeat read the job's
        # cancellation flag immediately (no throttling); raises job_timeout past the worker's job deadline.
        calls[0] += 1
        return bool(heartbeat(f"analyst:{calls[0]}", min(0.9, 0.2 * calls[0])))

    # The orchestrator's clock and the worker's (monotonic) job deadline J expressed in that clock.
    clock = analyst_clock or time.monotonic
    job_deadline = clock() + (heartbeat.deadline - time.monotonic())
    try:
        result = orchestrator.execute(session_id, job_deadline=job_deadline, cancelled=checkpoint)
        status = result.status
    except AetherError as exc:
        reason = "deadline_exceeded" if exc.code == "job_timeout" else "internal_error"
        status = _terminalise(store, session_id, reason, exc.message)
    except Exception as exc:  # fail closed; never hand an analyst job back to the generic retry path
        log.exception("analyst session %s failed unexpectedly", session_id)
        status = _terminalise(store, session_id, "internal_error", type(exc).__name__)
    _close_orphan_job(engine, job, store.status(session_id))
    log.info("analyst.session id=%s status=%s", session_id, status)
    return status


def _fail_unstarted(store: PgSessionStore, engine: Engine, job: Mapping[str, Any], session_id: str, message: str) -> str:
    if store.status(session_id) not in TERMINAL:
        store.finish(session_id, "failed", error={"code": "internal_error", "message": message})
    _close_orphan_job(engine, job, store.status(session_id))
    return store.status(session_id)


def _terminalise(store: PgSessionStore, session_id: str, reason: str, message: str) -> str:
    status = store.status(session_id)
    if status not in TERMINAL:
        store.finish(session_id, "failed", error={"code": reason, "message": message or reason})
    return store.status(session_id)


def _close_orphan_job(engine: Engine, job: Mapping[str, Any], session_status: str) -> None:
    """A job whose session was already terminal (e.g. a duplicate job) still ends with the S6-5 mapping."""
    if session_status not in TERMINAL:
        return
    with engine.begin() as conn:
        row = conn.execute(
            text("SELECT a.error FROM analyst_sessions a WHERE a.id = :s"), {"s": job["payload"]["analyst_session_id"]}
        ).first()
        _finish_job(conn, job["id"], session_status, None if row is None else row[0])  # type: ignore[arg-type]
