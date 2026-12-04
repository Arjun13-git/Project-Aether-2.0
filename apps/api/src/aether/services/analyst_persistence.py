"""PostGIS persistence for the Phase 3.0 analyst (C8A §11; Resolution §O, S6-1–S6-10).

- :func:`submit_analyst` — request time. Under the request-key advisory lock: persist the canonical packet
  (idempotent, D5), reuse a healthy session (D6), terminalise a dead ``queued``/``running`` session whose job
  is already terminal (S6-2), otherwise create a new session at the same generation together with its
  ``analyst_turn`` job (``analysis_run_id = NULL``, payload ``{"analyst_session_id"}``, S6-4). One transaction.
- :class:`PgSessionStore` — the Stage 5 :class:`~aether.analyst.session.SessionStore` port. Attempt rows commit
  individually; :meth:`PgSessionStore.finish` is the single terminal transaction (session status, error,
  timestamps, ``analyst_assessments``, ``claims``, ``claim_evidence`` and the job's terminal status; S6-10).

Nothing here writes to ``analysis_runs``, evidence, measurements or any other Phase 1/2 table.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Mapping
from datetime import datetime
from typing import Any, Final

from sqlalchemy import Connection, Engine, text

from aether.analyst.orchestrator import AnalystOrchestrator
from aether.analyst.packet import AnalystPacket
from aether.analyst.provider import PROVIDER_TIERS as _PROVIDER_TIERS
from aether.analyst.render import RenderedAssessment, RenderedClaim
from aether.analyst.schema import AnalystAnswer
from aether.analyst.session import TERMINAL, AnalystSession, AttemptRecord, RequestIdentity, SessionStatus
from aether.domain.errors import AetherError, InvariantViolation, NotFound
from aether.jobs import queue

RAW_OUTPUT_LIMIT_BYTES: Final = 64 * 1024  # C8A §11 (the 32 KiB model-response cap is the validator's S1)
PROVIDER_TIERS: Final = _PROVIDER_TIERS  # Stage 8 C1
PARAM_FIELDS: Final = ("event_evidence_id", "category", "index", "statistic", "period")


def _j(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _notify(conn: Connection, job_id: Any, status: str) -> None:
    conn.execute(text("SELECT pg_notify('aether_events', :m)"), {"m": json.dumps({"job_id": str(job_id), "status": status})})


# --- consent (S6-3) ---------------------------------------------------------------------------------------


def consent_record(*, disclosure_version: str, provider_tier: str, acknowledged_at: datetime, provider: str) -> dict[str, str]:
    """The persisted consent object. ``provider.fake.v1`` sessions carry ``provider_tier = not_applicable``."""
    if not isinstance(disclosure_version, str) or not disclosure_version:
        raise AetherError("request_invalid", "consent needs the acknowledged disclosure version")
    if provider_tier not in PROVIDER_TIERS:
        raise AetherError("request_invalid", f"provider_tier {provider_tier!r} is not one of {sorted(PROVIDER_TIERS)}")
    if (provider == "fake") != (provider_tier == "not_applicable"):
        raise AetherError("request_invalid", "provider_tier is not_applicable exactly for the fake provider")
    if acknowledged_at.tzinfo is None:
        raise AetherError("request_invalid", "acknowledged_at must be timezone-aware")
    return {
        "disclosure_version": disclosure_version,
        "provider_tier": provider_tier,
        "acknowledged_at": acknowledged_at.isoformat(),
    }


# --- submission (request time) -----------------------------------------------------------------------------


def submit_analyst(
    engine: Engine, orchestrator: AnalystOrchestrator, packet: AnalystPacket, *, consent: Mapping[str, str]
) -> dict[str, Any]:
    """Create or reuse the analyst session for ``packet``. Returns ``{analyst_session_id, job_id, status, cached}``."""
    if hashlib.sha256(packet.canonical_json).hexdigest() != packet.packet_sha256:
        raise InvariantViolation("packet_hash_mismatch", "packet bytes do not match packet_sha256")
    ident = orchestrator.identity(packet)
    key = ident.request_key
    if consent.get("provider_tier") != ident.provider_tier:
        raise InvariantViolation("consent_tier_mismatch", "consent provider_tier differs from the request identity")
    with engine.begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(hashtext(:k))"), {"k": key})
        run = (
            conn.execute(text("SELECT project_id, aoi_id FROM analysis_runs WHERE id = :r"), {"r": packet.analysis_run_id})
            .mappings()
            .first()
        )
        if run is None:
            raise NotFound("analysis run", packet.analysis_run_id)
        if str(run["aoi_id"]) != packet.aoi_id:
            raise InvariantViolation("packet_scope", "packet AOI differs from the run's AOI")
        conn.execute(
            text(
                """INSERT INTO analyst_packets (packet_sha256, packet_version, analysis_run_id, aoi_id, canonical_json)
               VALUES (:h, :v, :r, :a, :j) ON CONFLICT (packet_sha256) DO NOTHING"""
            ),
            {"h": packet.packet_sha256, "v": packet.packet_version, "r": packet.analysis_run_id, "a": packet.aoi_id,
             "j": packet.canonical_json.decode("ascii")},
        )  # fmt: skip
        existing = (
            conn.execute(
                text(
                    """SELECT s.id, s.status, s.job_id, j.status AS job_status FROM analyst_sessions s
                   LEFT JOIN jobs j ON j.id = s.job_id
                   WHERE s.request_key = :k AND s.generation = :g AND s.status <> 'failed' FOR UPDATE OF s"""
                ),
                {"k": key, "g": ident.generation},
            )
            .mappings()
            .first()
        )
        if existing is not None:
            healthy = existing["status"] in ("completed", "invalid_output") or existing["job_status"] in ("queued", "running")
            if healthy:
                return {"analyst_session_id": str(existing["id"]), "job_id": _str(existing["job_id"]),
                        "status": existing["status"], "cached": True}  # fmt: skip
            # S6-2: the session's job is terminal; terminalise the dead session (audit record) and do not reuse it.
            reason = "cancelled" if existing["job_status"] == "cancelled" else "interrupted"
            conn.execute(
                text("UPDATE analyst_sessions SET status='failed', error=CAST(:e AS jsonb), finished_at=now() WHERE id=:id"),
                {"e": _j({"code": reason, "message": f"job is {existing['job_status'] or 'missing'}"}), "id": existing["id"]},
            )
        sid = uuid.uuid4()
        job_id = queue.enqueue(
            conn,
            kind="analyst_turn",
            project_id=run["project_id"],
            analysis_run_id=None,  # S6-4: the generic queue must never touch analysis_runs for analyst jobs
            idempotency_key=key,
            payload={"analyst_session_id": str(sid)},
        )
        conn.execute(
            text(
                """INSERT INTO analyst_sessions (id, project_id, analysis_run_id, aoi_id, mode, task, packet_sha256, versions,
                 prompt_sha256, response_schema_sha256, provider, provider_tier, adapter_version, model_id, model_config,
                 generation, request_key, consent, status, job_id)
               VALUES (:id, :p, :r, :a, 'run_assessment', :t, :h, CAST(:v AS jsonb), :ps, :rs, :prov, :tier, :ad, :m,
                 CAST(:mc AS jsonb), :g, :k, CAST(:c AS jsonb), 'queued', :job)"""
            ),
            {
                "id": sid,
                "p": run["project_id"],
                "r": packet.analysis_run_id,
                "a": packet.aoi_id,
                "t": ident.task,
                "h": ident.packet_sha256,
                "v": _j(dict(ident.versions)),
                "ps": ident.versions["prompt_sha256"],
                "rs": ident.response_schema_sha256,
                "prov": ident.provider,
                "tier": ident.provider_tier,
                "ad": ident.adapter_version,
                "m": ident.model_id,
                "mc": _j(dict(ident.model_config)),
                "g": ident.generation,
                "k": key,
                "c": _j(dict(consent)),
                "job": job_id,
            },
        )
    return {"analyst_session_id": str(sid), "job_id": str(job_id), "status": "queued", "cached": False}


def _str(v: Any) -> str | None:
    return None if v is None else str(v)


# --- the Stage 5 SessionStore port ---------------------------------------------------------------------------


class PgSessionStore:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    # Request-time operations go through submit_analyst (lock, consent, job); the orchestrator's own
    # submit() is not used with this store.
    def find_reusable(self, request_key: str, generation: int) -> AnalystSession | None:
        with self.engine.connect() as conn:
            sid = conn.execute(
                text("SELECT id FROM analyst_sessions WHERE request_key=:k AND generation=:g AND status <> 'failed'"),
                {"k": request_key, "g": generation},
            ).scalar()
        return None if sid is None else self.get(str(sid))

    def create(self, identity: RequestIdentity, packet: AnalystPacket) -> AnalystSession:
        raise InvariantViolation("submit_path", "analyst sessions are created by submit_analyst (consent, lock, job)")

    def get(self, session_id: str) -> AnalystSession:
        with self.engine.connect() as conn:
            row = (
                conn.execute(
                    text(
                        """SELECT s.*, p.canonical_json, p.packet_version FROM analyst_sessions s
                       JOIN analyst_packets p ON p.packet_sha256 = s.packet_sha256 WHERE s.id = :id"""
                    ),
                    {"id": session_id},
                )
                .mappings()
                .first()
            )
            if row is None:
                raise NotFound("analyst session", session_id)
            msgs = (
                conn.execute(text("SELECT * FROM analyst_messages WHERE session_id = :id ORDER BY attempt"), {"id": session_id})
                .mappings()
                .all()
            )
        canonical_bytes = row["canonical_json"].encode("ascii")
        packet = AnalystPacket(
            packet_version=row["packet_version"],
            analysis_run_id=str(row["analysis_run_id"]),
            aoi_id=str(row["aoi_id"]),
            packet=json.loads(canonical_bytes),
            canonical_json=canonical_bytes,
            packet_sha256=row["packet_sha256"],
        )
        identity = RequestIdentity(
            analysis_run_id=str(row["analysis_run_id"]),
            packet_sha256=row["packet_sha256"],
            task=row["task"],
            versions=row["versions"],
            response_schema_sha256=row["response_schema_sha256"],
            provider=row["provider"],
            provider_tier=row["provider_tier"],
            adapter_version=row["adapter_version"],
            model_id=row["model_id"],
            model_config=row["model_config"],
            generation=row["generation"],
        )
        if identity.request_key != row["request_key"]:
            raise InvariantViolation("request_key_mismatch", "stored session identity does not hash to its request key")
        attempts = [_attempt(dict(m)) for m in msgs]
        passed = [a for a in attempts if a.validation is not None and a.validation.get("passed")]
        return AnalystSession(
            id=str(row["id"]),
            identity=identity,
            packet=packet,
            status=row["status"],
            error=row["error"],
            attempts=attempts,
            answer_sha256=passed[-1].output_sha256 if row["status"] == "completed" and passed else None,
            assessment=None,  # the stored bytes are served as is: see assessment_bytes()
        )

    def status(self, session_id: str) -> str:
        with self.engine.connect() as conn:
            st = conn.execute(text("SELECT status FROM analyst_sessions WHERE id=:id"), {"id": session_id}).scalar()
        if st is None:
            raise NotFound("analyst session", session_id)
        return str(st)

    def claim(self, session_id: str) -> bool:
        with self.engine.begin() as conn:
            row = conn.execute(
                text(
                    "UPDATE analyst_sessions SET status='running', started_at=now() WHERE id=:id AND status='queued' RETURNING id"
                ),
                {"id": session_id},
            ).first()
        return row is not None

    def add_attempt(self, session_id: str, record: AttemptRecord) -> None:
        """One attempt, committed on its own (S6-10). ``output_sha256`` covers the complete output (S6-7)."""
        raw, truncated = record.raw_output, False
        if raw is not None:
            if record.output_sha256 != hashlib.sha256(raw.encode("utf-8")).hexdigest():
                raise InvariantViolation("output_hash", "attempt output_sha256 is not the hash of the complete output")
            raw, truncated = _truncate(raw)
        with self.engine.begin() as conn:
            status = conn.execute(
                text("SELECT status FROM analyst_sessions WHERE id=:id FOR UPDATE"), {"id": session_id}
            ).scalar()
            if status != "running":
                raise InvariantViolation("attempt_state", f"attempts are recorded only for running sessions, not {status}")
            conn.execute(
                text(
                    """INSERT INTO analyst_messages (session_id, attempt, request_sha256, raw_output, raw_output_truncated,
                     output_sha256, finish_state, validation, provider_response_id, model_version, tokens_in, tokens_out,
                     tokens_thinking, latency_ms, transport_retries)
                   VALUES (:s, :a, :rq, :raw, :tr, :oh, :fs, CAST(:v AS jsonb), :pr, :mv, :ti, :to, :tt, :lat, :ret)"""
                ),
                {
                    "s": session_id,
                    "a": record.attempt,
                    "rq": record.request_sha256,
                    "raw": raw,
                    "tr": truncated,
                    "oh": record.output_sha256,
                    "fs": record.finish_state,
                    "v": None if record.validation is None else _j(dict(record.validation)),
                    "pr": record.provider_response_id,
                    "mv": record.model_version,
                    "ti": record.tokens_in,
                    "to": record.tokens_out,
                    "tt": record.tokens_thinking,
                    "lat": record.latency_ms,
                    "ret": record.transport_retries,
                },
            )

    def finish(
        self,
        session_id: str,
        status: SessionStatus,
        *,
        error: Mapping[str, str] | None = None,
        answer_sha256: str | None = None,
        assessment: RenderedAssessment | None = None,
    ) -> None:
        """The single terminal transaction (S6-10), with the S6-5 job mapping."""
        if status not in TERMINAL:
            raise InvariantViolation("terminal_status", f"{status} is not terminal")
        if (status == "completed") != (assessment is not None and answer_sha256 is not None):
            raise InvariantViolation("terminal_payload", "an assessment exists exactly for completed sessions")
        with self.engine.begin() as conn:
            row = (
                conn.execute(text("SELECT status, job_id FROM analyst_sessions WHERE id=:id FOR UPDATE"), {"id": session_id})
                .mappings()
                .first()
            )
            if row is None:
                raise NotFound("analyst session", session_id)
            if row["status"] in TERMINAL:
                raise InvariantViolation("terminal_once", "an analyst session has exactly one terminal transaction")
            conn.execute(
                text("UPDATE analyst_sessions SET status=:st, error=CAST(:e AS jsonb), finished_at=now() WHERE id=:id"),
                {"st": status, "e": None if error is None else _j(dict(error)), "id": session_id},
            )
            if assessment is not None and answer_sha256 is not None:
                _write_assessment(conn, session_id, answer_sha256, assessment)
            if row["job_id"] is not None:
                _finish_job(conn, row["job_id"], status, error)

    def assessment_bytes(self, session_id: str) -> tuple[bytes, str] | None:
        """The stored canonical assessment bytes and their sha256 (never re-rendered, S6-1)."""
        with self.engine.connect() as conn:
            row = conn.execute(
                text("SELECT canonical_json, sha256 FROM analyst_assessments WHERE session_id=:id"), {"id": session_id}
            ).first()
        return None if row is None else (row[0].encode("ascii"), row[1])


def _truncate(raw: str) -> tuple[str, bool]:
    data = raw.encode("utf-8")
    if len(data) <= RAW_OUTPUT_LIMIT_BYTES:
        return raw, False
    return data[:RAW_OUTPUT_LIMIT_BYTES].decode("utf-8", errors="ignore"), True


def _attempt(m: Mapping[str, Any]) -> AttemptRecord:
    return AttemptRecord(
        attempt=m["attempt"],
        request_sha256=m["request_sha256"],
        raw_output=m["raw_output"],
        output_sha256=m["output_sha256"],
        finish_state=m["finish_state"],
        validation=m["validation"],
        provider_response_id=m["provider_response_id"],
        model_version=m["model_version"],
        tokens_in=m["tokens_in"],
        tokens_out=m["tokens_out"],
        tokens_thinking=m["tokens_thinking"],
        latency_ms=m["latency_ms"],
        transport_retries=m["transport_retries"],
    )


def _all_claims(a: RenderedAssessment) -> list[RenderedClaim]:
    return sorted([*a.summary, *a.findings, *(c for e in a.events for c in e.claims)], key=lambda c: c.ordinal)


def _write_assessment(conn: Connection, session_id: str, answer_sha256: str, a: RenderedAssessment) -> None:
    data = a.canonical_bytes()
    conn.execute(
        text(
            """INSERT INTO analyst_assessments (session_id, renderer_version, precision_version, canonical_json, sha256)
           VALUES (:s, :rv, :pv, :j, :h)"""
        ),
        {"s": session_id, "rv": a.renderer_version, "pv": a.precision_version, "j": data.decode("ascii"),
         "h": hashlib.sha256(data).hexdigest()},
    )  # fmt: skip
    msg = (
        conn.execute(
            text(
                """SELECT id, raw_output, raw_output_truncated FROM analyst_messages
               WHERE session_id=:s AND output_sha256=:h AND (validation->>'passed')::boolean ORDER BY attempt DESC LIMIT 1"""
            ),
            {"s": session_id, "h": answer_sha256},
        )
        .mappings()
        .first()
    )
    if msg is None or msg["raw_output_truncated"]:
        raise InvariantViolation("claims_source", "no complete validated attempt for the completed session")
    # Claim params come from the validated answer itself (the claim at the same ordinal); nothing is resolved anew.
    answer = AnalystAnswer.model_validate_json(msg["raw_output"], strict=True)
    for rc in _all_claims(a):
        source = answer.claims[rc.ordinal]
        if source.claim_type != rc.claim_type or tuple(source.evidence_ids) != rc.evidence_ids:
            raise InvariantViolation("claims_source", f"rendered claim {rc.ordinal} differs from the validated answer")
        claim_id = "cl_" + uuid.uuid4().hex
        conn.execute(
            text(
                """INSERT INTO claims (claim_id, analyst_message_id, kind, claim_type, section, params, template, evidence_ids,
                 measurement_ids, event_evidence_id, rendered_text, renderer_version, ordinal, validation_status)
               VALUES (:id, :m, :k, :t, :sec, CAST(:p AS jsonb), :tpl, :ev, :ms, :eev, :txt, :rv, :o, 'validated')"""
            ),
            {
                "id": claim_id,
                "m": msg["id"],
                "k": rc.kind,
                "t": rc.claim_type,
                "sec": rc.section,
                "p": _j({f: getattr(source, f) for f in PARAM_FIELDS}),
                "tpl": rc.template,
                "ev": list(rc.evidence_ids),
                "ms": list(rc.measurement_ids),
                "eev": rc.event_evidence_id,
                "txt": rc.rendered_text,
                "rv": a.renderer_version,
                "o": rc.ordinal,
            },
        )
        for ev in rc.evidence_ids:
            conn.execute(text("INSERT INTO claim_evidence (claim_id, evidence_id) VALUES (:c, :e)"), {"c": claim_id, "e": ev})


def _finish_job(conn: Connection, job_id: Any, status: SessionStatus, error: Mapping[str, str] | None) -> None:
    """S6-5: completed/invalid_output → succeeded; failed/cancelled → cancelled; other failed → failed (never retryable)."""
    if status in ("completed", "invalid_output"):
        job_status, job_error = "succeeded", None
    elif error is not None and error.get("code") == "cancelled":
        job_status, job_error = "cancelled", None
    else:
        job_status = "failed"
        job_error = {"code": (error or {}).get("code", "internal_error"), "message": (error or {}).get("message", ""),
                     "retryable": False, "stage": "analyst"}  # fmt: skip
    updated = conn.execute(
        text(
            """UPDATE jobs SET status=:st, error=CAST(:e AS jsonb), finished_at=now(), worker_id=NULL,
               stage=CASE WHEN :st='succeeded' THEN 'done' ELSE stage END,
               progress=CASE WHEN :st='succeeded' THEN 1 ELSE progress END
           WHERE id=:id AND status IN ('queued', 'running') RETURNING id"""
        ),
        {"st": job_status, "e": None if job_error is None else _j(job_error), "id": job_id},
    ).first()
    if updated is not None:
        _notify(conn, job_id, job_status)
