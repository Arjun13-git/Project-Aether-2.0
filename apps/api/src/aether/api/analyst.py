"""Analyst HTTP routes (C8A §12, §12.1): a thin transport layer over the Stage 2 packet builder and the Stage 6
submission and persistence services.

The API never calls a provider, runs the orchestrator, validates model output, renders, or builds claims. It
builds the deterministic packet, records consent, submits through :func:`submit_analyst` (which owns the request
key, advisory lock and cache) and reads persisted rows. The provider is injected (``AnalystRuntime``); without
one the analyst is unavailable.
"""

from __future__ import annotations

import hashlib
import uuid
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Final

from fastapi import APIRouter, Body, Depends, Request, Response
from fastapi.responses import JSONResponse
from sqlalchemy import Engine, text

from aether.analyst.config import build_analyst_provider
from aether.analyst.disclosure import DISCLOSURE_VERSION, disclosure_for
from aether.analyst.orchestrator import AnalystOrchestrator, versions_in_key
from aether.analyst.packet import PacketError
from aether.analyst.packet_source import build_analyst_packet
from aether.analyst.provider import AnalystProvider, capability_gaps
from aether.analyst.render import PRECISION_VERSION, RENDERER_VERSION
from aether.db.engine import get_engine
from aether.domain.errors import AetherError, NotFound
from aether.services.analyst_persistence import PgSessionStore, consent_record, submit_analyst

CONSENT_KEYS: Final = frozenset({"disclosure_version", "acknowledged"})
_OPTIONAL_BODY: Final = Body(default=None)  # missing body → consent_required (validated in _parse_consent)


@dataclass(frozen=True)
class AnalystRuntime:
    """The injected analyst provider (B4). ``provider_tier`` comes from the provider, never from the client."""

    provider: AnalystProvider
    model_config: Mapping[str, Any]

    @property
    def provider_tier(self) -> str:
        return self.provider.provider_tier

    @property
    def disclosure(self) -> str | None:
        return disclosure_for(self.provider.provider, self.provider.provider_tier)

    @property
    def usable(self) -> bool:
        """A frozen disclosure exists for (provider, provider_tier) and every required capability holds (C4, C6)."""
        return self.disclosure is not None and not capability_gaps(self.provider)


def configured_runtime(settings: Any) -> AnalystRuntime | None:
    """The runtime from ``AETHER_LLM_*`` settings; ``None`` when no provider is configured. Fails fast otherwise."""
    built = build_analyst_provider(settings)
    return None if built is None else AnalystRuntime(*built)


def analyst_runtime(request: Request) -> AnalystRuntime | None:
    return getattr(request.app.state, "analyst_runtime", None)


def engine() -> Engine:
    return get_engine()


def analyst_versions() -> dict[str, str]:
    return {**versions_in_key(), "renderer": RENDERER_VERSION, "precision": PRECISION_VERSION, "disclosure": DISCLOSURE_VERSION}


router = APIRouter(tags=["analyst"])


# --- consent (B1) ----------------------------------------------------------------------------------------------


def _parse_consent(body: Any) -> None:
    if body is None or (isinstance(body, dict) and "consent" not in body):
        raise AetherError("consent_required", "an analyst request needs the consent object")
    if not isinstance(body, dict) or set(body) != {"consent"}:
        raise AetherError(
            "request_invalid",
            "the body accepts only the consent object",
            details={"fields": sorted(body) if isinstance(body, dict) else []},
        )
    consent = body["consent"]
    if not isinstance(consent, dict) or set(consent) != CONSENT_KEYS:
        raise AetherError("request_invalid", "consent accepts exactly disclosure_version and acknowledged")
    if consent["acknowledged"] is not True:
        raise AetherError("request_invalid", "the disclosure must be acknowledged (acknowledged: true)")
    if consent["disclosure_version"] != DISCLOSURE_VERSION:
        raise AetherError("request_invalid", f"disclosure_version must be {DISCLOSURE_VERSION}")


def _require_runtime(runtime: AnalystRuntime | None) -> AnalystRuntime:
    if runtime is None or not runtime.usable:
        raise AetherError("analyst_unavailable", "the analyst is not configured", http_status=503)
    return runtime


def _orchestrator(runtime: AnalystRuntime, eng: Engine) -> AnalystOrchestrator:
    return AnalystOrchestrator(runtime.provider, PgSessionStore(eng), model_config=runtime.model_config)


# --- routes ---------------------------------------------------------------------------------------------------------


@router.get("/analyses/{analysis_id}/analyst/preflight")
def preflight(
    analysis_id: uuid.UUID, runtime: AnalystRuntime | None = Depends(analyst_runtime), eng: Engine = Depends(engine)
) -> Any:
    """Eligibility, packet summary, provider and disclosure. Builds the packet read-only; never calls a provider."""
    out: dict[str, Any] = {
        "analysis_run_id": str(analysis_id),
        "eligible": False,
        "reason": None,
        "packet_sha256": None,
        "packet_summary": None,
        "provider": None,
        "disclosure": None,
        "cached_session": None,
    }
    if runtime is not None:
        out["provider"] = {
            "provider": runtime.provider.provider,
            "adapter_version": runtime.provider.adapter_version,
            "model_id": runtime.provider.model_id,
            "provider_tier": runtime.provider_tier,
        }
        if runtime.usable:
            out["disclosure"] = {"version": DISCLOSURE_VERSION, "text": runtime.disclosure}
    try:
        packet = build_analyst_packet(eng, analysis_id)
    except PacketError as exc:
        out["reason"] = exc.code
        return out
    body = packet.packet
    sel = body["events"]["selection"]
    out["packet_sha256"] = packet.packet_sha256
    out["packet_summary"] = {
        "evidence_counts": dict(sorted(Counter(e["kind"] for e in body["evidence"]).items())),
        "events_total": sel["events_total"],
        "events_returned": sel["events_returned"],
        "events_truncated": sel["events_truncated"],
        "blocking_limitations": [lim["code"] for lim in body["limitations"] if lim["blocking"]],
    }
    if runtime is None or not runtime.usable:
        out["reason"] = "analyst_unavailable"
        return out
    out["eligible"] = True
    key = _orchestrator(runtime, eng).identity(packet).request_key
    with eng.connect() as conn:
        row = conn.execute(
            text("SELECT id, status FROM analyst_sessions WHERE request_key=:k AND generation=1 AND status <> 'failed'"),
            {"k": key},
        ).first()
    if row is not None:
        out["cached_session"] = {"analyst_session_id": str(row[0]), "status": row[1]}
    return out


@router.post("/analyses/{analysis_id}/analyst", status_code=202)
def submit(
    analysis_id: uuid.UUID,
    body: Any = _OPTIONAL_BODY,
    runtime: AnalystRuntime | None = Depends(analyst_runtime),
    eng: Engine = Depends(engine),
) -> Any:
    """Request an AI interpretation of a change run. 202 new session, 200 existing non-failed session (D6)."""
    _parse_consent(body)
    rt = _require_runtime(runtime)
    packet = build_analyst_packet(eng, analysis_id)  # 404 / 409 / 422 / 500 packet errors per C8A §12
    consent = consent_record(
        disclosure_version=DISCLOSURE_VERSION,
        provider_tier=rt.provider_tier,
        acknowledged_at=datetime.now(UTC),
        provider=rt.provider.provider,
    )
    out = submit_analyst(eng, _orchestrator(rt, eng), packet, consent=consent)
    payload = {"analyst_session_id": out["analyst_session_id"], "job_id": out["job_id"], "cached": out["cached"]}
    return JSONResponse(status_code=200 if out["cached"] else 202, content=payload)


@router.get("/analyses/{analysis_id}/analyst")
def list_sessions(analysis_id: uuid.UUID, eng: Engine = Depends(engine)) -> Any:
    with eng.connect() as conn:
        if conn.execute(text("SELECT 1 FROM analysis_runs WHERE id=:r"), {"r": analysis_id}).first() is None:
            raise NotFound("analysis run", str(analysis_id))
        rows = conn.execute(
            text(
                """SELECT id, status, error, job_id, packet_sha256, created_at, started_at, finished_at
               FROM analyst_sessions WHERE analysis_run_id=:r ORDER BY created_at DESC, id"""
            ),
            {"r": analysis_id},
        ).mappings()
        return [
            {
                "analyst_session_id": str(r["id"]),
                "status": r["status"],
                "error": _public_error(r["error"]),
                "job_id": None if r["job_id"] is None else str(r["job_id"]),
                "packet_sha256": r["packet_sha256"],
                "created_at": _ts(r["created_at"]),
                "started_at": _ts(r["started_at"]),
                "finished_at": _ts(r["finished_at"]),
            }
            for r in rows
        ]


@router.get("/analyst/sessions/{session_id}")
def get_session(session_id: uuid.UUID, eng: Engine = Depends(engine)) -> Any:
    s = _session_row(eng, session_id)
    msgs = _messages(eng, session_id)
    passed = [m for m in msgs if m["validation"] and m["validation"].get("passed")]
    answer = passed[-1] if s["status"] == "completed" and passed else None
    return {
        "analyst_session_id": str(s["id"]),
        "analysis_run_id": str(s["analysis_run_id"]),
        "job_id": None if s["job_id"] is None else str(s["job_id"]),
        "status": s["status"],
        "error": _public_error(s["error"]),
        "generation": s["generation"],
        "versions": s["versions"],
        "provider": {
            "provider": s["provider"],
            "provider_tier": s["provider_tier"],
            "adapter_version": s["adapter_version"],
            "model_id": s["model_id"],
            "model_config": s["model_config"],
            "model_version": None if answer is None else answer["model_version"],
        },
        "consent": s["consent"],
        "packet_sha256": s["packet_sha256"],
        "response_schema_sha256": s["response_schema_sha256"],
        "answer_sha256": None if answer is None else answer["output_sha256"],
        "attempts": [
            {
                "attempt": m["attempt"],
                "finish_state": m["finish_state"],
                "passed": None if m["validation"] is None else m["validation"]["passed"],
                "failure_class": None if m["validation"] is None else m["validation"]["failure_class"],
                "codes": [] if m["validation"] is None else sorted({f["code"] for f in m["validation"]["failures"]}),
                "transport_retries": m["transport_retries"],
            }
            for m in msgs
        ],
        "created_at": _ts(s["created_at"]),
        "started_at": _ts(s["started_at"]),
        "finished_at": _ts(s["finished_at"]),
    }


@router.get("/analyst/sessions/{session_id}/assessment")
def get_assessment(session_id: uuid.UUID, eng: Engine = Depends(engine)) -> Any:
    """The stored assessment, byte-identical, in the §12.1 envelope. Never re-rendered."""
    s = _session_row(eng, session_id)
    if s["status"] != "completed":
        err = s["error"] or {}
        raise AetherError(
            "analyst_not_completed",
            f"the analyst session is {s['status']}",
            http_status=409,
            details={"status": s["status"], "error_code": err.get("code")},
        )
    with eng.connect() as conn:
        a = (
            conn.execute(
                text(
                    "SELECT renderer_version, precision_version, canonical_json, sha256 "
                    "FROM analyst_assessments WHERE session_id=:s"
                ),
                {"s": session_id},
            )
            .mappings()
            .first()
        )
        claims = (
            conn.execute(
                text(
                    """SELECT c.claim_id, c.ordinal, c.kind, c.claim_type, c.rendered_text, c.evidence_ids, c.measurement_ids
               FROM claims c JOIN analyst_messages m ON m.id = c.analyst_message_id
               WHERE m.session_id = :s ORDER BY c.ordinal"""
                ),
                {"s": session_id},
            )
            .mappings()
            .all()
        )
    if a is None or hashlib.sha256(a["canonical_json"].encode("utf-8")).hexdigest() != a["sha256"]:
        raise AetherError("internal_error", "stored assessment failed its integrity check", http_status=500)
    msgs = [m for m in _messages(eng, session_id) if m["validation"] and m["validation"].get("passed")]
    return {
        "origin": "ai_interpretation",
        "analyst_session_id": str(s["id"]),
        "packet_sha256": s["packet_sha256"],
        "versions": s["versions"],
        "model": {
            "provider": s["provider"],
            "model_id": s["model_id"],
            "model_version": msgs[-1]["model_version"] if msgs else None,
        },
        "generated_at": _ts(s["finished_at"]),
        "assessment": {
            "renderer_version": a["renderer_version"],
            "precision_version": a["precision_version"],
            "sha256": a["sha256"],
            "canonical_json": a["canonical_json"],
        },
        "claims": [
            {
                "claim_id": c["claim_id"],
                "ordinal": c["ordinal"],
                "kind": c["kind"],
                "claim_type": c["claim_type"],
                "rendered_text": c["rendered_text"],
                "evidence_ids": list(c["evidence_ids"]),
                "measurement_ids": list(c["measurement_ids"]),
            }
            for c in claims
        ],
    }


@router.get("/analyst/sessions/{session_id}/packet")
def get_packet(session_id: uuid.UUID, eng: Engine = Depends(engine)) -> Response:
    s = _session_row(eng, session_id)
    with eng.connect() as conn:
        data = conn.execute(
            text("SELECT canonical_json FROM analyst_packets WHERE packet_sha256=:h"), {"h": s["packet_sha256"]}
        ).scalar_one()
    raw = data.encode("ascii")
    if hashlib.sha256(raw).hexdigest() != s["packet_sha256"]:
        raise AetherError("internal_error", "stored packet failed its integrity check", http_status=500)
    return Response(content=raw, media_type="application/json")


@router.get("/analyst/sessions/{session_id}/audit")
def get_audit(session_id: uuid.UUID, eng: Engine = Depends(engine)) -> Any:
    """Per-attempt audit data. Raw outputs are returned as JSON strings (data), never rendered."""
    s = _session_row(eng, session_id)
    return {
        "analyst_session_id": str(s["id"]),
        "attempts": [
            {
                "attempt": m["attempt"],
                "finish_state": m["finish_state"],
                "raw_output": m["raw_output"],
                "raw_output_truncated": m["raw_output_truncated"],
                "output_sha256": m["output_sha256"],
                "request_sha256": m["request_sha256"],
                "validation": m["validation"],
                "transport_retries": m["transport_retries"],
                "created_at": _ts(m["created_at"]),
            }
            for m in _messages(eng, session_id)
        ],
    }


# --- helpers ----------------------------------------------------------------------------------------------------------


def _session_row(eng: Engine, session_id: uuid.UUID) -> Mapping[str, Any]:
    with eng.connect() as conn:
        row = conn.execute(text("SELECT * FROM analyst_sessions WHERE id=:s"), {"s": session_id}).mappings().first()
    if row is None:
        raise NotFound("analyst session", str(session_id))
    return dict(row)


def _messages(eng: Engine, session_id: uuid.UUID) -> list[Mapping[str, Any]]:
    with eng.connect() as conn:
        return [
            dict(m)
            for m in conn.execute(
                text(
                    """SELECT attempt, finish_state, raw_output, raw_output_truncated, output_sha256, request_sha256, validation,
                     model_version, transport_retries, created_at FROM analyst_messages WHERE session_id=:s ORDER BY attempt"""
                ),
                {"s": session_id},
            ).mappings()
        ]


def _public_error(err: Mapping[str, Any] | None) -> dict[str, str] | None:
    """Failure reason codes are public; internal-error detail stays in the logs, not the API."""
    if err is None:
        return None
    code = str(err.get("code", "internal_error"))
    message = "internal error" if code == "internal_error" else str(err.get("message", code))
    return {"code": code, "message": message}


def _ts(v: datetime | None) -> str | None:
    return None if v is None else v.isoformat()
