"""Phase 3 Stage 6: analyst persistence, job integration and worker execution (C8A §11; Resolution §O S6-1–S6-10).

Change runs come from the real Phase 2 pipeline (synthetic worlds, as in test_change_persistence.py). The analyst
side uses ``provider.fake.v1`` with a fake clock; no network and no LLM.
"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

from aether.analyst.orchestrator import AnalystOrchestrator
from aether.analyst.packet_source import build_analyst_packet
from aether.analyst.provider import ProviderRequest
from aether.analyst.providers.fake import Fail, FakeClock, FakeProvider, Respond, minimal_valid_answer
from aether.analyst.render import render
from aether.analyst.validator import validate
from aether.domain.errors import AetherError, InvariantViolation
from aether.jobs import queue
from aether.jobs.worker import run_job
from aether.services import analyst_persistence as ap
from aether.storage.store import LocalFilesystemStore
from tests.integration.test_change_persistence import SCENARIOS, _execute

pytestmark = pytest.mark.db

MC = {"api_surface": "fake", "max_output_tokens": 8192, "thinking_level": "low"}
NAMES = ("overlap", "not_verified", "insufficient_coverage")


@pytest.fixture(scope="module")
def runs(engine: Engine, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    with engine.begin() as conn:
        conn.execute(text("SET LOCAL aether.project_delete = 'on'"))
        conn.execute(text("TRUNCATE projects, scenes, assets CASCADE"))
    store = LocalFilesystemStore(tmp_path_factory.mktemp("analyst-store"))
    return {n: _execute(engine, store, f"s6-{n}", SCENARIOS[n]) for n in NAMES}


@pytest.fixture
def db(engine: Engine, runs: dict[str, Any]) -> Engine:
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE analyst_packets, analyst_sessions CASCADE"))
        conn.execute(text("DELETE FROM jobs WHERE kind = 'analyst_turn'"))
    return engine


def rich_answer(req: ProviderRequest) -> str:
    """A valid answer citing several packet evidence entries (outcome, counts, periods, co-registration, events)."""
    doc = json.loads(req.user_json)
    p = doc["packet"]
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for e in p["evidence"]:
        by_kind.setdefault(e["kind"], []).append(e)

    def c(t: str, s: str, ids: list[str], **kw: Any) -> dict[str, Any]:
        return {
            "claim_type": t,
            "section": s,
            "evidence_ids": ids,
            **{k: kw.get(k) for k in ("event_evidence_id", "category", "index", "statistic", "period")},
        }

    cov, coreg = by_kind["coverage_statistic"][0]["evidence_id"], by_kind["coregistration_check"][0]["evidence_id"]
    claims = [
        c("run_outcome", "summary", [cov]),
        c("periods_compared", "finding", [cov]),
        c("coregistration_result", "finding", [coreg]),
    ]
    if p["run"]["outcome"] == "completed":
        summ = by_kind["change_summary"][0]["evidence_id"]
        claims.append(c("change_event_count", "summary", [summ]))
        for ev in by_kind.get("change_event", [])[:2]:
            eid = ev["evidence_id"]
            claims += [c("event_summary", "event", [eid], event_evidence_id=eid),
                       c("event_correlate", "event", [eid], event_evidence_id=eid, category=ev["facts"]["category"])]  # fmt: skip
    else:
        claims.append(c("run_not_compared", "summary", [cov]))
    unanswered = [{"topic": "cause_of_change", "reason_code": "requires_human_judgement"}]
    if p["events"]["selection"]["events_truncated"]:
        unanswered.append({"topic": "events_not_in_packet", "reason_code": "events_truncated"})
    blocking = sorted(lim["code"] for lim in p["limitations"] if lim["blocking"])
    return json.dumps(
        {
            "contract": doc["contract"],
            "packet_sha256": doc["packet_sha256"],
            "claims": claims,
            "caveat_codes": blocking,
            "unanswered": unanswered,
        }
    )


def repairable(req: ProviderRequest) -> str:
    a = json.loads(rich_answer(req))
    a["unanswered"].append({"topic": "events_not_in_packet", "reason_code": "events_truncated"})  # no truncation here
    return json.dumps(a)


class H:
    """Harness: one fake provider + clock shared by the request-time and the worker-time orchestrators."""

    def __init__(
        self, engine: Engine, runs: dict[str, Any], name: str, script: list[Any], model_config: dict[str, Any] | None = None
    ):
        self.engine = engine
        self.clock = FakeClock()
        self.provider = FakeProvider(script, clock=self.clock)
        self.store = ap.PgSessionStore(engine)
        self.model_config = model_config or MC
        self.orch = AnalystOrchestrator(
            self.provider, self.store, model_config=MC, clock=self.clock, sleep=self.clock.sleep, jitter=lambda: 1.0
        )
        self.packet = build_analyst_packet(engine, runs[name]["run_id"])

    def submit(self) -> dict[str, Any]:
        consent = ap.consent_record(
            disclosure_version="analyst.disclosure.v1",
            provider_tier="not_applicable",
            acknowledged_at=datetime.now(UTC),
            provider="fake",
        )
        return ap.submit_analyst(self.engine, self.orch, self.packet, consent=consent)

    def work(self) -> dict[str, Any]:
        job = queue.claim(self.engine, "s6-worker")
        assert job is not None and job["kind"] == "analyst_turn"
        run_job(
            self.engine,
            job,
            analyst_provider=self.provider,
            analyst_model_config=self.model_config,
            analyst_clock=self.clock,
            analyst_sleep=self.clock.sleep,
        )
        return job


def q(engine: Engine, sql: str, **kw: Any) -> list[dict[str, Any]]:
    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(text(sql), kw).mappings()]


def one(engine: Engine, sql: str, **kw: Any) -> dict[str, Any]:
    rows = q(engine, sql, **kw)
    assert len(rows) == 1, rows
    return rows[0]


def runs_fingerprint(engine: Engine) -> str:
    rows = q(engine, "SELECT id, status, outcome, completed_at FROM analysis_runs ORDER BY id")
    return hashlib.sha256(json.dumps(rows, default=str).encode()).hexdigest()


# --- persistence at submit ---------------------------------------------------------------------------------------


def test_submit_persists_packet_session_consent_and_job(db, runs):
    h = H(db, runs, "overlap", [])
    before = runs_fingerprint(db)
    out = h.submit()
    assert out["cached"] is False and out["status"] == "queued"
    pkt = one(db, "SELECT * FROM analyst_packets")
    assert pkt["canonical_json"].encode() == h.packet.canonical_json and pkt["packet_sha256"] == h.packet.packet_sha256
    s = one(db, "SELECT * FROM analyst_sessions")
    ident = h.orch.identity(h.packet)
    assert (str(s["id"]), s["request_key"], s["generation"], s["status"]) == (
        out["analyst_session_id"],
        ident.request_key,
        1,
        "queued",
    )
    assert s["versions"] == dict(ident.versions) and s["model_config"] == MC and s["provider"] == "fake"
    assert s["response_schema_sha256"] == ident.response_schema_sha256 and s["prompt_sha256"] == ident.versions["prompt_sha256"]
    assert (
        set(s["consent"]) == {"disclosure_version", "provider_tier", "acknowledged_at"}
        and s["consent"]["provider_tier"] == "not_applicable"
    )
    job = one(db, "SELECT * FROM jobs WHERE kind='analyst_turn'")
    assert job["analysis_run_id"] is None and job["payload"] == {"analyst_session_id": out["analyst_session_id"]}
    assert str(job["id"]) == out["job_id"] == str(s["job_id"]) and job["idempotency_key"] == ident.request_key
    assert runs_fingerprint(db) == before


def test_packet_persistence_is_idempotent_and_hash_bound(db, runs):
    h = H(db, runs, "overlap", [])
    h.submit()
    h.submit()
    assert len(q(db, "SELECT 1 FROM analyst_packets")) == 1
    with pytest.raises(DBAPIError), db.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO analyst_packets (packet_sha256, packet_version, analysis_run_id, aoi_id, canonical_json) "
                "VALUES (:h, 'analyst.packet.v2', :r, :a, '{}')"
            ),
            {"h": "0" * 64, "r": h.packet.analysis_run_id, "a": h.packet.aoi_id},
        )
    with pytest.raises(DBAPIError), db.begin() as conn:
        conn.execute(text("UPDATE analyst_packets SET canonical_json = canonical_json"))


@pytest.mark.parametrize(
    ("tier", "provider"),
    [("paid", "fake"), ("not_applicable", "gemini"), ("free", "fake"), ("unpaid", "gemini"), ("llm", "gemini")],
)
def test_consent_vocabulary_and_fake_provider_tier(tier, provider):
    with pytest.raises(AetherError):
        ap.consent_record(
            disclosure_version="analyst.disclosure.v1", provider_tier=tier, acknowledged_at=datetime.now(UTC), provider=provider
        )
    with pytest.raises(AetherError):
        ap.consent_record(
            disclosure_version="", provider_tier="not_applicable", acknowledged_at=datetime.now(UTC), provider="fake"
        )


def test_consent_check_constraint(db, runs):
    h = H(db, runs, "overlap", [])
    sid = h.submit()["analyst_session_id"]
    with pytest.raises(DBAPIError), db.begin() as conn:
        conn.execute(text("UPDATE analyst_sessions SET consent = '{}'::jsonb WHERE id = :i"), {"i": sid})


_OK_CONSENT = '{"disclosure_version": "analyst.disclosure.v1", "provider_tier": "not_applicable", "acknowledged_at": "x"}'


def _copy_session(db: Engine, sid: str, tier: str, consent: str) -> None:
    """Insert a queued copy of a session with another request key, tier and consent (CHECK constraints only)."""
    with db.begin() as conn:
        conn.execute(
            text(
                """INSERT INTO analyst_sessions (id, project_id, analysis_run_id, aoi_id, mode, task, packet_sha256, versions,
                 prompt_sha256, response_schema_sha256, provider, provider_tier, adapter_version, model_id, model_config,
                 generation, request_key, consent, status)
               SELECT gen_random_uuid(), project_id, analysis_run_id, aoi_id, mode, task, packet_sha256, versions,
                 prompt_sha256, response_schema_sha256, provider, :tier, adapter_version, model_id, model_config,
                 generation, :k, CAST(:c AS jsonb), 'queued' FROM analyst_sessions WHERE id = :i"""
            ),
            {"tier": tier, "c": consent, "i": sid, "k": hashlib.sha256(tier.encode() + consent.encode()).hexdigest()},
        )


@pytest.mark.parametrize(
    ("tier", "consent"),
    [
        ("unpaid", _OK_CONSENT.replace("not_applicable", "unpaid")),  # Stage 8 C1: the retired vocabulary is rejected
        ("free", _OK_CONSENT),  # consent.provider_tier must equal the session's provider_tier
        ("not_applicable", _OK_CONSENT.replace("provider_tier", "llm_tier")),  # the retired consent key
        ("not_applicable", _OK_CONSENT.replace('"not_applicable"', '"paid"')),
    ],
)
def test_provider_tier_column_and_consent_checks(db, runs, tier, consent):
    h = H(db, runs, "overlap", [])
    sid = h.submit()["analyst_session_id"]
    _copy_session(db, sid, "not_applicable", _OK_CONSENT)  # positive control: the copy itself is valid
    with pytest.raises(DBAPIError):
        _copy_session(db, sid, tier, consent)


def test_provider_tier_is_stored_and_rebuilds_the_identity(db, runs):
    h = H(db, runs, "overlap", [])
    sid = h.submit()["analyst_session_id"]
    row = q(db, "SELECT provider_tier, consent FROM analyst_sessions WHERE id = :i", i=sid)[0]
    assert row["provider_tier"] == row["consent"]["provider_tier"] == "not_applicable"
    session = h.store.get(sid)  # PgSessionStore rebuilds the identity from columns and checks the request key
    assert session.identity.provider_tier == "not_applicable"
    assert session.request_key == h.orch.identity(h.packet).request_key


def test_provider_tier_is_immutable(db, runs):
    h = H(db, runs, "overlap", [])
    sid = h.submit()["analyst_session_id"]
    with pytest.raises(DBAPIError), db.begin() as conn:
        conn.execute(text("UPDATE analyst_sessions SET provider_tier = 'free' WHERE id = :i"), {"i": sid})


def test_consent_tier_must_match_the_identity(db, runs):
    h = H(db, runs, "overlap", [])
    bad = {
        "disclosure_version": "analyst.disclosure.v1",
        "provider_tier": "free",
        "acknowledged_at": datetime.now(UTC).isoformat(),
    }
    with pytest.raises(InvariantViolation):
        ap.submit_analyst(h.engine, h.orch, h.packet, consent=bad)
    assert q(db, "SELECT count(*) AS n FROM analyst_sessions")[0]["n"] == 0


# --- idempotency and dead sessions (S6-2) -------------------------------------------------------------------------


def test_duplicate_submission_reuses_the_queued_session(db, runs):
    h = H(db, runs, "overlap", [])
    a, b = h.submit(), h.submit()
    assert b["cached"] and b["analyst_session_id"] == a["analyst_session_id"] and b["job_id"] == a["job_id"]
    assert len(q(db, "SELECT 1 FROM jobs WHERE kind='analyst_turn'")) == 1


def test_concurrent_submissions_create_one_session(db, runs):
    h = H(db, runs, "overlap", [])
    results: list[dict[str, Any]] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(8)

    def go() -> None:
        try:
            barrier.wait()
            results.append(h.submit())
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=go) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len({r["analyst_session_id"] for r in results}) == 1 and sum(not r["cached"] for r in results) == 1
    assert len(q(db, "SELECT 1 FROM analyst_sessions")) == 1 and len(q(db, "SELECT 1 FROM jobs WHERE kind='analyst_turn'")) == 1


def test_healthy_running_session_is_reused_without_mutation(db, runs):
    h = H(db, runs, "overlap", [])
    first = h.submit()
    job = queue.claim(db, "busy-worker")
    assert job is not None and h.store.claim(first["analyst_session_id"])
    before = one(db, "SELECT * FROM analyst_sessions")
    again = h.submit()
    assert again["cached"] and again["analyst_session_id"] == first["analyst_session_id"] and again["status"] == "running"
    assert one(db, "SELECT * FROM analyst_sessions") == before


def test_dead_queued_session_after_job_cancellation(db, runs):
    h = H(db, runs, "overlap", [Respond(build=rich_answer)])
    first = h.submit()
    with db.begin() as conn:
        queue.request_cancel(conn, first["job_id"])
    second = h.submit()
    assert not second["cached"] and second["analyst_session_id"] != first["analyst_session_id"]
    old = one(db, "SELECT * FROM analyst_sessions WHERE id=:i", i=first["analyst_session_id"])
    new = one(db, "SELECT * FROM analyst_sessions WHERE id=:i", i=second["analyst_session_id"])
    assert (old["status"], old["error"]["code"]) == ("failed", "cancelled")
    assert (new["status"], new["generation"], new["request_key"]) == ("queued", 1, old["request_key"])
    with pytest.raises(DBAPIError), db.begin() as conn:  # the dead session is an immutable audit record
        conn.execute(
            text("UPDATE analyst_sessions SET status='queued', finished_at=NULL, error=NULL WHERE id=:i"),
            {"i": first["analyst_session_id"]},
        )
    h.work()
    assert one(db, "SELECT status FROM analyst_sessions WHERE id=:i", i=second["analyst_session_id"])["status"] == "completed"


def test_dead_running_session_after_its_job_failed(db, runs):
    h = H(db, runs, "overlap", [Respond(build=rich_answer)])
    first = h.submit()
    job = queue.claim(db, "lost-worker")
    assert job is not None and h.store.claim(first["analyst_session_id"])
    with db.begin() as conn:  # the reaper gave up on the job (attempts exhausted)
        conn.execute(
            text("UPDATE jobs SET status='failed', error='{\"code\":\"worker_lost\"}'::jsonb, finished_at=now() WHERE id=:j"),
            {"j": job["id"]},
        )
    second = h.submit()
    old = one(db, "SELECT * FROM analyst_sessions WHERE id=:i", i=first["analyst_session_id"])
    assert (old["status"], old["error"]["code"]) == ("failed", "interrupted") and not second["cached"]
    h.work()
    assert one(db, "SELECT status FROM analyst_sessions WHERE id=:i", i=second["analyst_session_id"])["status"] == "completed"


def test_reaped_running_job_makes_no_provider_call_and_next_submit_is_usable(db, runs):
    h = H(db, runs, "overlap", [Respond(build=rich_answer)])
    first = h.submit()
    job = queue.claim(db, "crashing-worker")
    assert job is not None and h.store.claim(first["analyst_session_id"])  # the worker died after claiming
    with db.begin() as conn:
        conn.execute(text("UPDATE jobs SET heartbeat_at = now() - interval '10 minutes' WHERE id=:j"), {"j": job["id"]})
    assert queue.reap_stale(db) == 1
    assert one(db, "SELECT status FROM jobs WHERE id=:j", j=job["id"])["status"] == "queued"  # requeued (attempt 2 of 3)
    h.work()  # the requeued job finds its session running → interrupted, zero provider calls
    s = one(db, "SELECT status, error FROM analyst_sessions WHERE id=:i", i=first["analyst_session_id"])
    assert (s["status"], s["error"]["code"], h.provider.calls) == ("failed", "interrupted", 0)
    assert one(db, "SELECT status, error FROM jobs WHERE id=:j", j=job["id"])["status"] == "failed"
    second = h.submit()
    assert not second["cached"]
    h.work()
    assert one(db, "SELECT status FROM analyst_sessions WHERE id=:i", i=second["analyst_session_id"])["status"] == "completed"
    assert h.provider.calls == 1


# --- worker execution and terminal mapping (S6-5, S6-10) ------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_completed_session_persists_assessment_claims_and_evidence(db, runs, name):
    h = H(db, runs, name, [Respond(build=rich_answer)])
    before = runs_fingerprint(db)
    out = h.submit()
    h.work()
    sid = out["analyst_session_id"]
    s = one(db, "SELECT status, error, started_at, finished_at FROM analyst_sessions WHERE id=:i", i=sid)
    assert s["status"] == "completed" and s["error"] is None and s["started_at"] and s["finished_at"]
    job = one(db, "SELECT status, error, analysis_run_id FROM jobs WHERE id=:j", j=out["job_id"])
    assert (job["status"], job["error"], job["analysis_run_id"]) == ("succeeded", None, None)
    (msg,) = q(db, "SELECT * FROM analyst_messages WHERE session_id=:i", i=sid)
    raw = rich_answer(h.provider.requests[0])
    assert (
        msg["output_sha256"] == hashlib.sha256(raw.encode()).hexdigest()
        and msg["raw_output"] == raw
        and not msg["raw_output_truncated"]
    )
    assert msg["validation"]["validator_version"] == "analyst.validator.v2" and msg["validation"]["passed"] is True
    assert set(msg["validation"]) == {"validator_version", "passed", "failure_class", "stages_run", "failures"}
    stored = h.store.assessment_bytes(sid)
    assert stored is not None
    data, sha = stored
    assert sha == hashlib.sha256(data).hexdigest()
    expected = render(h.packet, validate(h.packet, raw, "stop")).canonical_bytes()
    assert data == expected  # the exact analyst.render.v2 bytes, stored not reconstructed
    a = one(db, "SELECT renderer_version, precision_version FROM analyst_assessments WHERE session_id=:i", i=sid)
    assert (a["renderer_version"], a["precision_version"]) == ("analyst.render.v2", "analyst.precision.v1")
    claims = q(db, "SELECT * FROM claims WHERE analyst_message_id=:m ORDER BY ordinal", m=msg["id"])
    answer = json.loads(raw)
    assert [c["claim_type"] for c in claims] == [c["claim_type"] for c in answer["claims"]]
    for c, src in zip(claims, answer["claims"], strict=True):
        assert c["claim_id"].startswith("cl_") and len(c["claim_id"]) == 35
        assert c["evidence_ids"] == src["evidence_ids"] and c["template"] == f"{c['claim_type']}@analyst.render.v2"
        assert c["params"] == {k: src[k] for k in ("event_evidence_id", "category", "index", "statistic", "period")}
        ce = [
            r["evidence_id"]
            for r in q(db, "SELECT evidence_id FROM claim_evidence WHERE claim_id=:c ORDER BY evidence_id", c=c["claim_id"])
        ]
        assert ce == sorted(src["evidence_ids"])
    assert runs_fingerprint(db) == before


def test_invalid_output_maps_to_job_succeeded_without_claims(db, runs):
    def integrity(req: ProviderRequest) -> str:
        a = json.loads(rich_answer(req))
        a["claims"][0]["evidence_ids"] = ["ev_" + "0" * 32]
        return json.dumps(a)

    h = H(db, runs, "overlap", [Respond(build=integrity), Respond(build=rich_answer)])
    out = h.submit()
    h.work()
    s = one(db, "SELECT status FROM analyst_sessions WHERE id=:i", i=out["analyst_session_id"])
    assert s["status"] == "invalid_output" and h.provider.calls == 1
    assert one(db, "SELECT status FROM jobs WHERE id=:j", j=out["job_id"])["status"] == "succeeded"
    assert q(db, "SELECT 1 FROM claims") == [] and q(db, "SELECT 1 FROM analyst_assessments") == []


def test_repair_path_persists_two_attempts(db, runs):
    h = H(db, runs, "overlap", [Respond(build=repairable), Respond(build=rich_answer)])
    out = h.submit()
    h.work()
    msgs = q(
        db, "SELECT attempt, validation FROM analyst_messages WHERE session_id=:i ORDER BY attempt", i=out["analyst_session_id"]
    )
    assert [m["attempt"] for m in msgs] == [1, 2] and [m["validation"]["passed"] for m in msgs] == [False, True]
    claims = q(db, "SELECT c.analyst_message_id, m.attempt FROM claims c JOIN analyst_messages m ON m.id = c.analyst_message_id")
    assert claims and {c["attempt"] for c in claims} == {2}


def test_provider_error_maps_to_job_failed_and_no_response_fields_are_null(db, runs):
    h = H(db, runs, "overlap", [Fail("auth", http_status=401)])
    out = h.submit()
    h.work()
    s = one(db, "SELECT status, error FROM analyst_sessions WHERE id=:i", i=out["analyst_session_id"])
    assert (s["status"], s["error"]["code"]) == ("failed", "provider_error")
    job = one(db, "SELECT status, error FROM jobs WHERE id=:j", j=out["job_id"])
    assert job["status"] == "failed" and job["error"]["code"] == "provider_error" and job["error"]["retryable"] is False
    (m,) = q(db, "SELECT * FROM analyst_messages WHERE session_id=:i", i=out["analyst_session_id"])
    assert (m["raw_output"], m["output_sha256"], m["finish_state"], m["validation"], m["raw_output_truncated"]) == (
        None,
        None,
        None,
        None,
        False,
    )


def test_cancellation_maps_to_job_cancelled(db, runs):
    h = H(db, runs, "overlap", [])
    out = h.submit()

    def cancel_then_repairable(req: ProviderRequest) -> str:
        with db.begin() as conn:
            queue.request_cancel(conn, out["job_id"])  # cancellation arrives while attempt 1 is in flight
        return repairable(req)

    h.provider.script = [Respond(build=cancel_then_repairable), Respond(build=rich_answer)]
    h.work()
    s = one(db, "SELECT status, error FROM analyst_sessions WHERE id=:i", i=out["analyst_session_id"])
    assert (s["status"], s["error"]["code"], h.provider.calls) == ("failed", "cancelled", 1)
    assert one(db, "SELECT status FROM jobs WHERE id=:j", j=out["job_id"])["status"] == "cancelled"


def test_raw_output_is_hashed_complete_and_stored_truncated(db, runs):
    big = "x" * (70 * 1024)  # > 32 KiB → S1 output_too_large (repairable); > 64 KiB → stored truncated
    h = H(db, runs, "overlap", [Respond(big), Respond(build=rich_answer)])
    out = h.submit()
    h.work()
    m1 = one(db, "SELECT * FROM analyst_messages WHERE session_id=:i AND attempt=1", i=out["analyst_session_id"])
    assert m1["raw_output_truncated"] is True and len(m1["raw_output"].encode()) == 64 * 1024
    assert (
        m1["output_sha256"] == hashlib.sha256(big.encode()).hexdigest() != hashlib.sha256(m1["raw_output"].encode()).hexdigest()
    )
    assert m1["validation"]["failures"][0]["code"] == "output_too_large"
    assert one(db, "SELECT status FROM analyst_sessions WHERE id=:i", i=out["analyst_session_id"])["status"] == "completed"


# --- worker integrity (S6-9) ----------------------------------------------------------------------------------------


def test_request_key_mismatch_fails_closed_with_zero_calls(db, runs):
    h = H(db, runs, "overlap", [Respond(build=rich_answer)], model_config={**MC, "thinking_level": "high"})
    out = h.submit()
    h.work()
    s = one(db, "SELECT status, error FROM analyst_sessions WHERE id=:i", i=out["analyst_session_id"])
    assert (s["status"], s["error"]["code"], h.provider.calls) == ("failed", "internal_error", 0)
    assert one(db, "SELECT status FROM jobs WHERE id=:j", j=out["job_id"])["status"] == "failed"
    assert q(db, "SELECT 1 FROM analyst_messages") == []


def test_tampered_stored_identity_fails_closed_with_zero_calls(db, runs):
    h = H(db, runs, "overlap", [Respond(build=rich_answer)])
    out = h.submit()
    with db.begin() as conn:
        conn.execute(text("ALTER TABLE analyst_sessions DISABLE TRIGGER analyst_sessions_guard"))
        conn.execute(text("UPDATE analyst_sessions SET model_id = 'tampered' WHERE id = :i"), {"i": out["analyst_session_id"]})
        conn.execute(text("ALTER TABLE analyst_sessions ENABLE TRIGGER analyst_sessions_guard"))
    h.work()
    s = one(db, "SELECT status, error FROM analyst_sessions WHERE id=:i", i=out["analyst_session_id"])
    assert (s["status"], s["error"]["code"], h.provider.calls) == ("failed", "internal_error", 0)


def test_missing_provider_fails_closed(db, runs):
    h = H(db, runs, "overlap", [])
    out = h.submit()
    job = queue.claim(db, "bare-worker")
    assert job is not None
    run_job(db, job)  # production deps: no analyst provider before Stage 8
    s = one(db, "SELECT status, error FROM analyst_sessions WHERE id=:i", i=out["analyst_session_id"])
    assert (s["status"], s["error"]["code"]) == ("failed", "internal_error")


# --- atomic terminal transaction and immutability -------------------------------------------------------------------


def test_terminal_transaction_is_atomic(db, runs, monkeypatch):
    h = H(db, runs, "overlap", [Respond(build=rich_answer)])
    out = h.submit()
    real = ap._write_assessment

    def explode(conn, session_id, answer_sha256, a):
        real(conn, session_id, answer_sha256, a)  # assessment and claims written, then the transaction fails
        raise RuntimeError("injected failure inside the terminal transaction")

    monkeypatch.setattr(ap, "_write_assessment", explode)
    h.work()
    s = one(db, "SELECT status, error FROM analyst_sessions WHERE id=:i", i=out["analyst_session_id"])
    assert (s["status"], s["error"]["code"]) == ("failed", "internal_error")  # the wrapper's own terminal write
    assert (
        q(db, "SELECT 1 FROM analyst_assessments") == []
        and q(db, "SELECT 1 FROM claims") == []
        and q(db, "SELECT 1 FROM claim_evidence") == []
    )
    assert one(db, "SELECT status FROM jobs WHERE id=:j", j=out["job_id"])["status"] == "failed"


def test_audit_rows_are_immutable_and_lifecycle_is_forward_only(db, runs):
    h = H(db, runs, "overlap", [Respond(build=rich_answer)])
    out = h.submit()
    h.work()
    sid = out["analyst_session_id"]
    for sql in (
        "UPDATE analyst_messages SET tokens_in = 1",
        "UPDATE analyst_assessments SET renderer_version = 'x'",
        "UPDATE claims SET rendered_text = 'x'",
        "DELETE FROM claim_evidence",
        f"UPDATE analyst_sessions SET status = 'queued' WHERE id = '{sid}'",
        f"UPDATE analyst_sessions SET error = '{{\"code\":\"internal_error\"}}'::jsonb WHERE id = '{sid}'",
        f"DELETE FROM analyst_sessions WHERE id = '{sid}'",
    ):
        with pytest.raises(DBAPIError), db.begin() as conn:
            conn.execute(text(sql))
    with pytest.raises(AetherError):
        h.store.finish(sid, "failed", error={"code": "internal_error", "message": "second terminal write"})


def test_minimal_answer_completes_for_a_run_without_comparison(db, runs):
    h = H(db, runs, "insufficient_coverage", [Respond(build=minimal_valid_answer)])
    out = h.submit()
    h.work()
    assert one(db, "SELECT status FROM analyst_sessions WHERE id=:i", i=out["analyst_session_id"])["status"] == "completed"
