"""Phase 3 Stage 5: fake provider + orchestration (C8A §6.3, §9.1–§9.4, §10, §11; protocol §3 F1–F11)."""

from __future__ import annotations

import ast
import copy
import hashlib
import itertools
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from aether.analyst import orchestrator as orch
from aether.analyst import prompt
from aether.analyst.orchestrator import MAX_PROVIDER_REQUESTS, AnalystOrchestrator, versions_in_key
from aether.analyst.providers.fake import FAKE_ADAPTER_VERSION, Fail, FakeClock, FakeProvider, Respond, minimal_valid_answer
from aether.analyst.render import RenderError
from aether.analyst.schema import response_json_schema
from aether.analyst.versions import ANALYST_V2_SCHEMA_SHA256, PROMPT_SHA256
from aether.domain.errors import InvariantViolation
from tests.analyst_memory_store import InMemorySessionStore
from tests.analyst_validator_fixtures import FABRICATED, packet, valid_answer

API_ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG = {"api_surface": "fake", "max_output_tokens": 8192, "thinking_level": "low"}
VALID = json.dumps(valid_answer("completed"))
REPAIRABLE = json.dumps(
    {
        **valid_answer("completed"),
        "unanswered": [
            *valid_answer("completed")["unanswered"],
            {"topic": "events_not_in_packet", "reason_code": "events_truncated"},
        ],
    }
)
_bad = copy.deepcopy(valid_answer("completed"))
_bad["claims"][3]["evidence_ids"] = [FABRICATED]
INTEGRITY = json.dumps(_bad)


class Harness:
    def __init__(self, script: list[Any], *, name: str = "completed", job_window: float = 120.0) -> None:
        self.clock = FakeClock()
        self.provider = FakeProvider(script, clock=self.clock)
        self.store = InMemorySessionStore()
        self.orch = AnalystOrchestrator(
            self.provider, self.store, model_config=MODEL_CONFIG, clock=self.clock, sleep=self.clock.sleep, jitter=lambda: 1.0
        )
        self.packet = packet(name)
        self.claim_time = self.clock.now
        self.job_deadline = self.claim_time + job_window

    def run(self, **kw: Any):
        session, cached = self.orch.submit(self.packet)
        assert not cached
        return self.orch.execute(session.id, job_deadline=self.job_deadline, **kw)


def code(session) -> str | None:
    return None if session.error is None else session.error["code"]


# 1 / 6 / 7 / 8: first pass, repair, failed repair, integrity ----------------------------------------------------


def test_valid_first_attempt_completes_with_one_call():
    h = Harness([Respond(VALID)])
    s = h.run()
    assert (s.status, h.provider.calls, len(s.attempts)) == ("completed", 1, 1)
    assert s.answer_sha256 == hashlib.sha256(VALID.encode()).hexdigest() == s.attempts[0].output_sha256
    assert s.assessment is not None and s.assessment.packet_sha256 == h.packet.packet_sha256
    assert s.attempts[0].validation["passed"] is True and s.attempts[0].transport_retries == 0


def test_repairable_failure_gets_exactly_one_repair_that_succeeds():
    h = Harness([Respond(REPAIRABLE), Respond(VALID)])
    s = h.run()
    assert (s.status, h.provider.calls, [a.attempt for a in s.attempts]) == ("completed", 2, [1, 2])
    repair = json.loads(h.provider.requests[1].user_json)
    assert set(repair) == {"task", "contract", "packet_sha256", "packet", "repair"}
    assert repair["repair"] == {
        "previous_output": REPAIRABLE,
        "errors": [{"code": "truncation_notice_without_truncation", "json_pointer": "/unanswered"}],
    }
    assert h.provider.requests[1].system_instruction == h.provider.requests[0].system_instruction
    assert s.answer_sha256 == hashlib.sha256(VALID.encode()).hexdigest()


def test_failed_repair_is_invalid_output_and_never_a_third_attempt():
    h = Harness([Respond(REPAIRABLE), Respond(REPAIRABLE), Respond(VALID)])
    s = h.run()
    assert (s.status, h.provider.calls, s.assessment) == ("invalid_output", 2, None)


def test_repair_failing_with_integrity_is_invalid_output():
    h = Harness([Respond(REPAIRABLE), Respond(INTEGRITY)])
    s = h.run()
    assert (s.status, h.provider.calls) == ("invalid_output", 2)


@pytest.mark.parametrize(
    ("raw", "finish"),
    [
        (INTEGRITY, "stop"),
        (VALID, "blocked"),
        (json.dumps({**valid_answer("completed"), "packet_sha256": "0" * 64}), "stop"),
        (json.dumps({**valid_answer("completed"), "summary": "x"}), "stop"),
    ],
)
def test_integrity_failures_are_never_repaired(raw, finish):
    h = Harness([Respond(raw, finish_state=finish), Respond(VALID)])
    s = h.run()
    assert (s.status, h.provider.calls) == ("invalid_output", 1)
    assert s.attempts[0].validation["failure_class"] == "integrity"


def test_repairable_provider_finish_states_get_a_repair():
    for finish in ("max_tokens", "other"):
        h = Harness([Respond(VALID, finish_state=finish), Respond(VALID)])
        assert (h.run().status, h.provider.calls) == ("completed", 2)


# 2: cache (D6) ---------------------------------------------------------------------------------------------------


def test_identical_request_reuses_completed_and_invalid_sessions():
    for script, final in (([Respond(VALID)], "completed"), ([Respond(INTEGRITY)], "invalid_output")):
        h = Harness(script)
        first = h.run()
        again, cached = h.orch.submit(h.packet)
        assert cached and again.id == first.id and again.status == final
        assert h.provider.calls == 1


def test_queued_session_is_reused_and_failed_session_is_not():
    h = Harness([Fail("auth"), Respond(VALID)])
    s1, c1 = h.orch.submit(h.packet)
    s2, c2 = h.orch.submit(h.packet)
    assert (c1, c2, s1.id == s2.id) == (False, True, True)
    failed = h.orch.execute(s1.id, job_deadline=h.job_deadline)
    assert (failed.status, code(failed)) == ("failed", "provider_error")
    s3, c3 = h.orch.submit(h.packet)
    assert not c3 and s3.id != s1.id
    assert h.orch.execute(s3.id, job_deadline=h.clock.now + 120).status == "completed"


def test_different_packets_have_different_sessions():
    h = Harness([Respond(VALID)])
    a, _ = h.orch.submit(packet("completed"))
    b, cached = h.orch.submit(packet("truncated"))
    assert not cached and a.id != b.id and a.request_key != b.request_key


# 3 / 4 / 9: infrastructure retries and timeouts (F1–F5) --------------------------------------------------------


def test_f1_transient_5xx_then_valid():
    h = Harness([Fail("server_error", http_status=503), Respond(VALID)])
    s = h.run()
    assert (s.status, h.provider.calls, s.attempts[0].transport_retries, h.clock.sleeps) == ("completed", 2, 1, [1.0])


def test_f2_timeouts_with_full_timeout_elapsed_exhaust_within_the_window():
    h = Harness([Fail("timeout")] * 4)
    s = h.run()
    assert (s.status, code(s), h.provider.calls) == ("failed", "provider_unavailable", 3)
    assert [r.timeout_s for r in h.provider.requests] == [40.0, 40.0, 17.0]
    assert h.clock.now - h.claim_time == pytest.approx(100.0)


def test_f2_instant_failures_stop_at_r_max():
    h = Harness([Fail("network", elapsed_s=0.0)] * 5)
    s = h.run()
    assert (s.status, code(s), h.provider.calls) == ("failed", "provider_unavailable", 4)


def test_timeout_is_a_retryable_transport_failure_not_a_deadline():
    h = Harness([Fail("timeout"), Respond(VALID)])
    s = h.run()
    assert (s.status, h.provider.calls) == ("completed", 2)
    h = Harness([Fail("timeout", elapsed_s=0.0)] * 4)
    s = h.run()
    assert code(s) == "provider_unavailable"


def test_f3_retry_after_above_twenty_seconds_is_not_retried():
    h = Harness([Fail("rate_limited", retry_after_s=30.0, http_status=429), Respond(VALID)])
    s = h.run()
    assert (s.status, code(s), h.provider.calls) == ("failed", "rate_limited", 1)


def test_f4_retry_after_is_honoured():
    h = Harness([Fail("rate_limited", retry_after_s=2.0, http_status=429), Respond(VALID)])
    s = h.run()
    assert (s.status, h.provider.calls, h.clock.sleeps) == ("completed", 2, [2.0])


def test_rate_limit_exhaustion_reports_rate_limited():
    h = Harness([Fail("rate_limited", http_status=429, elapsed_s=0.0)] * 4)
    assert code(h.run()) == "rate_limited"


@pytest.mark.parametrize("kind", ["invalid_request", "auth"])
def test_f5_non_retryable_provider_errors(kind):
    h = Harness([Fail(kind, http_status=400 if kind == "invalid_request" else 401), Respond(VALID)])
    s = h.run()
    assert (s.status, code(s), h.provider.calls) == ("failed", "provider_error", 1)


def test_backoff_doubles_and_is_capped():
    h = Harness([Fail("server_error", elapsed_s=0.0)] * 3 + [Respond(VALID)])
    h.orch.jitter = lambda: 1.5
    s = h.run()
    assert s.status == "completed" and h.clock.sleeps == [1.5, 3.0, 6.0]
    assert orch.BACKOFF_CAP == 8.0


# 12: shared retry budget and the five-request ceiling (F6, F7) ----------------------------------------------------


def test_f6_retries_are_shared_across_attempts():
    h = Harness([Respond(REPAIRABLE)] + [Fail("server_error", elapsed_s=0.0)] * 3 + [Respond(VALID)])
    s = h.run()
    assert (s.status, h.provider.calls) == ("completed", 5)
    assert [a.transport_retries for a in s.attempts] == [0, 3]


def test_f7_five_requests_is_the_maximum():
    h = Harness([Fail("network", elapsed_s=0.0)] * 2 + [Respond(REPAIRABLE)] + [Fail("network", elapsed_s=0.0)] * 3)
    s = h.run()
    assert (s.status, code(s), h.provider.calls) == ("failed", "provider_unavailable", 5)


def test_no_script_can_exceed_five_provider_requests():
    steps = [Fail("server_error", elapsed_s=0.0), Respond(REPAIRABLE), Respond(VALID), Respond(INTEGRITY)]
    for combo in itertools.product(steps, repeat=5):  # five steps always suffice: no session makes a sixth call
        h = Harness(list(combo))
        s = h.run()
        assert h.provider.calls <= MAX_PROVIDER_REQUESTS == 5
        assert s.status in ("completed", "invalid_output", "failed")


# 10 / 11: deadlines (F8, F9) and the cutoff -----------------------------------------------------------------------


def test_f8_repair_that_cannot_start_is_deadline_exceeded():
    h = Harness([Respond(REPAIRABLE, elapsed_s=32.0), Respond(VALID)])
    h.clock.advance(60.0)  # the first call starts at claim + 60 s and returns at claim + 92 s
    s = h.run()
    assert (s.status, code(s), h.provider.calls) == ("failed", "deadline_exceeded", 1)


def test_f9_global_deadline_before_commit_writes_nothing():
    h = Harness([])
    h.clock.advance(60.0)
    raw = VALID

    def slow(_req):
        h.clock.advance(11.0)  # post-call work pushes the clock past D = claim + 110 s
        return raw

    h.provider.script = [Respond(elapsed_s=40.0, build=slow)]
    s = h.run()
    assert (s.status, code(s), s.assessment) == ("failed", "deadline_exceeded", None)
    assert h.provider.calls == 1 and h.clock.now - h.claim_time > 110.0


def test_no_provider_call_starts_after_the_cutoff():
    h = Harness([Respond(VALID)])
    h.clock.advance(90.5)  # W − now = 9.5 s < 10 s
    s = h.run()
    assert (s.status, code(s), h.provider.calls) == ("failed", "deadline_exceeded", 0)


def test_call_timeout_never_exceeds_forty_seconds_or_the_window():
    h = Harness([Fail("timeout", elapsed_s=0.0), Respond(VALID)])
    h.clock.advance(75.0)
    h.run()
    assert all(r.timeout_s <= 40.0 for r in h.provider.requests)
    assert all(h.claim_time + 75.0 + r.timeout_s <= h.claim_time + 100.0 + 1e-9 for r in h.provider.requests)


# F10 / F11 / 13: reclamation and cancellation ---------------------------------------------------------------------


def test_f10_reclaimed_running_session_makes_no_provider_call():
    h = Harness([Respond(VALID)])
    s, _ = h.orch.submit(h.packet)
    assert h.store.claim(s.id)  # first worker claimed it, then was lost
    again = h.orch.execute(s.id, job_deadline=h.job_deadline)
    assert (again.status, code(again), h.provider.calls) == ("failed", "interrupted", 0)


def test_terminal_session_is_not_re_executed():
    h = Harness([Respond(VALID)])
    s = h.run()
    again = h.orch.execute(s.id, job_deadline=h.clock.now + 120)
    assert again.status == "completed" and h.provider.calls == 1


def test_f11_cancellation_before_the_repair():
    h = Harness([Respond(REPAIRABLE), Respond(VALID)])
    state = {"cancel": False}

    def cancelled() -> bool:
        return state["cancel"]

    original = h.provider.generate

    def generate(req):
        resp = original(req)
        state["cancel"] = True  # cancellation arrives while attempt 1 is being validated
        return resp

    h.provider.generate = generate  # type: ignore[method-assign]
    s = h.run(cancelled=cancelled)
    assert (s.status, code(s), h.provider.calls) == ("failed", "cancelled", 1)


# 14 / 15: request key --------------------------------------------------------------------------------------------


def test_request_key_is_deterministic_and_covers_every_input():
    h = Harness([])
    ident = h.orch.identity(h.packet)
    assert ident.request_key == h.orch.identity(h.packet).request_key
    assert (
        ident.versions
        == versions_in_key()
        == {
            "contract": "analyst.v2",
            "packet": "analyst.packet.v2",
            "policy": "analyst.policy.v1",
            "prompt": "analyst.prompt.v1",
            "prompt_sha256": PROMPT_SHA256,
            "vocabulary": "analyst.vocab.v1",
            "validator": "analyst.validator.v2",
        }
    )
    assert (ident.provider, ident.provider_tier, ident.adapter_version, ident.task, ident.generation) == (
        "fake",
        "not_applicable",
        FAKE_ADAPTER_VERSION,
        "run_assessment",
        1,
    )
    variants = [
        replace(ident, packet_sha256="1" * 64),
        replace(ident, analysis_run_id="other"),
        replace(ident, model_id="other-model"),
        replace(ident, model_config={**MODEL_CONFIG, "thinking_level": "high"}),
        replace(ident, adapter_version="provider.fake.v2"),
        replace(ident, provider="gemini"),
        replace(ident, provider_tier="free"),
        replace(ident, provider_tier="paid"),
        replace(ident, generation=2),
        replace(ident, versions={**ident.versions, "validator": "analyst.validator.v3"}),
        replace(ident, versions={**ident.versions, "prompt_sha256": "0" * 64}),
    ]
    keys = {v.request_key for v in variants}
    assert len(keys) == len(variants) and ident.request_key not in keys


def test_response_schema_sha256_is_part_of_the_cache_identity():
    h = Harness([])
    ident = h.orch.identity(h.packet)
    assert ident.response_schema_sha256 == ANALYST_V2_SCHEMA_SHA256
    projected = replace(ident, response_schema_sha256=hashlib.sha256(b"provider projection").hexdigest())
    assert projected.request_key != ident.request_key


def test_request_key_is_identical_across_processes():
    code_ = (
        "from tests.unit.test_analyst_orchestrator import Harness; import sys;"
        "h = Harness([]); sys.stdout.write(h.orch.identity(h.packet).request_key)"
    )
    env = {**os.environ, "PYTHONHASHSEED": "4711", "PYTHONPATH": str(API_ROOT)}
    out = subprocess.run([sys.executable, "-c", code_], cwd=API_ROOT, env=env, capture_output=True, text=True, check=True)
    h = Harness([])
    assert out.stdout == h.orch.identity(h.packet).request_key


# 16: packet integrity ----------------------------------------------------------------------------------------------


def test_tampered_stored_packet_fails_closed_without_a_provider_call():
    h = Harness([Respond(VALID)])
    s, _ = h.orch.submit(h.packet)
    h.store.tamper_packet(s.id, h.packet.canonical_json.replace(b'"run_assessment"', b'"run_assessmenX"'))
    out = h.orch.execute(s.id, job_deadline=h.job_deadline)
    assert (out.status, code(out), h.provider.calls) == ("failed", "internal_error", 0)


def test_submit_refuses_a_packet_whose_bytes_do_not_match_its_hash():
    h = Harness([])
    with pytest.raises(InvariantViolation):
        h.orch.submit(replace(h.packet, packet_sha256="0" * 64))


def test_model_echoing_another_packet_hash_is_integrity_invalid():
    other = json.dumps({**valid_answer("completed"), "packet_sha256": packet("truncated").packet_sha256})
    h = Harness([Respond(other), Respond(VALID)])
    s = h.run()
    assert (s.status, h.provider.calls) == ("invalid_output", 1)
    assert "packet_mismatch" in s.error["message"]


def test_pinned_prompt_and_schema_are_enforced(monkeypatch):
    monkeypatch.setattr(prompt, "system_instruction_sha256", lambda: "0" * 64)
    with pytest.raises(InvariantViolation):
        AnalystOrchestrator(FakeProvider([]), InMemorySessionStore(), model_config=MODEL_CONFIG)


# 17: renderer receives only validated output ------------------------------------------------------------------------


def test_renderer_only_sees_passed_validation_results(monkeypatch):
    seen: list[Any] = []
    real = orch.render

    def spy(p, result):
        seen.append(result)
        return real(p, result)

    monkeypatch.setattr(orch, "render", spy)
    for script in (
        [Respond(INTEGRITY)],
        [Respond(REPAIRABLE), Respond(REPAIRABLE)],
        [Fail("auth")],
        [Respond(REPAIRABLE), Respond(VALID)],
    ):
        Harness(script).run()
    assert len(seen) == 1 and all(r.passed and r.answer is not None for r in seen)


def test_render_error_is_internal_error(monkeypatch):
    def boom(p, result):
        raise RenderError("unsupported state")

    monkeypatch.setattr(orch, "render", boom)
    s = Harness([Respond(VALID)]).run()
    assert (s.status, code(s), s.assessment) == ("failed", "internal_error", None)


# 18 / provider payload: fake provider determinism and the exact request ------------------------------------------


def test_provider_receives_the_exact_contract_request():
    h = Harness([Respond(VALID)])
    h.run()
    (req,) = h.provider.requests
    assert req.system_instruction == prompt.system_instruction()
    assert hashlib.sha256(req.system_instruction.encode()).hexdigest() == PROMPT_SHA256
    assert req.response_json_schema == response_json_schema()
    assert dict(req.model_config) == MODEL_CONFIG and req.timeout_s == 40.0
    doc = json.loads(req.user_json)
    assert set(doc) == {"task", "contract", "packet_sha256", "packet"}
    assert (doc["task"], doc["contract"], doc["packet_sha256"]) == ("run_assessment", "analyst.v2", h.packet.packet_sha256)
    assert h.packet.canonical_json.decode() in req.user_json  # the canonical packet bytes are embedded unchanged
    assert s_attempt_sha(h) == prompt.request_sha256(req.system_instruction, req.user_json, h.orch._schema_bytes)


def s_attempt_sha(h: Harness) -> str:
    (session,) = h.store.sessions.values()
    return session.attempts[0].request_sha256


def test_fake_provider_is_deterministic():
    def run_once():
        h = Harness([Fail("server_error", elapsed_s=0.0), Respond(REPAIRABLE), Respond(VALID)])
        s = h.run()
        return (
            [(r.user_json, r.timeout_s) for r in h.provider.requests],
            [a.__dict__ for a in s.attempts],
            s.assessment.canonical_bytes(),
        )

    assert run_once() == run_once()


@pytest.mark.parametrize("name", ["completed", "truncated", "cap", "inscov", "notver"])
def test_minimal_valid_answer_mode_completes_for_every_packet_shape(name):
    h = Harness([Respond(build=minimal_valid_answer)], name=name)
    s = h.run()
    assert s.status == "completed", s.attempts[0].validation
    assert minimal_valid_answer(h.provider.requests[0]) == minimal_valid_answer(h.provider.requests[0])


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


FORBIDDEN_IMPORTS = {"google", "httpx", "requests", "urllib", "socket", "http", "sqlalchemy", "psycopg", "aiohttp"}


def test_fake_provider_refuses_unscripted_calls_and_never_networks():
    with pytest.raises(AssertionError):
        Harness([]).run()
    assert not imported_modules(API_ROOT / "src/aether/analyst/providers/fake.py") & FORBIDDEN_IMPORTS


def test_orchestration_modules_import_no_provider_sdk_or_db():
    for mod in ("orchestrator.py", "session.py", "prompt.py", "provider.py"):
        assert not imported_modules(API_ROOT / "src/aether/analyst" / mod) & FORBIDDEN_IMPORTS, mod
