"""Phase 3 Stage 8: provider-neutral configuration, capability gate and the ``provider.gemini.v1`` adapter.

Offline only. The real adapter and the real ``google-genai`` 3.6.1 client run against a recording ``httpx``
transport (CG2 request audit, CG8 failure mapping); no request leaves the process and no key is real.
"""

from __future__ import annotations

import ast
import email.utils
import json
import logging
import time
import tomllib
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from aether.analyst import canonical, prompt
from aether.analyst import config as cfgmod
from aether.analyst.disclosure import DISCLOSURE_VERSION, DISCLOSURES, disclosure_for
from aether.analyst.orchestrator import AnalystOrchestrator
from aether.analyst.provider import (
    PROVIDER_TIERS,
    REQUIRED_CAPABILITIES,
    CapabilityError,
    ProviderCapabilities,
    ProviderError,
    ProviderRequest,
    capability_gaps,
    require_capabilities,
)
from aether.analyst.providers import gemini as gm
from aether.analyst.providers.fake import FAKE_CAPABILITIES, FakeClock, FakeProvider, minimal_valid_answer
from aether.analyst.schema import response_json_schema
from aether.analyst.versions import ANALYST_V2_SCHEMA_SHA256
from tests.analyst_memory_store import InMemorySessionStore
from tests.analyst_validator_fixtures import packet, valid_answer

API_ROOT = Path(__file__).resolve().parents[2]
KEY = "TEST-ONLY-NOT-A-REAL-KEY-7f3a"  # a placeholder; no real key is ever used in tests
MODEL = "gemini-3.8-flash"
MC = gm.gemini_model_config(thinking_level="low", max_output_tokens=8192)
ENDPOINT = "https://generativelanguage.googleapis.com/v1/interactions"

FROZEN_GEMINI_FREE = (
    "When you request an AI interpretation, Aether sends this run's evidence packet — its deterministic measurements, "
    "facts and limitations, without geometry, names or imagery — to Google's Gemini API on its free tier. Under "
    "Google's terms for that tier, Google may use the content sent and the responses to provide, improve and develop "
    "its products and machine-learning technologies, and human reviewers may read them; Google asks that no sensitive, "
    "confidential or personal information be sent. Use it only for evidence you are content to share on those terms, "
    "such as public demonstration areas. The analyst only interprets Aether's evidence: it performs no measurements, "
    "and every number shown is inserted by Aether from cited evidence. Its output is accepted only if it passes "
    "Aether's validator and is rendered by Aether's fixed templates. Use is subject to the Gemini API terms. Do not "
    "treat the AI interpretation as a new measurement."
)


# --- recording transport -------------------------------------------------------------------------------------------


def interaction(text: str | None = '{"a": 1}', status: str = "completed", **extra: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"id": "int-1", "status": status, "model": MODEL, **extra}
    if text is not None:
        body["steps"] = [{"type": "model_output", "content": [{"type": "text", "text": text}]}]
    body.setdefault("usage", {"total_input_tokens": 120, "total_output_tokens": 30, "total_thought_tokens": 12})
    return body


class Recorder:
    """An httpx transport that records every request and answers from a script (one entry per request)."""

    def __init__(self, *script: Callable[[httpx.Request], httpx.Response] | httpx.Response | Exception) -> None:
        self.script = list(script)
        self.requests: list[httpx.Request] = []

    def handle(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        if len(self.requests) > len(self.script):
            raise AssertionError(f"unexpected extra HTTP request #{len(self.requests)}")
        step = self.script[len(self.requests) - 1]
        if isinstance(step, Exception):
            raise step
        return step(req) if callable(step) else step

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handle))

    @property
    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests]


def ok(body: dict[str, Any], **headers: str) -> httpx.Response:
    return httpx.Response(200, json=body, headers=headers)


def status(code: int, **headers: str) -> httpx.Response:
    return httpx.Response(code, json={"error": {"code": code, "message": "scripted", "status": "X"}}, headers=headers)


def provider(rec: Recorder, *, clock: Callable[[], float] = time.monotonic) -> gm.GeminiProvider:
    return gm.GeminiProvider(api_key=KEY, model_id=MODEL, provider_tier="free", http_client=rec.client(), clock=clock)


def request(pkt: Any = None, *, mc: dict[str, Any] | None = None, timeout_s: float = 40.0) -> ProviderRequest:
    pkt = pkt if pkt is not None else packet("completed")
    return ProviderRequest(prompt.system_instruction(), prompt.user_content(pkt), response_json_schema(), mc or MC, timeout_s)


# --- CG1 environment / dependency pin -----------------------------------------------------------------------------


def test_sdk_is_pinned_exactly_and_installed():
    pyproject = tomllib.loads((API_ROOT / "pyproject.toml").read_text())
    assert "google-genai==3.6.1" in pyproject["project"]["dependencies"]
    lock = tomllib.loads((API_ROOT / "uv.lock").read_text())
    assert [p["version"] for p in lock["package"] if p["name"] == "google-genai"] == ["3.6.1"]
    assert cfgmod.installed_sdk_version() == gm.GEMINI_SDK_VERSION == "3.6.1"
    assert (gm.GEMINI_API_VERSION, gm.GEMINI_API_SURFACE, gm.GEMINI_ADAPTER_VERSION) == (
        "v1",
        "interactions.v1",
        "provider.gemini.v1",
    )


def test_only_the_gemini_adapter_imports_the_sdk():
    offenders = []
    for path in (API_ROOT / "src" / "aether").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = (
                [a.name for a in node.names]
                if isinstance(node, ast.Import)
                else [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else []
            )
            if any(n == "google" or n.startswith("google.") for n in names):
                offenders.append(path.relative_to(API_ROOT).as_posix())
    assert sorted(set(offenders)) == ["src/aether/analyst/providers/gemini.py"]


def test_adapter_does_not_import_httpx_so_production_uses_the_sdk_transport():
    tree = ast.parse((API_ROOT / "src/aether/analyst/providers/gemini.py").read_text())
    imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not any(m == "httpx" or m.startswith("httpx.") for m in imported)


# --- CG2 request audit --------------------------------------------------------------------------------------------


def test_request_is_exactly_one_post_with_the_frozen_body(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "ENV-KEY-MUST-NOT-BE-USED")
    monkeypatch.setenv("GOOGLE_API_KEY", "ENV-KEY-MUST-NOT-BE-USED-2")
    rec = Recorder(ok(interaction()))
    req = request()
    provider(rec).generate(req)
    assert len(rec.requests) == 1
    http = rec.requests[0]
    assert (http.method, str(http.url)) == ("POST", ENDPOINT)
    assert http.headers["x-goog-api-key"] == KEY  # explicit key only; SDK environment discovery is never used
    assert "authorization" not in http.headers
    body = rec.bodies[0]
    assert set(body) == {"model", "input", "system_instruction", "response_format", "generation_config", "store"}
    assert body["model"] == MODEL and body["store"] is False
    assert body["input"] == req.user_json and body["system_instruction"] == req.system_instruction
    assert body["generation_config"] == {"max_output_tokens": 8192, "thinking_level": "low"}
    fmt = body["response_format"]
    assert set(fmt) == {"type", "mime_type", "schema"} and (fmt["type"], fmt["mime_type"]) == ("text", "application/json")
    sent_schema_sha = __import__("hashlib").sha256(canonical.canonical_bytes(fmt["schema"])).hexdigest()
    assert sent_schema_sha == ANALYST_V2_SCHEMA_SHA256  # the pinned production schema, unmodified
    for forbidden in ("tools", "stream", "background", "previous_interaction_id", "continuation_token", "agent"):
        assert forbidden not in body
    assert http.extensions["timeout"] == {"connect": 40.0, "read": 40.0, "write": 40.0, "pool": 40.0}


def test_timeout_is_the_orchestrator_request_timeout():
    rec = Recorder(ok(interaction()))
    provider(rec).generate(request(timeout_s=12.5))
    assert rec.requests[0].extensions["timeout"]["read"] == 12.5


def test_automatic_continuation_is_disabled_on_every_request(monkeypatch):
    seen: list[dict[str, Any]] = []
    p = provider(Recorder(ok(interaction())))
    real = p._client.interactions.create

    def spy(**kw: Any) -> Any:
        seen.append(kw)
        return real(**kw)

    monkeypatch.setattr(p._client.interactions, "create", spy)
    p.generate(request())
    assert len(seen) == 1 and seen[0]["automatic_continuation"] is False and seen[0]["store"] is False
    assert "tools" not in seen[0] and "stream" not in seen[0] and "background" not in seen[0]


def test_requires_continuation_makes_no_second_request():
    rec = Recorder(ok(interaction('{"partial": ', status="requires_continuation", continuation_token="tok")))
    resp = provider(rec).generate(request())
    assert len(rec.requests) == 1 and resp.finish_state == "max_tokens"


@pytest.mark.parametrize(
    "step",
    [
        status(503),
        status(500),
        status(502),
        status(504),
        status(429),
        status(408),
        status(409),
        httpx.ReadTimeout("t"),
        httpx.ConnectError("c"),
    ],
    ids=["503", "500", "502", "504", "429", "408", "409", "timeout", "connect"],
)
def test_one_generate_is_one_http_request_even_for_sdk_retryable_failures(step):
    rec = Recorder(step)
    with pytest.raises(ProviderError):
        provider(rec).generate(request())
    assert len(rec.requests) == 1  # HttpRetryOptions(attempts=1): the SDK default would make 5


# --- C5 finish-state mapping and response extraction ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("status_", "expected"),
    [
        ("completed", "stop"),
        ("incomplete", "max_tokens"),
        ("requires_continuation", "max_tokens"),
        ("failed", "other"),
        ("in_progress", "other"),
        ("requires_action", "other"),
        ("cancelled", "other"),
        ("budget_exceeded", "other"),
        ("queued", "other"),
        ("idle", "other"),
        ("some_future_status", "other"),
    ],
)
def test_finish_state_mapping(status_, expected):
    resp = provider(Recorder(ok(interaction(status=status_)))).generate(request())
    assert resp.finish_state == expected == gm.finish_state(status_)


def test_gemini_never_reports_blocked():
    statuses = ["completed", "incomplete", "requires_continuation", "failed", "in_progress", "requires_action",
                "cancelled", "budget_exceeded", "queued", "idle", "blocked", "safety", "SAFETY", "", None, 3]  # fmt: skip
    assert "blocked" not in {gm.finish_state(s) for s in statuses}


def test_failed_with_errors_is_other_not_blocked():
    body = interaction(text=None, status="failed", errors=[{"code": "https://example.invalid/safety", "message": "x"}])
    resp = provider(Recorder(ok(body))).generate(request())
    assert resp.finish_state == "other" and resp.raw_text == ""


def test_response_extraction():
    ticks = iter([100.0, 100.25])
    resp = provider(Recorder(ok(interaction('{"x": 2}'))), clock=lambda: next(ticks)).generate(request())
    assert (resp.raw_text, resp.provider_response_id, resp.model_version) == ('{"x": 2}', "int-1", MODEL)
    assert (resp.tokens_in, resp.tokens_out, resp.tokens_thinking, resp.latency_ms) == (120, 30, 12, 250)


def test_thought_steps_are_not_part_of_the_output_text():
    body = interaction(None)
    body["steps"] = [
        {"type": "thought", "content": [{"type": "text", "text": "THINKING"}]},
        {"type": "model_output", "content": [{"type": "text", "text": '{"ok": true}'}]},
    ]
    assert provider(Recorder(ok(body))).generate(request()).raw_text == '{"ok": true}'


def test_missing_output_usage_and_model_are_nulls_not_errors():
    resp = provider(Recorder(ok({"status": "completed"}))).generate(request())
    assert (resp.raw_text, resp.finish_state, resp.model_version, resp.provider_response_id) == ("", "stop", None, None)
    assert (resp.tokens_in, resp.tokens_out, resp.tokens_thinking) == (None, None, None)


# --- CG8 failure mapping (offline, real adapter + SDK) --------------------------------------------------------------


@pytest.mark.parametrize(
    ("step", "kind", "http_status", "retry_after"),
    [
        (status(429, **{"retry-after": "7"}), "rate_limited", 429, 7.0),
        (status(429), "rate_limited", 429, None),
        (status(429, **{"retry-after": "soon"}), "rate_limited", 429, None),
        (status(500), "server_error", 500, None),
        (status(502), "server_error", 502, None),
        (status(503, **{"retry-after": "3"}), "server_error", 503, None),
        (status(504), "server_error", 504, None),
        (status(501), "invalid_request", 501, None),
        (status(408), "timeout", 408, None),
        (status(400), "invalid_request", 400, None),
        (status(404), "invalid_request", 404, None),
        (status(409), "invalid_request", 409, None),
        (status(422), "invalid_request", 422, None),
        (status(401), "auth", 401, None),
        (status(403), "auth", 403, None),
        (httpx.Response(500, content=b"oops"), "server_error", 500, None),
        (httpx.Response(200, content=b"not json", headers={"content-type": "application/json"}), "server_error", 200, None),
        (httpx.Response(200, content=b"", headers={"content-type": "application/json"}), "server_error", 200, None),
        (httpx.Response(200, content=b"<html>", headers={"content-type": "text/html"}), "server_error", 200, None),
        (httpx.ReadTimeout("t"), "timeout", None, None),
        (httpx.ConnectTimeout("t"), "timeout", None, None),
        (httpx.WriteTimeout("t"), "timeout", None, None),
        (httpx.ConnectError("c"), "network", None, None),
        (httpx.RemoteProtocolError("p"), "network", None, None),
        (httpx.ReadError("r"), "network", None, None),
    ],
)
def test_failure_mapping(step, kind, http_status, retry_after):
    rec = Recorder(step)
    with pytest.raises(ProviderError) as ei:
        provider(rec).generate(request())
    e = ei.value
    assert (e.kind, e.http_status, e.retry_after_s) == (kind, http_status, retry_after) and len(rec.requests) == 1
    assert e.__cause__ is None and e.__suppress_context__  # SDK messages never travel with the error


def test_retry_after_http_date():
    when = email.utils.formatdate(time.time() + 30, usegmt=True)
    assert 25 <= (gm.retry_after_seconds(when) or 0) <= 31
    assert gm.retry_after_seconds(email.utils.formatdate(time.time() - 30, usegmt=True)) == 0.0
    assert gm.retry_after_seconds("nan") is None and gm.retry_after_seconds(None) is None


def test_empty_output_on_completed_is_a_response_for_the_validator():
    resp = provider(Recorder(ok(interaction(text=None)))).generate(request())
    assert (resp.raw_text, resp.finish_state) == ("", "stop")  # becomes S2 malformed_json (repairable) downstream


def test_invalid_model_config_fails_before_any_request():
    rec = Recorder()
    bads = [
        {**MC, "temperature": 0},
        {**MC, "api_surface": "generate_content"},
        {**MC, "thinking_level": "minimal"},
        {**MC, "max_output_tokens": 0},
        {**MC, "max_output_tokens": 70_000},
        {**MC, "max_output_tokens": True},
    ]
    for bad in bads:
        with pytest.raises(ValueError):
            provider(rec).generate(request(mc=bad))
    assert rec.requests == []


def test_constructor_requires_explicit_key_model_and_implemented_tier():
    for kw in ({"api_key": ""}, {"api_key": "  "}, {"model_id": ""}, {"provider_tier": "paid"},
               {"provider_tier": "not_applicable"}, {"provider_tier": "unpaid"}):  # fmt: skip
        with pytest.raises(ValueError) as ei:
            gm.GeminiProvider(**{"api_key": KEY, "model_id": MODEL, "provider_tier": "free", **kw})
        assert KEY not in str(ei.value)


# --- secrets ------------------------------------------------------------------------------------------------------


def test_key_never_appears_in_repr_errors_logs_or_identity(caplog):
    caplog.set_level(logging.DEBUG)
    p = provider(Recorder(ok(interaction()), status(401), httpx.ConnectError("c")))
    assert KEY not in repr(p) and KEY not in str(vars(p).get("model_id")) and "_api_key" not in vars(p)
    p.generate(request())
    for _ in range(2):
        with pytest.raises(ProviderError) as ei:
            p.generate(request())
        assert KEY not in str(ei.value) and KEY not in repr(ei.value.args)
    assert KEY not in caplog.text
    orch = AnalystOrchestrator(p, InMemorySessionStore(), model_config=MC)
    ident = orch.identity(packet("completed"))
    assert KEY not in json.dumps(ident.canonical()) and ident.provider_tier == "free"


# --- end-to-end through the real orchestrator (offline) --------------------------------------------------------------


def _answer_for(req: httpx.Request) -> httpx.Response:
    body = json.loads(req.content)
    fake_req = ProviderRequest(body["system_instruction"], body["input"], {}, MC, 40.0)
    return ok(interaction(minimal_valid_answer(fake_req)))


def test_orchestrator_completes_through_the_gemini_adapter():
    clock = FakeClock()
    rec = Recorder(_answer_for)
    orch = AnalystOrchestrator(provider(rec, clock=clock), InMemorySessionStore(), model_config=MC, clock=clock,
                               sleep=clock.sleep, jitter=lambda: 1.0)  # fmt: skip
    session, _ = orch.submit(packet("completed"))
    s = orch.execute(session.id, job_deadline=clock.now + 120)
    assert s.status == "completed" and len(rec.requests) == 1
    assert s.attempts[0].model_version == MODEL and s.attempts[0].finish_state == "stop"
    assert s.identity.provider == "gemini" and s.identity.provider_tier == "free"


def test_retries_happen_only_in_the_orchestrator():
    clock = FakeClock()
    rec = Recorder(status(503), status(429, **{"retry-after": "2"}), _answer_for)
    orch = AnalystOrchestrator(provider(rec, clock=clock), InMemorySessionStore(), model_config=MC, clock=clock,
                               sleep=clock.sleep, jitter=lambda: 1.0)  # fmt: skip
    session, _ = orch.submit(packet("completed"))
    s = orch.execute(session.id, job_deadline=clock.now + 120)
    assert s.status == "completed" and len(rec.requests) == 3 and s.attempts[0].transport_retries == 2


def test_non_retryable_failure_is_one_request_and_a_failed_session():
    clock = FakeClock()
    rec = Recorder(status(400))
    orch = AnalystOrchestrator(provider(rec, clock=clock), InMemorySessionStore(), model_config=MC, clock=clock,
                               sleep=clock.sleep, jitter=lambda: 1.0)  # fmt: skip
    session, _ = orch.submit(packet("completed"))
    s = orch.execute(session.id, job_deadline=clock.now + 120)
    assert s.status == "failed" and len(rec.requests) == 1


def test_truncated_output_is_never_accepted_as_an_answer():
    clock = FakeClock()
    full = json.dumps(valid_answer("completed"))
    rec = Recorder(ok(interaction(full, status="incomplete")), ok(interaction(full, status="incomplete")))
    orch = AnalystOrchestrator(provider(rec, clock=clock), InMemorySessionStore(), model_config=MC, clock=clock,
                               sleep=clock.sleep, jitter=lambda: 1.0)  # fmt: skip
    session, _ = orch.submit(packet("completed"))
    s = orch.execute(session.id, job_deadline=clock.now + 120)
    assert s.status == "invalid_output" and len(rec.requests) == 2  # repaired once, never parsed as an answer
    assert s.attempts[0].validation["failures"][0]["code"] == "provider_truncated_output"


# --- C6 capability gate -------------------------------------------------------------------------------------------


def test_capability_record_is_exactly_the_frozen_set():
    assert REQUIRED_CAPABILITIES == (
        "structured_output_json_schema",
        "system_instruction",
        "single_request",
        "continuation_disable",
        "max_output_tokens",
    )
    assert capability_gaps(provider(Recorder())) == () == capability_gaps(FakeProvider([]))
    assert gm.GEMINI_CAPABILITIES == FAKE_CAPABILITIES == ProviderCapabilities(*(True,) * 5)


@pytest.mark.parametrize("missing", REQUIRED_CAPABILITIES)
def test_any_missing_capability_fails_closed(missing):
    caps = ProviderCapabilities(**{n: n != missing for n in REQUIRED_CAPABILITIES})
    weak = FakeProvider([], capabilities=caps)
    assert capability_gaps(weak) == (missing,)
    with pytest.raises(CapabilityError) as ei:
        require_capabilities(weak)
    assert ei.value.missing == (missing,)


def test_provider_without_a_capability_record_has_every_gap():
    assert capability_gaps(SimpleNamespace(provider="x")) == REQUIRED_CAPABILITIES
    assert capability_gaps(SimpleNamespace(capabilities={"single_request": True})) == REQUIRED_CAPABILITIES


# --- C4 disclosures -----------------------------------------------------------------------------------------------


def test_disclosures_are_keyed_by_provider_and_tier():
    assert DISCLOSURE_VERSION == "analyst.disclosure.v1"
    assert set(DISCLOSURES) == {("fake", "not_applicable"), ("gemini", "free")}
    assert disclosure_for("gemini", "free") == FROZEN_GEMINI_FREE
    assert "offline test provider" in (disclosure_for("fake", "not_applicable") or "")
    for pair in (("gemini", "paid"), ("gemini", "not_applicable"), ("fake", "free"), ("openai", "free"), ("gemini", "unpaid")):
        assert disclosure_for(*pair) is None


def test_gemini_free_disclosure_makes_no_retention_or_no_training_claim():
    t = FROZEN_GEMINI_FREE.lower()
    for absent in ("day", "retain", "retention", "not used to", "does not use", "deleted"):
        assert absent not in t
    assert "improve and develop" in t and "human reviewers" in t and "public demonstration areas" in t


# --- configuration (C1, C3, §9.3, §9.6) ------------------------------------------------------------------------------


def settings(**kw: Any) -> SimpleNamespace:
    from pydantic import SecretStr

    base: dict[str, Any] = {
        "llm_provider": "gemini",
        "llm_tier": "free",
        "llm_model": MODEL,
        "llm_thinking_level": "low",
        "llm_max_output_tokens": 8192,
        "llm_allow_preview": False,
        "llm_api_key": SecretStr(KEY),
    }
    base.update(kw)
    return SimpleNamespace(**base)


def _conformed() -> frozenset[cfgmod.ConformanceTuple]:
    p = provider(Recorder())
    return frozenset({cfgmod.conformance_tuple(p, MC, "3.6.1")})


@pytest.mark.parametrize("value", ["none", "", " None ", None])
def test_no_provider_configured_means_unavailable(value):
    assert cfgmod.build_analyst_provider(settings(llm_provider=value)) is None


@pytest.mark.parametrize(
    ("kw", "code"),
    [
        ({"llm_provider": "fake"}, "provider_not_selectable"),
        ({"llm_provider": "openai"}, "provider_unknown"),
        ({"llm_tier": None}, "provider_tier_required"),
        ({"llm_tier": "  "}, "provider_tier_required"),
        ({"llm_tier": "unpaid"}, "provider_tier_invalid"),
        ({"llm_tier": "llm"}, "provider_tier_invalid"),
        ({"llm_tier": "paid"}, "provider_tier_not_implemented"),
        ({"llm_tier": "not_applicable"}, "provider_tier_not_implemented"),
        ({"llm_model": ""}, "model_required"),
        ({"llm_model": "gemini-flash-latest"}, "model_not_stable"),
        ({"llm_model": "gemini-3.9-flash-preview"}, "model_not_stable"),
        ({"llm_model": "gemini-exp-1"}, "model_not_stable"),
        ({"llm_thinking_level": "minimal"}, "model_config_invalid"),
        ({"llm_max_output_tokens": 0}, "model_config_invalid"),
        ({"llm_max_output_tokens": 100_000}, "model_config_invalid"),
        ({"llm_api_key": None}, "api_key_required"),
        ({"llm_api_key": __import__("pydantic").SecretStr("")}, "api_key_required"),
    ],
)
def test_invalid_configuration_fails_fast_without_leaking_the_key(kw, code):
    with pytest.raises(cfgmod.AnalystConfigError) as ei:
        cfgmod.build_analyst_provider(settings(**kw), conformed=_conformed())
    assert ei.value.code == code and KEY not in str(ei.value)


def test_tier_is_normalised_from_the_external_variable():
    built = cfgmod.build_analyst_provider(settings(llm_tier=" FREE "), conformed=_conformed(), http_client=Recorder().client())
    assert built is not None and built[0].provider_tier == "free" and built[1] == MC
    assert cfgmod.normalise_tier(" Paid ") == "paid" and cfgmod.normalise_tier(None) is None
    assert {cfgmod.normalise_tier(t) for t in PROVIDER_TIERS} == PROVIDER_TIERS


def test_unconformed_tuple_is_not_selectable():
    assert not cfgmod.GEMINI_CONFORMED_TUPLES  # CG3–CG7 have not run: no live credentials
    with pytest.raises(cfgmod.AnalystConfigError) as ei:
        cfgmod.build_analyst_provider(settings())
    assert ei.value.code == "provider_not_conformed"
    with pytest.raises(cfgmod.AnalystConfigError):  # any tuple element change needs a new gate run
        cfgmod.build_analyst_provider(settings(llm_thinking_level="high"), conformed=_conformed())


def test_sdk_version_mismatch_fails_fast(monkeypatch):
    monkeypatch.setattr(cfgmod, "installed_sdk_version", lambda: "3.7.0")
    with pytest.raises(cfgmod.AnalystConfigError) as ei:
        cfgmod.build_analyst_provider(settings(), conformed=_conformed())
    assert ei.value.code == "sdk_version_mismatch"


def test_settings_read_the_provider_neutral_variables(monkeypatch):
    from aether.settings import Settings

    for k, v in {"AETHER_LLM_PROVIDER": "gemini", "AETHER_LLM_TIER": "free", "AETHER_LLM_MODEL": MODEL,
                 "AETHER_LLM_API_KEY": KEY}.items():  # fmt: skip
        monkeypatch.setenv(k, v)
    s = Settings(_env_file=None)
    assert (s.llm_provider, s.llm_tier, s.llm_model, s.llm_thinking_level, s.llm_max_output_tokens) == (
        "gemini",
        "free",
        MODEL,
        "low",
        8192,
    )
    assert s.llm_api_key is not None and s.llm_api_key.get_secret_value() == KEY
    assert KEY not in repr(s) and KEY not in str(s.model_dump())


def test_conformance_tuple_covers_every_element():
    p = provider(Recorder())
    t = cfgmod.conformance_tuple(p, MC, "3.6.1")
    assert t == cfgmod.ConformanceTuple(
        "3.6.1", MODEL, "interactions.v1", ANALYST_V2_SCHEMA_SHA256, "provider.gemini.v1", canonical.canonical_bytes(MC).decode()
    )
