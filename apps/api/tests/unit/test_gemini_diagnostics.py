"""Offline tests of the test-harness-only Gemini error diagnostic (tests/gemini_diagnostics.py).

The real adapter and real ``google-genai`` client run against a mock ``httpx`` transport. Responses deliberately echo
the placeholder key, a packet string and a project number to prove none of it is recorded.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from aether.analyst.provider import ProviderError
from tests.analyst_validator_fixtures import packet
from tests.gemini_diagnostics import classify, provider_error_diagnostic, redact
from tests.unit.test_analyst_gemini import KEY, MODEL, Recorder, provider, request

PACKET_MARKER = packet("completed").packet_sha256  # appears in every request body


def _error(code: int, status: str, message: str, details: list[dict[str, Any]] | None = None, **headers: str):
    body = {"error": {"code": code, "status": status, "message": message, "details": details or []}}
    return httpx.Response(code, json=body, headers=headers)


def _diag(resp: httpx.Response) -> tuple[dict[str, Any], Recorder]:
    rec = Recorder(resp)
    with pytest.raises(ProviderError) as exc:
        provider(rec).generate(request())
    d = provider_error_diagnostic(exc.value, model_id=MODEL, provider="gemini", provider_tier="free", secrets=[KEY])
    return d, rec


def _assert_clean(d: dict[str, Any]) -> None:
    text = json.dumps(d)
    assert KEY not in text and PACKET_MARKER not in text
    # Secret values and request content never appear (a header *name* quoted by an error message is not secret).
    for banned in ("authorization", "AIza", "system_instruction", "evidence_id", "projects/12345"):
        assert banned.lower() not in text.lower(), banned


def test_503_overloaded_is_captured_and_classified_without_secrets():
    d, rec = _diag(_error(503, "UNAVAILABLE", f"The model is overloaded. Please try again later. key={KEY}"))
    assert len(rec.requests) == 1  # one request, as in production
    assert d["provider_error"] == {"kind": "server_error", "http_status": 503, "retry_after_s": None}
    assert (d["http_status"], d["google_error"]["status"], d["google_error"]["code"]) == (503, "UNAVAILABLE", 503)
    assert d["google_error"]["message"].startswith("The model is overloaded.")
    assert d["classification_hint"] == "temporary_service_or_model_unavailability"
    assert (d["provider"], d["provider_tier"], d["model_id"]) == ("gemini", "free", MODEL)
    _assert_clean(d)


def test_429_quota_details_and_retry_after_are_captured():
    details = [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
         "violations": [{"quotaMetric": "generativelanguage.googleapis.com/generate_requests_per_model",
                         "quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "quotaValue": "5"}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "41s"},
        {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "RATE_LIMIT_EXCEEDED", "domain": "googleapis.com",
         "metadata": {"consumer": "projects/1234567890", "quota_limit": "PerMinute", "model": MODEL}},
    ]  # fmt: skip
    d, _ = _diag(_error(429, "RESOURCE_EXHAUSTED", "Quota exceeded for metric", details, **{"Retry-After": "41"}))
    assert d["retry_after_header"] == "41" and d["provider_error"]["retry_after_s"] == 41.0
    qf, ri, ei = d["google_error"]["details"]
    assert qf["violations"][0]["quotaId"].endswith("FreeTier") and ri["retryDelay"] == "41s"
    assert ei["reason"] == "RATE_LIMIT_EXCEEDED" and "consumer" not in ei["metadata"] and ei["metadata"]["model"] == MODEL
    assert d["classification_hint"] == "quota_or_rate_limited"
    _assert_clean(d)


@pytest.mark.parametrize(
    ("code", "status", "message", "reason", "hint"),
    [
        (404, "NOT_FOUND", "models/gemini-3.8-flash is not found for API version v1", None, "model_unavailable_for_key_or_api"),
        (
            400,
            "INVALID_ARGUMENT",
            "API key not valid. Please pass a valid API key.",
            "API_KEY_INVALID",
            "key_or_account_configuration",
        ),
        (403, "PERMISSION_DENIED", "Permission denied", None, "key_or_account_configuration"),
        (400, "FAILED_PRECONDITION", "User location is not supported for the API use.", None, "account_or_region_precondition"),
        (500, "INTERNAL", "Internal error", None, "other_provider_condition"),
    ],
)
def test_other_documented_conditions_are_classified(code, status, message, reason, hint):
    details = [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": reason}] if reason else None
    d, _ = _diag(_error(code, status, message, details))
    assert d["http_status"] == code and d["classification_hint"] == hint
    _assert_clean(d)


def test_request_body_and_headers_are_never_read_even_if_echoed():
    echoed = f"bad request body {PACKET_MARKER} with header x-goog-api-key: {KEY} for projects/12345"
    d, rec = _diag(_error(400, "INVALID_ARGUMENT", echoed))
    assert rec.requests[0].headers.get("x-goog-api-key") == KEY  # the request did carry the key …
    _assert_clean(d)  # … but nothing of it was recorded (the packet hash is a 64-char token and is redacted)


def test_non_json_error_body_records_status_only():
    d, _ = _diag(httpx.Response(503, text=f"<html>Service Unavailable {KEY}</html>"))
    assert d["http_status"] == 503 and d["google_error"] is None
    assert d["classification_hint"] == "temporary_service_or_model_unavailability"
    _assert_clean(d)


def test_redaction_rules():
    synthetic_key_shape = "AIza" + "X" * 30  # built at runtime: exercises the key-shape rule; not a credential
    s = redact(synthetic_key_shape + " key=abc&x=1 Bearer tok.en projects/987 " + "a" * 64, ["s3cr3t"])
    assert "AIza" not in s and "key=<redacted>" in s and "Bearer <redacted>" in s and "projects/<redacted>" in s
    assert "a" * 40 in s  # a long token without digits is readable text, kept
    assert "<redacted:token>" in redact("x" + "0a" * 20) and redact("s3cr3t here", ["s3cr3t"]) == "<redacted:secret> here"
    assert len(redact("x " * 600)) <= 501


def test_classify_prefers_quota_over_unavailable_and_defaults_to_other():
    assert classify(429, "RESOURCE_EXHAUSTED", "", []) == "quota_or_rate_limited"
    assert classify(None, None, None, []) == "other_provider_condition"
