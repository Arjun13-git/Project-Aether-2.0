"""Test-harness-only diagnostics for a Gemini provider error (Stage 8 live-gate support; never product code).

The production adapter maps SDK errors to :class:`~aether.analyst.provider.ProviderError` ``from None``; Python keeps
the original SDK exception on ``__context__``. :func:`provider_error_diagnostic` reads only whitelisted, documented
fields from it:

- the HTTP status;
- Google's error JSON ``error.code`` / ``error.status`` / ``error.message``;
- typed ``details`` (ErrorInfo reason/domain/whitelisted metadata, QuotaFailure metric/id, RetryInfo delay,
  LocalizedMessage text);
- the ``Retry-After`` header.

It never reads ``exc.request`` (which carries the credential header and the request body), never stringifies the
exception or the response, and passes every recorded string through :func:`redact`. The adapter's public error
semantics are untouched.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from typing import Any

from aether.analyst.provider import ProviderError

MAX_TEXT = 500
_METADATA_KEYS = frozenset(
    {"service", "method", "model", "location", "quota_metric", "quota_id", "quota_limit", "quota_limit_value", "quota_unit"}
)
_KEY_LIKE = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")
_KEY_PARAM = re.compile(r"(?i)((?:api[_-]?)?key=)[^&\s\"']+")
_BEARER = re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]+")
_PROJECT = re.compile(r"projects/\d+")
# High-entropy tokens (≥ 32 chars mixing letters and digits: keys, hashes); readable IDs such as quota IDs are kept.
_LONG_TOKEN = re.compile(r"(?<![A-Za-z0-9_\-])(?=[A-Za-z0-9_\-]*\d)(?=[A-Za-z0-9_\-]*[A-Za-z])[A-Za-z0-9_\-]{32,}")


def redact(text: str, secrets: Iterable[str] = ()) -> str:
    """Remove exact secrets, API-key-like strings, key parameters, bearer tokens, project numbers, long tokens."""
    out = text
    for s in secrets:
        if s:
            out = out.replace(s, "<redacted:secret>")
    out = _KEY_LIKE.sub("<redacted:key>", out)
    out = _KEY_PARAM.sub(r"\1<redacted>", out)
    out = _BEARER.sub("Bearer <redacted>", out)
    out = _PROJECT.sub("projects/<redacted>", out)
    out = _LONG_TOKEN.sub("<redacted:token>", out)
    return out[:MAX_TEXT] + ("…" if len(out) > MAX_TEXT else "")


def _s(v: Any, secrets: Iterable[str]) -> str | None:
    return redact(v, secrets) if isinstance(v, str) else None


def _detail(d: Mapping[str, Any], secrets: Iterable[str]) -> dict[str, Any]:
    kind = str(d.get("@type", "")).rsplit(".", 1)[-1] or "unknown"
    out: dict[str, Any] = {"type": kind}
    if kind == "ErrorInfo":
        out["reason"] = _s(d.get("reason"), secrets)
        out["domain"] = _s(d.get("domain"), secrets)
        md = d.get("metadata")
        if isinstance(md, Mapping):
            out["metadata"] = {k: _s(v, secrets) for k, v in sorted(md.items()) if k in _METADATA_KEYS}
    elif kind == "QuotaFailure":
        vs = d.get("violations")
        out["violations"] = [
            {k: _s(v.get(k), secrets) for k in ("quotaMetric", "quotaId", "quotaValue") if isinstance(v.get(k), str)}
            for v in (vs if isinstance(vs, list) else [])
            if isinstance(v, Mapping)
        ]
    elif kind == "RetryInfo":
        out["retryDelay"] = _s(d.get("retryDelay"), secrets)
    elif kind == "LocalizedMessage":
        out["message"] = _s(d.get("message"), secrets)
    return out


def _error_json(body: Any) -> Mapping[str, Any] | None:
    if isinstance(body, list) and len(body) == 1:
        body = body[0]
    if isinstance(body, Mapping):
        err = body.get("error", body)
        return err if isinstance(err, Mapping) else None
    return None


def classify(status: int | None, google_status: str | None, message: str | None, reasons: Iterable[str]) -> str:
    """A hint only (never a conformance decision)."""
    text = (message or "").lower()
    rs = {r for r in reasons if r}
    if status == 429 or google_status == "RESOURCE_EXHAUSTED" or "quota" in text:
        return "quota_or_rate_limited"
    if rs & {"API_KEY_INVALID", "API_KEY_SERVICE_BLOCKED", "SERVICE_DISABLED"} or status in (401, 403):
        return "key_or_account_configuration"
    if google_status == "FAILED_PRECONDITION" or "location" in text or "region" in text:
        return "account_or_region_precondition"
    if status == 404 or google_status == "NOT_FOUND" or "not found" in text or "not supported" in text:
        return "model_unavailable_for_key_or_api"
    if status == 503 or google_status == "UNAVAILABLE" or "overloaded" in text or "high demand" in text:
        return "temporary_service_or_model_unavailability"
    if status == 400:
        return "request_rejected"
    return "other_provider_condition"


def provider_error_diagnostic(
    exc: BaseException, *, model_id: str, provider: str, provider_tier: str, secrets: Iterable[str] = ()
) -> dict[str, Any]:
    secrets = tuple(secrets)
    diag: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "provider": provider,
        "provider_tier": provider_tier,
        "model_id": model_id,
    }
    sdk = exc
    if isinstance(exc, ProviderError):
        diag["provider_error"] = {"kind": exc.kind, "http_status": exc.http_status, "retry_after_s": exc.retry_after_s}
        sdk = exc.__context__ if exc.__context__ is not None else exc
    diag["sdk_error_type"] = type(sdk).__name__
    status = getattr(sdk, "status_code", None)
    diag["http_status"] = status if isinstance(status, int) else None
    response = getattr(sdk, "response", None)
    headers = getattr(response, "headers", None)
    diag["retry_after_header"] = _s(headers.get("retry-after"), secrets) if headers is not None else None
    err = _error_json(getattr(sdk, "body", None))
    reasons: list[str] = []
    if err is not None:
        diag["google_error"] = {
            "code": err.get("code") if isinstance(err.get("code"), int) else None,
            "status": _s(err.get("status"), secrets),
            "message": _s(err.get("message"), secrets),
            "details": [_detail(d, secrets) for d in err.get("details", []) if isinstance(d, Mapping)]
            if isinstance(err.get("details"), list)
            else [],
        }
        reasons = [d.get("reason") or "" for d in diag["google_error"]["details"]]
    else:
        diag["google_error"] = None
    ge = diag["google_error"] or {}
    diag["classification_hint"] = classify(diag["http_status"], ge.get("status"), ge.get("message"), reasons)
    return diag
