"""``provider.gemini.v1`` — the Gemini Interactions API adapter (C8A §9.2, Stage 8 C3, C5, C6).

Gemini is the first implemented provider; nothing here changes packet, schema, validator, renderer, persistence or
API semantics. Transport rules (verified against the installed ``google-genai`` 3.6.1 source, R-4 §5):

- one :meth:`GeminiProvider.generate` call is exactly one ``POST /v1/interactions`` request;
- the client is built with the explicit key (no SDK environment discovery) and ``HttpRetryOptions(attempts=1)``:
  without it the Interactions client retries up to 4 times on 408/409/429/5xx;
- every request passes ``automatic_continuation=False`` and ``store=False``; no tools, streaming or background;
- the per-call ``timeout`` (seconds) is the orchestrator's ``timeout_s``.

The key is held only by the SDK client. It is never logged, stored on this object, returned or put in any request
identity, packet or audit record; error messages from the SDK are not propagated.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Callable, Mapping
from email.utils import parsedate_to_datetime
from typing import Any, Final

from google import genai
from google.genai import _interactions_errors as gerr
from google.genai import types
from google.genai.interactions import Interaction

from aether.analyst.provider import (
    ErrorKind,
    FinishState,
    ProviderCapabilities,
    ProviderError,
    ProviderRequest,
    ProviderResponse,
)

GEMINI_ADAPTER_VERSION: Final = "provider.gemini.v1"
GEMINI_SDK_VERSION: Final = "3.6.1"  # exact pin (C8A §9.5); checked at configuration time (CG1)
GEMINI_API_VERSION: Final = "v1"
GEMINI_API_SURFACE: Final = "interactions.v1"
GEMINI_IMPLEMENTED_TIERS: Final = frozenset({"free"})  # Stage 8 §10: gemini+paid is not implemented
THINKING_LEVELS: Final = frozenset({"low", "medium", "high"})
MODEL_CONFIG_KEYS: Final = frozenset({"api_surface", "thinking_level", "max_output_tokens"})
MAX_OUTPUT_TOKENS_LIMIT: Final = 65_536  # gemini-3.8-flash documented output limit (R-4)

GEMINI_CAPABILITIES: Final = ProviderCapabilities(
    structured_output_json_schema=True,  # response_format {type: text, mime_type: application/json, schema}
    system_instruction=True,  # system_instruction body field
    single_request=True,  # HttpRetryOptions(attempts=1) + no adapter retry loop
    continuation_disable=True,  # automatic_continuation=False
    max_output_tokens=True,  # generation_config.max_output_tokens
)

# C5 (frozen). Every status not listed (failed, in_progress, requires_action, cancelled, budget_exceeded, queued, idle,
# unrecognised) is "other". "blocked" is never produced: Gemini documents no safety/block status.
_FINISH: Final[Mapping[str, FinishState]] = {
    "completed": "stop",
    "incomplete": "max_tokens",
    "requires_continuation": "max_tokens",
}
_SERVER_ERROR_STATUSES: Final = frozenset({500, 502, 503, 504})


def gemini_model_config(*, thinking_level: str, max_output_tokens: int) -> dict[str, Any]:
    """The request-key ``model_config`` of this adapter (C8A §10: thinking level, max output tokens, API surface)."""
    cfg = {"api_surface": GEMINI_API_SURFACE, "thinking_level": thinking_level, "max_output_tokens": max_output_tokens}
    check_model_config(cfg)
    return cfg


def check_model_config(cfg: Mapping[str, Any]) -> None:
    if set(cfg) != MODEL_CONFIG_KEYS:
        raise ValueError(f"gemini model_config needs exactly {sorted(MODEL_CONFIG_KEYS)}")
    if cfg["api_surface"] != GEMINI_API_SURFACE:
        raise ValueError(f"gemini api_surface must be {GEMINI_API_SURFACE}")
    if cfg["thinking_level"] not in THINKING_LEVELS:
        raise ValueError(f"thinking_level must be one of {sorted(THINKING_LEVELS)}")
    mot = cfg["max_output_tokens"]
    if not isinstance(mot, int) or isinstance(mot, bool) or not 1 <= mot <= MAX_OUTPUT_TOKENS_LIMIT:
        raise ValueError(f"max_output_tokens must be an integer in [1, {MAX_OUTPUT_TOKENS_LIMIT}]")


def finish_state(status: object) -> FinishState:
    return _FINISH.get(status, "other") if isinstance(status, str) else "other"


def error_kind(http_status: int) -> ErrorKind:
    """HTTP status → §9.1 kind (C8A §9.2 Stage 8)."""
    if http_status == 429:
        return "rate_limited"
    if http_status in _SERVER_ERROR_STATUSES:
        return "server_error"
    if http_status == 408:
        return "timeout"
    if http_status in (401, 403):
        return "auth"
    return "invalid_request"  # any other status is not retryable


def retry_after_seconds(value: str | None) -> float | None:
    """``Retry-After`` as delta-seconds or an HTTP date; ``None`` when absent or unparseable."""
    if value is None:
        return None
    value = value.strip()
    try:
        secs = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            return None
        secs = when.timestamp() - time.time()
    return max(secs, 0.0) if secs == secs else None  # reject NaN


class GeminiProvider:
    """One Gemini model under one declared tier. Construct only through :mod:`aether.analyst.config` or tests."""

    provider: str = "gemini"
    adapter_version: str = GEMINI_ADAPTER_VERSION
    capabilities: ProviderCapabilities = GEMINI_CAPABILITIES

    def __init__(
        self,
        *,
        api_key: str,
        model_id: str,
        provider_tier: str,
        http_client: Any = None,  # tests only: an httpx client with a recording transport
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if provider_tier not in GEMINI_IMPLEMENTED_TIERS:
            raise ValueError(f"gemini provider_tier {provider_tier!r} is not implemented")
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("an explicit API key is required")
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("an exact model ID is required")
        self.provider_tier = provider_tier
        self.model_id = model_id
        self._clock = clock
        options = types.HttpOptions(
            api_version=GEMINI_API_VERSION,
            retry_options=types.HttpRetryOptions(attempts=1),  # single request: the SDK must never retry
            httpx_client=http_client,
        )
        self._client = genai.Client(api_key=api_key, http_options=options)

    def __repr__(self) -> str:  # never shows the key
        return f"GeminiProvider(model_id={self.model_id!r}, provider_tier={self.provider_tier!r})"

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        cfg = request.model_config
        check_model_config(cfg)
        t0 = self._clock()
        try:
            with warnings.catch_warnings():
                # With continuation disabled the SDK warns on requires_continuation; the status is mapped below.
                warnings.simplefilter("ignore", UserWarning)
                resp = self._client.interactions.create(
                    model=self.model_id,
                    input=request.user_json,
                    system_instruction=request.system_instruction,
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": dict(request.response_json_schema),
                    },
                    generation_config={
                        "max_output_tokens": cfg["max_output_tokens"],
                        "thinking_level": cfg["thinking_level"],
                    },
                    store=False,
                    automatic_continuation=False,
                    timeout=request.timeout_s,
                )
        except gerr.APITimeoutError:
            raise ProviderError("timeout") from None
        except gerr.APIConnectionError:
            raise ProviderError("network") from None
        except gerr.APIResponseValidationError as exc:  # 2xx body that is not an Interaction (malformed / empty)
            raise ProviderError("server_error", http_status=exc.status_code) from None
        except gerr.APIError as exc:
            status = exc.status_code
            if status is None or 200 <= status < 300:
                raise ProviderError("server_error", http_status=status) from None
            response = getattr(exc, "response", None)
            retry_after = retry_after_seconds(response.headers.get("retry-after")) if response is not None else None
            kind = error_kind(status)
            raise ProviderError(kind, http_status=status, retry_after_s=retry_after if kind == "rate_limited" else None) from None
        latency_ms = round((self._clock() - t0) * 1000)
        if not isinstance(resp, Interaction):
            raise ProviderError("server_error")  # never a stream or raw response in this adapter
        usage = getattr(resp, "usage", None)
        model = getattr(resp, "model", None)
        text = getattr(resp, "output_text", None)
        return ProviderResponse(
            raw_text=text if isinstance(text, str) else "",
            finish_state=finish_state(resp.status),
            provider_response_id=(resp.id or None) if isinstance(resp.id, str) else None,
            model_version=model if isinstance(model, str) and model else None,
            tokens_in=_int(getattr(usage, "total_input_tokens", None)),
            tokens_out=_int(getattr(usage, "total_output_tokens", None)),
            tokens_thinking=_int(getattr(usage, "total_thought_tokens", None)),
            latency_ms=latency_ms,
        )


def _int(v: object) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None
