"""One-request live Gemini error diagnostic (test harness only; not a conformance check).

NEVER runs by default or in CI. Requires ``pytest -m live_llm``, ``AETHER_LLM_LIVE_DIAGNOSTIC=1`` (its own opt-in,
separate from the gate's ``AETHER_LLM_LIVE_GATE``) and ``AETHER_LLM_API_KEY``. It sends exactly **one** request: the
CG3-shaped request (pinned system instruction, unmodified ``analyst.v2`` schema, frozen model config) for a synthetic
packet built from tests/analyst_packet_fixtures.py, through the unchanged production adapter. On an error it records
only the whitelisted, redacted fields of tests/gemini_diagnostics.py; on success only the finish state, model version
and token counts (never the output). The record goes to ``AETHER_LLM_DIAGNOSTIC_RECORD``. It makes no retry and no
conformance decision.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from aether.analyst import prompt
from aether.analyst.provider import ProviderError, ProviderRequest
from aether.analyst.providers import gemini as gm
from aether.analyst.schema import response_json_schema
from tests.analyst_validator_fixtures import packet
from tests.gemini_diagnostics import provider_error_diagnostic

pytestmark = pytest.mark.live_llm

if os.environ.get("AETHER_LLM_LIVE_DIAGNOSTIC") != "1" or not os.environ.get("AETHER_LLM_API_KEY", "").strip():
    pytest.skip("live Gemini diagnostic not requested (set AETHER_LLM_LIVE_DIAGNOSTIC=1 and AETHER_LLM_API_KEY)",
                allow_module_level=True)  # fmt: skip

MODEL = os.environ.get("AETHER_LLM_MODEL", "gemini-3.8-flash").strip()
MC = gm.gemini_model_config(thinking_level="low", max_output_tokens=8192)


class _Counted(gm.GeminiProvider):
    calls = 0

    def generate(self, request: ProviderRequest) -> Any:
        type(self).calls += 1
        if type(self).calls > 1:
            raise AssertionError("the diagnostic must make exactly one request")
        return super().generate(request)


def test_single_request_diagnostic():
    key = os.environ["AETHER_LLM_API_KEY"]
    pkt = packet("completed")  # synthetic world; no database, AOI or user data
    req = ProviderRequest(prompt.system_instruction(), prompt.user_content(pkt), response_json_schema(), MC, 40.0)
    base = {"kind": "single_request_diagnostic", "packet": "synthetic:completed", "model_config": MC,
            "sdk": gm.GEMINI_SDK_VERSION, "adapter": gm.GEMINI_ADAPTER_VERSION}  # fmt: skip
    try:
        resp = _Counted(api_key=key, model_id=MODEL, provider_tier="free").generate(req)
        record = {**base, "outcome": "response", "provider": "gemini", "provider_tier": "free", "model_id": MODEL,
                  "finish_state": resp.finish_state, "model_version": resp.model_version, "output_chars": len(resp.raw_text),
                  "tokens_in": resp.tokens_in, "tokens_out": resp.tokens_out}  # fmt: skip
    except ProviderError as exc:
        diag = provider_error_diagnostic(exc, model_id=MODEL, provider="gemini", provider_tier="free", secrets=[key])
        record = {**base, "outcome": "error", **diag}
    record["requests"] = _Counted.calls
    text = json.dumps(record, indent=2, sort_keys=True)
    assert key not in text and pkt.packet_sha256 not in text
    path = os.environ.get("AETHER_LLM_DIAGNOSTIC_RECORD")
    if path:
        Path(path).write_text(text)
    assert _Counted.calls == 1
