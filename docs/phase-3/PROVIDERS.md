# Analyst providers (Phase 3, Stage 8)

Gemini is the first implemented provider. The AnalystProvider interface is vendor-neutral. Provider/tier configuration is operational configuration and does not alter Aether's evidence or validation semantics.

The provider only turns a packet plus the frozen policy prompt into raw text. The packet, `analyst.v2` schema, validator, renderer, persistence and API are the same for every provider. Packet content is sent as data; the policy prompt is the only instruction. No tools, browsing, function calling or agents are used.

## Identity and configuration

A provider configuration is the tuple `(provider, provider_tier, model)`, with `provider_tier ∈ {free, paid, not_applicable}`. The tier is an explicit field of the request identity and an `analyst_sessions.provider_tier` column, so a change of tier is a different request (cache) key. `model_config` (API surface, thinking level, max output tokens) is a separate part of the key. Secrets and timestamps are never part of the key.

| Variable | Meaning | Default |
|---|---|---|
| `AETHER_LLM_PROVIDER` | `none` or `gemini` (the offline `provider.fake.v1` is injected by tests only) | `none` (analyst unavailable) |
| `AETHER_LLM_TIER` | external name of `provider_tier`; trimmed and lower-cased; no aliases | required for `gemini` |
| `AETHER_LLM_MODEL` | exact stable model ID (`-latest`, `-exp`, `-preview` rejected unless `AETHER_LLM_ALLOW_PREVIEW=true`) | `gemini-3.8-flash` |
| `AETHER_LLM_THINKING_LEVEL` | `low`, `medium`, `high` | `low` |
| `AETHER_LLM_MAX_OUTPUT_TOKENS` | 1 to 65,536 | `8192` |
| `AETHER_LLM_API_KEY` | provider-neutral secret, passed explicitly to the adapter | none |

The API and worker build the provider from these settings at start-up (`aether/analyst/config.py`). A configured but unusable combination fails fast with a stable error code (`provider_tier_not_implemented`, `api_key_required`, `sdk_version_mismatch`, `capability_missing`, `provider_not_conformed`, …), and no message ever contains the key. The key is never logged, persisted, returned, packeted, audited or put in the request identity. The SDK's own environment-key discovery (`GEMINI_API_KEY`, `GOOGLE_API_KEY`) is never relied on.

## Implemented configurations

| Provider | Tier | Disclosure (`analyst.disclosure.v1`) | Status |
|---|---|---|---|
| `fake` (`provider.fake.v1`) | `not_applicable` | offline test provider; no data leaves Aether | tests only |
| `gemini` (`provider.gemini.v1`) | `free` | Gemini free-tier text (Google may use content to improve its products; human review; no sensitive data) | implemented; **not selectable until the live conformance gate passes** (`GEMINI-CONFORMANCE.md`) |

No other provider or tier is implemented: there is no `gemini+paid`, OpenAI, Anthropic, OpenRouter or local provider. A pair without a frozen disclosure has no consent and is unavailable. A new provider needs an adapter, a capability record, a disclosure and its own conformance gate. It does not change the packet, schema, validator, renderer, persistence or API.

**Gemini free tier policy.** Use it only for evidence the operator is content to share under the free-tier terms, such as public demonstration areas. Aether cannot determine whether an AOI is public, so the operator is responsible.

## Capability gate

Every provider declares `ProviderCapabilities {structured_output_json_schema, system_instruction, single_request, continuation_disable, max_output_tokens}`. All five are required. A configured provider that lacks one fails fast at start-up. An injected one is unavailable (`503 analyst_unavailable`, no `analyst` in `/health`), and the worker fails the session `internal_error` with zero provider calls.

## `provider.gemini.v1`

Built against the installed `google-genai==3.6.1` source (R-4 §5).

- **Client.** `genai.Client(api_key=<explicit>, http_options=HttpOptions(api_version="v1", retry_options=HttpRetryOptions(attempts=1)))`. Without `attempts=1` the Interactions client retries up to 4 times on 408/409/429/5xx (verified: 5 requests for one 503).
- **Request.** One `client.interactions.create(model, input=<packet user JSON>, system_instruction=<policy prompt>, response_format={type: "text", mime_type: "application/json", schema: <analyst.v2 schema>}, generation_config={max_output_tokens, thinking_level}, store=False, automatic_continuation=False, timeout=<timeout_s>)`. Nothing else is sent: no tools, streaming, background, previous interaction or continuation token. The schema sent is the pinned production schema (its canonical sha256 is `ANALYST_V2_SCHEMA_SHA256`).
- **One `generate()` = one HTTP request.** The adapter has no retry loop. Retries, backoff and deadlines belong to the orchestrator (C8A §9.4).
- **Finish state.** `completed` → `stop`; `incomplete` and `requires_continuation` → `max_tokens`. Everything else (`failed`, `in_progress`, `requires_action`, `cancelled`, `budget_exceeded`, `queued`, `idle`, unknown) → `other`. Gemini documents no safety or block status, so this adapter never reports `blocked`.
- **Response.** `raw_text` = `output_text` (model-output steps only, thoughts excluded; `""` if absent). `model_version` = the returned `model`. Tokens come from `usage.total_input_tokens`, `total_output_tokens` and `total_thought_tokens`.
- **Errors.**
  - 429 → `rate_limited` (with `Retry-After` seconds or HTTP date).
  - 500/502/503/504 → `server_error`.
  - 408 and transport timeouts → `timeout`.
  - Connection and protocol failures → `network`.
  - 401/403 → `auth`.
  - Any other status → `invalid_request`.
  - A 2xx body that is not an Interaction → `server_error`.
  - SDK messages are dropped and never travel with the error.
- **Transport.** In production the SDK uses `httpx2`. Tests inject an `httpx` client with a recording transport. The adapter itself imports neither.

Tests: `tests/unit/test_analyst_gemini.py`; Stage 8 cases in `tests/integration/test_analyst_api.py`, `test_analyst_persistence_db.py` and `test_migration_0003.py`; live gate `tests/integration/test_live_gemini_conformance.py` (`-m live_llm`, opt-in).
