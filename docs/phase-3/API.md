# Analyst API (Phase 3, Stage 7)

Base `/api/v1`. The analyst routes are a thin layer over the packet builder (Stage 2) and the persistence and job services (Stage 6). The API never calls a model provider, never runs the analyst, never validates or renders model output and never builds claims; a worker does that from a queued `analyst_turn` job, and clients poll. Errors use the existing body `{"error": {"code", "message", "details", "request_id"}}`. There is no authentication (single-user localhost); an unknown run or session is `404 not_found`.

## Availability

The analyst provider is injected into the API and worker processes, or configured from `AETHER_LLM_*` (`PROVIDERS.md`). With no provider configured (the default), `POST` returns `503 analyst_unavailable`, preflight reports `provider: null`, and `/health` lists `analyst` under `not_available`. Offline development and tests inject the deterministic `provider.fake.v1`; no data leaves Aether.

## Endpoints

| Method & path | Result |
|---|---|
| `GET /analyses/{id}/analyst/preflight` | `{analysis_run_id, eligible, reason, packet_sha256, packet_summary: {evidence_counts, events_total, events_returned, events_truncated, blocking_limitations}, provider: {provider, adapter_version, model_id, provider_tier} \| null, disclosure: {version, text} \| null, cached_session: {analyst_session_id, status} \| null}`. Builds the packet read-only; no provider call |
| `POST /analyses/{id}/analyst` | Body exactly `{"consent": {"disclosure_version": "analyst.disclosure.v1", "acknowledged": true}}`. `202 {analyst_session_id, job_id, cached: false}` for a new session; `200 {…, cached: true}` for an existing completed, invalid-output or active session |
| `GET /analyses/{id}/analyst` | The run's sessions, newest first: `{analyst_session_id, status, error, job_id, packet_sha256, created_at, started_at, finished_at}` |
| `GET /analyst/sessions/{sid}` | Status, error, generation, versions, provider/tier/model (incl. `provider_tier` and `model_version` of the accepted attempt), consent, packet and response-schema hashes, `answer_sha256`, per-attempt `{attempt, finish_state, passed, failure_class, codes, transport_retries}`, timestamps |
| `GET /analyst/sessions/{sid}/assessment` | Completed sessions only: `{origin: "ai_interpretation", analyst_session_id, packet_sha256, versions, model: {provider, model_id, model_version}, generated_at, assessment: {renderer_version, precision_version, sha256, canonical_json}, claims: [{claim_id, ordinal, kind, claim_type, rendered_text, evidence_ids, measurement_ids}]}`. `canonical_json` is the stored rendered assessment, byte-identical, checked against its sha256; it is never re-rendered. Otherwise `409 analyst_not_completed` with `details: {status, error_code}` |
| `GET /analyst/sessions/{sid}/packet` | The stored canonical packet bytes (`application/json`) |
| `GET /analyst/sessions/{sid}/audit` | Per attempt: `{attempt, finish_state, raw_output, raw_output_truncated, output_sha256, request_sha256, validation, transport_retries, created_at}`. Raw model output is returned as a JSON string (data), never rendered |
| `GET /jobs/{id}` | Existing job status |
| `GET /health` | Adds `analyst_versions`; `analyst` appears in `capabilities` only when a provider is configured |

## Consent

Every `POST` needs the consent object above and nothing else. Missing consent → `422 consent_required`; `acknowledged` other than `true`, another `disclosure_version`, or any extra field (at either level) → `422 request_invalid`. Clients cannot supply the provider tier or acknowledgement time: the server records `provider_tier` from the configured provider (`not_applicable` for the fake provider, `free` for Gemini) and `acknowledged_at` from its own clock. `analyst.disclosure.v1` is keyed by `(provider, provider_tier)`; only `(fake, not_applicable)` and `(gemini, free)` exist (see `PROVIDERS.md`). Any other pair, or a provider lacking a required capability, is `503 analyst_unavailable`.

## Lifecycle

Session status is one of `queued`, `running`, `completed`, `invalid_output`, `failed`. A failed session has `error.code` ∈ `provider_unavailable`, `rate_limited`, `provider_error`, `deadline_exceeded`, `interrupted`, `cancelled`, `internal_error` (cancellation is `failed` with `cancelled`; internal-error details stay in the server log). Repeating a request returns the same session unless it failed, or its job ended without it (then a new session is created).

## Submission errors

`422 consent_required`, `422 request_invalid`, `404 not_found`, `409 analysis_not_completed`, `409 analysis_not_eligible`, `422 analysis_type_not_supported`, `422 packet_too_large`, `500 packet_build_rejected`, `503 analyst_unavailable`.

Tests: `tests/integration/test_analyst_api.py` (53).
