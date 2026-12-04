# Analyst orchestration and fake provider (Phase 3, Stage 5)

Stage 5 connects the packet (Stage 2), validator (Stage 3) and renderer (Stage 4) through a provider interface, a deterministic fake provider and the session state machine. There is still no Gemini adapter, database persistence, API, job dispatch or UI.

| Module | Role |
|---|---|
| `aether/analyst/provider.py` | `AnalystProvider` interface: one `generate()` call is exactly one provider request; adapters never retry |
| `aether/analyst/providers/fake.py` | `provider.fake.v1`: scripted responses and errors, a fake clock, recorded requests, and a minimal-valid-answer mode; offline |
| `aether/analyst/prompt.py`, `prompts/analyst.prompt.v1.md` | System instruction (pinned sha256), user content `{task, contract, packet_sha256, packet}`, repair content (adds the previous output and its `{code, json_pointer}` errors) |
| `aether/analyst/session.py` | Request identity and key, session and attempt records, the `SessionStore` port (the PostGIS store is Stage 6) |
| `aether/analyst/orchestrator.py` | `submit` (cache by request key) and `execute` (state machine, retries, repair, deadline, validation, rendering) |

## Behaviour

- **Cache:** the request key hashes the run, packet hash, task, contract/packet/policy/prompt/vocabulary/validator versions, prompt sha256, response-schema sha256, provider, adapter, model ID, model config and generation. A completed, invalid-output, queued or running session with the same key is reused; a failed one is not.
- **States:** `queued → running → completed | invalid_output | failed`. A session that is not `queued` when its job starts makes no provider call (a running one becomes `failed: interrupted`).
- **Budget** (from the job deadline J = claim + 120 s): no call starts with less than 10 s left before claim + 100 s; each call's timeout is the smaller of 40 s and the time left; transport retries (timeout, network, 5xx, 429) are limited to 3 per session across both attempts, with backoff 1, 2, 4 s × jitter (capped at 8 s) or `Retry-After` (> 20 s means no retry); at most 5 provider requests per session; nothing is committed after claim + 110 s.
- **Repair:** one repair attempt for repairable validation failures only; integrity failures and safety blocks are `invalid_output` immediately; a failed repair is `invalid_output`.
- **Failure reasons:** `provider_unavailable`, `rate_limited`, `provider_error`, `deadline_exceeded`, `interrupted`, `cancelled`, `internal_error` (e.g. a stored packet whose bytes no longer match its hash, or a renderer error).
- **Rendering:** only a passed validation result reaches the renderer.

Tests: `tests/unit/test_analyst_orchestrator.py` (50 tests, with `tests/analyst_memory_store.py`) cover the evaluation-protocol infrastructure fixtures F1–F11 with exact provider-call counts, the cache, request-key determinism, packet integrity and the fake provider.
