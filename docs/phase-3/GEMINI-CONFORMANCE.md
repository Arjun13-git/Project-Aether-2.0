# Gemini conformance gate record (C8A §9.6)

**Status: NOT PASSED.** Two live attempts on 2026-12-01 received no model output (`503`/`429`); see *Live attempt 1* and *Live attempt 2*. This is a provider-availability and free-tier quota outcome, not an Aether or contract defect. Until every check passes, `GEMINI_CONFORMED_TUPLES` stays empty and `AETHER_LLM_PROVIDER=gemini` fails fast with `provider_not_conformed`.

## Chronology

1. **2026-11-30, offline only, no credential configured.** CG1, CG2 and CG8 passed offline; the live checks were recorded as blocked for lack of a credential (*Offline results*, below).
2. **2026-12-01, credential configured, `gemini-3.8-flash`.**
   - Live attempt 1: 28 requests, all `503` model capacity or free-tier `429`.
   - Live attempt 2, paced: 1 request, `503`.
   - A single-request diagnostic: `503`, "high demand".
   - No usable model output.
3. **2026-12-01, candidate models, one probe each, no production switch.**
   - `gemini-3.6-flash`: `503`, high demand.
   - `gemini-3.5-flash-lite`: `400`, schema rejected.

   See *Candidate model probes*.

**Gemini is not approved.** No tuple has passed. E4 has not been run.

## Conformance tuple under test

| Element | Value |
|---|---|
| SDK | `google-genai==3.6.1` |
| Model | `gemini-3.8-flash` |
| API surface | Interactions `v1` (`interactions.v1`) |
| Response schema sha256 | `e9801fd57cc659cddcf3f20f4589b9ae5932131be946a7f65e1edff019f6611f` (unmodified `analyst.v2`) |
| Adapter | `provider.gemini.v1` |
| `model_config` | `{"api_surface": "interactions.v1", "max_output_tokens": 8192, "thinking_level": "low"}` |
| Tier | `free` |

## Synthetic input matrix (verified offline by `tests/integration/test_live_gate_inputs.py`; asserted again inside the live gate before any provider call)

| Role | Scenario | Outcome | events_total | events_returned | events_truncated | Blocking limitations |
|---|---|---|---|---|---|---|
| normal | `overlap` | completed | 3 | 3 | false | none |
| truncated | `many_events` (test-only: 25 separated 100 m patches) | completed | 25 | 20 | true | none |
| zero-event | `zero_events` | completed | 0 | 0 | false | none |
| non-completed | `coregistration_failed` | coregistration_failed | 0 | 0 | false | none |
| blocking-limitation | `not_verified` | completed | 1 | 1 | false | `coregistration_not_verified` |

All five are synthetic rasters run through the real Phase 2 pipeline and the real Stage 2 packet builder (`tests/analyst_live_scenarios.py`). The frozen event cap of 20 is unchanged.

## Offline results (2026-11-30, before a credential was configured)

Historical record. At this date no credential was configured, so the live checks below were blocked for that reason. Later live attempts with a configured credential are recorded in the sections that follow.

| Check | Result | Evidence |
|---|---|---|
| CG1 Environment | PASS (offline) | pinned and installed SDK 3.6.1; exact stable model ID; Interactions `v1` |
| CG2 Request audit | PASS (offline, captured outgoing HTTP via recording transport) | one `POST /v1/interactions`; exact model; `store=false`; no tools; pinned schema byte-equal after canonical JSON; timeout set; explicit key only; `automatic_continuation=False` |
| CG3 Schema acceptance | BLOCKED — credentials unavailable | |
| CG4 Structural conformance | BLOCKED — credentials unavailable | |
| CG5 Packet-hash echo | BLOCKED — credentials unavailable | |
| CG6 Deterministic validation | BLOCKED — credentials unavailable | (offline path through the real orchestrator verified with the real adapter) |
| CG7 Finish-state mapping (live) | BLOCKED — credentials unavailable | (offline: `incomplete` → `provider_truncated_output`, never accepted) |
| CG8 Failure mapping | PASS (offline, real adapter + SDK) | 429 ± `Retry-After`, 500/502/503/504, 501, 408, 400/404/409/422, 401/403, malformed/empty/non-JSON body, timeouts, network errors; one request each; no `blocked` |
| CG9 Feature matrix | BLOCKED — live observation requires credentials | Aether's validator enforces every feature regardless |
| Injection probe | BLOCKED — credentials unavailable | synthetic poisoned packet only |

## Live attempt 1 (2026-12-01)

Ran the gate as documented: `AETHER_LLM_LIVE_GATE=1`, `pytest -m live_llm`, synthetic packets only, tier `free`, the tuple above. The key was read from the environment and appears in no output. **28 HTTP requests** were made; each `generate()` made exactly one request.

**No request returned model output.** The first 7 requests all returned `503`. After that the responses were mixed `503`/`429`, and from request 13 on every response was `429`, with `Retry-After` rising to 55–59 s, which indicates the per-minute free-tier quota was exhausted. Every rejection came back in under 1.0 s.

| Check | Result | Detail |
|---|---|---|
| CG3 Schema acceptance | **FAIL — not evaluated** | single request → `503` (`server_error`); the schema was neither accepted nor rejected (no `400`) |
| CG4 Structural conformance | **FAIL — not evaluated** | 15 sessions (5 packets × 3), 0 `stop` responses |
| CG5 Packet-hash echo | **FAIL — not evaluated** | 0 first-attempt answers |
| CG6 Deterministic validation | **FAIL** (pass rate 0 %) | all 15 sessions ended terminal `failed`: 1 `provider_unavailable` (503 × 4, R_max reached), 14 `rate_limited`; no unhandled exception |
| CG7 Finish-state mapping | **FAIL — not evaluated** | tiny-`max_output_tokens` request → `429` |
| CG8 Failure mapping (offline) | PASS | re-run 2026-12-01: 101 adapter tests; live behaviour also matched (503 retried within R_max; 429 `Retry-After` 20 s honoured, > 20 s not retried) |
| CG9 Feature matrix | **not evaluated** | no responses to observe |
| Injection probe | **not evaluated** | 3 sessions `failed` / `rate_limited`; no output, so absence of effect proves nothing |

Retries: 8 transport retries inside the shared R_max = 3 budget. Repair requests: 0 (no output was ever validated). Classification: provider availability (`503`) plus free-tier rate limiting (`429`). The gate harness runs its sessions back to back with no pacing, so it exceeds the free-tier per-minute quota even when the service is available.

## Gate pacing (test harness only, added 2026-12-01)

`tests/integration/test_live_gemini_conformance.py` now paces *independent gate units*: CG3, each CG4–CG6 session, CG7 and each injection generation. There is no pacing inside a session: the orchestrator's retry, repair and deadline policy and the adapter's single-request rule run exactly as in production.

- **Spacing.** A unit starts at least `AETHER_LLM_GATE_MIN_INTERVAL_S` (default 12 s, at most about 5 requests per minute) after the previous live request ended.
- **`Retry-After`.** A unit never starts before a recorded `Retry-After` has elapsed. The test observes it through a subclass that calls the unchanged adapter.
- **Abort.** The gate stops, and the remaining live tests fail without sending anything, when:
  - CG3 gets no model output;
  - `AETHER_LLM_GATE_ABORT_AFTER` (default 2) consecutive units get no model output;
  - a required wait exceeds 120 s.

The gate record carries a `pacing` block: requests, responses, errors by kind and status, every wait, and the abort reason. The harness also closes two gaps:
- the injection probe is now evaluated only when all 3 generations produce model output (attempt 1 had reported a vacuous pass);
- CG9 records the per-feature matrix and is `not_evaluated` when there is no output.

Request bytes, the request key, the adapter, the validator and the contract are unchanged.

## Live attempt 2 (2026-12-01, paced)

**1 HTTP request.** CG3's single request returned `503` (`server_error`) with no `Retry-After`. The gate aborted immediately, as designed: no further request was sent, and there were no waits, retries or repairs. Every check is therefore **not evaluated** (CG3–CG7 and CG9 fail; injection probe `evaluated: false`). CG8 stays PASS (offline).

A `503` on the first request after a long idle period cannot come from Aether's request rate. It indicates the service was unavailable for this model and key at the time. The sanitized adapter error does not include Google's error message, so the record cannot say more.

## Single-request error diagnostic (2026-12-01; not a conformance check)

Test-harness-only support:
- `tests/gemini_diagnostics.py` reads whitelisted fields from the SDK error that the unchanged adapter keeps on `ProviderError.__context__`. It never reads `exc.request` (credential header, request body) and never stringifies the exception. It redacts exact secrets, key-like strings, key parameters, bearer tokens, project numbers and high-entropy tokens.
- `tests/unit/test_gemini_diagnostics.py` covers it with 11 offline tests.
- `tests/integration/test_live_gemini_diagnostic.py` is opt-in with its own flag, `AETHER_LLM_LIVE_DIAGNOSTIC=1`. It sends exactly one CG3-shaped request for a synthetic packet.

Result (1 request, 2026-11-30T19:05:11Z):

| Field | Value |
|---|---|
| HTTP status | `503` (SDK `InternalServerError`; adapter kind `server_error`) |
| Google message | "gemini-3.8-flash is currently experiencing high demand, spikes in demand are usually temporary. Please try again later." |
| Google status / details | none in the body |
| `Retry-After` header | `30` |
| Provider / tier / model | `gemini` / `free` / `gemini-3.8-flash` |
| Classification hint | temporary service/model unavailability (model overloaded) |

The request was accepted and routed to the model. A key, tier or model-access problem would have returned `400`/`401`/`403` or `404`. The message identifies the model as overloaded, not as unavailable for this key or tier and not as quota-limited.

Per its frozen `provider.gemini.v1` semantics, the adapter exposes `Retry-After` only for `429`. The gate pacer therefore does not see the `30` s hint on a `503`.

This diagnostic makes no conformance decision. The gate remains **NOT PASSED**.

## Candidate model probes (2026-12-01; not conformance runs, no production switch)

Purpose: decide whether another model could replace `gemini-3.8-flash` with only a configuration change. Each probe ran from outside the repository. It used:
- the existing synthetic `completed` packet fixture;
- the pinned system instruction and the exact `analyst.v2` schema (`e9801fd5…`);
- `model_config` `{interactions.v1, thinking_level: low, max_output_tokens: 8192}`;
- the unchanged `provider.gemini.v1` adapter, orchestrator and validator.

Each probe made one metadata lookup and one generation request. Transport retries were disabled by a test guard, and there was no repair. Errors were sanitized by `tests/gemini_diagnostics.py`; no key material appears in any output.

| Model | API metadata | Result | Conclusion |
|---|---|---|---|
| `gemini-3.6-flash` | visible to this key; version `3.6-flash-07-2026`; 1,048,576 input / 65,536 output tokens; thinking supported | `503` (`Retry-After: 30`): "gemini-3.6-flash is currently experiencing high demand, spikes in demand are usually temporary. Please try again later." | Request accepted and routed to the model; no output. `analyst.v2` generation, validation and `thinking_level: low` acceptance remain **unverified**. A possible configuration-only candidate (new conformance tuple); not approved |
| `gemini-3.5-flash-lite` | visible to this key; version `3.5-flash-lite-07-2026`; 1,048,576 input / 65,536 output tokens; thinking supported | `400`: "The specified schema produces a constraint that has too many states for serving…" | The exact `analyst.v2` schema fails CG3 on this model. Accommodating it would need a C8A §9.6 schema re-encoding or a provider-specific schema projection (a contract amendment with a new pinned schema hash), or `analyst.v3`. **Unsuitable under the frozen contract**; no contract change was made |

Gemini Decision 1 (`gemini-decision-1`) was assessed from documentation only. It scores a fixed set of options and does not generate text or structured output. It is therefore not a replacement for the generative `analyst.v2` role and was not probed.

## Running the live gate

The gate uses synthetic packets only: the synthetic Phase 2 test change runs, never Davis, Alviso, real AOIs or user data. It sends them to Google's free tier.

Run it from `apps/api`, with the key only in the gitignored `.env`:

```
set -a && . ./.env && set +a
AETHER_LLM_LIVE_GATE=1 AETHER_LLM_GATE_RECORD=/tmp/gate.json \
  uv run pytest -m live_llm tests/integration/test_live_gemini_conformance.py
```

When it passes, record the results here and add the tuple to `GEMINI_CONFORMED_TUPLES` in `aether/analyst/config.py`. Any change to a tuple element needs a new run.
