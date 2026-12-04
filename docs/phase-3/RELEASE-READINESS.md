# Phase 3 release readiness (Stage 10)

**Date:** 2026-11-30 (Gemini status updated 2026-12-04) · **State:** release candidate for the offline (fake-provider) analyst. The Gemini provider is implemented but **not enabled and not approved**. Its live conformance gate has **not passed**: the credential was configured and requests reached Google, but no usable model output was returned. `gemini-3.8-flash` answered with `503` model-capacity (high demand) responses and then free-tier `429` rate limits; see `GEMINI-CONFORMANCE.md`. E4 has not been run. The live Gemini analyst is not production-ready.

## Implemented

Change run → evidence → packet → analyst → validator → renderer → API → UI. The model is never the measurement layer.

| Component | Module | Version | Doc |
|---|---|---|---|
| Analyst packet | `aether/analyst/packet.py`, `packet_source.py` | `analyst.packet.v2` | `PACKET-BUILDER.md` |
| Output schema + validator | `aether/analyst/schema.py`, `validator.py` | `analyst.v2`, `analyst.validator.v2` | `VALIDATOR.md` |
| Renderer | `aether/analyst/render.py` | `analyst.render.v2`, `analyst.precision.v1` | `RENDERER.md` |
| Prompt / policy | `aether/analyst/prompt.py`, `prompts/analyst.prompt.v1.md` | `analyst.prompt.v1` (pinned sha256), `analyst.policy.v1` | `ORCHESTRATION.md` |
| Provider interface | `aether/analyst/provider.py` | vendor-neutral `(provider, provider_tier, model)` | `PROVIDERS.md` |
| Fake provider | `aether/analyst/providers/fake.py` | `provider.fake.v1` | `PROVIDERS.md` |
| Gemini adapter | `aether/analyst/providers/gemini.py`, `config.py` | `provider.gemini.v1`, `google-genai==3.6.1`, `gemini-3.8-flash`, tier `free` | `PROVIDERS.md`, `GEMINI-CONFORMANCE.md` |
| Orchestration | `aether/analyst/orchestrator.py` | budget 110 s / 100 s / 90 s cutoff, ≤ 40 s per call, R_max 3, one repair, ≤ 5 requests | `ORCHESTRATION.md` |
| Persistence + worker | migration `0003_phase3_analyst`, `services/analyst_persistence.py`, `analyst_job.py` | — | `PERSISTENCE.md` |
| API | `aether/api/analyst.py` | C8A §12 | `API.md` |
| Frontend | `apps/web/src/components/Analyst*.tsx`, `src/lib/analyst.ts` | C8A §13 (as amended in Stage 10) | `FRONTEND.md` |

## Stage 10 changes

- **Renderer → `analyst.render.v2`.**
  - What changed: the banner is now provider-neutral: "AI interpretation of Aether's deterministic evidence. The AI analyst performed no measurements; every number is inserted by Aether from cited evidence, and this interpretation is not a new measurement." Templates, phrase tables and precision are unchanged.
  - Why a version bump: v1 had persisted artifacts, so the §10 version-immutability rule requires a new version.
  - What happens to v1: it is superseded. Stored v1 assessments are served verbatim with their recorded version.
  - Records: C8A §7.4 and §10; `PHASE-3-RESOLUTION.md` §R (R10-1).
- **C8A §13 wording aligned.** The evidence scope shows per-kind counts exactly as the API returns them (no client total). The send control is provider-neutral. The client polls the session. These are documentation amendments only (R10-2 to R10-4); the Stage 9 UI already behaved this way, and a test now pins the per-kind rule.
- **Evaluation and hardening tests added:**
  - the E3 catalogue end to end;
  - the injection evaluation;
  - E2 across three processes for synthetic and persisted packets;
  - cross-process renderer and orchestration determinism;
  - run scoping of sessions, packets and listings.

## Release gate

| Gate | Status | Evidence |
|---|---|---|
| Phase 1 regression | PASS | `repro_check` 6/6 runs, 48/48 artifacts; Phase 1 tests in the full suite |
| Phase 2 regression | PASS | `repro_change_check` 2/2; no Phase 1/2 source file changed in Phase 3 except the additive analyst wiring in `app.py`, `worker.py` and `settings.py` |
| Packet determinism | PASS | 19/19 packets identical across 3 processes (10 synthetic, 7 persisted synthetic, 2 real local runs) |
| Validator evaluation | PASS | E1 87/87; deterministic in and across processes |
| Renderer determinism | PASS | byte-identical across 3 processes; lexical, deny-list and vendor-name checks |
| Adversarial fixtures | PASS | E3 87/87 `invalid_output`, nothing rendered, exact call counts (in-memory store; see `EVALUATION-RESULTS.md`) |
| Injection evaluation | PASS (offline) | 44/44 synthetic checks; the live injection probe has not received model output (gate not passed) |
| Persistence integrity | PASS | one active session per `(request_key, generation)` under concurrency; forward-only lifecycle; immutable attempts, assessments, claims and packets; atomic terminal transaction; dead-session recovery; reaped job makes 0 calls |
| API integration | PASS | 54 API tests: consent, idempotency, polling, errors, cancellation, packet, audit, run scoping, 0 provider calls from the API |
| Worker/orchestration | PASS | F1–F12; deadline, cutoff, retry, repair and request caps; `internal_error` on renderer failure; job status mapping |
| Provider neutrality | PASS | vendor names only in the Gemini adapter, configuration, disclosure, settings default and docs; renderer and UI strings are vendor-free (tested); no provider branching outside the frozen fake ↔ `not_applicable` consent rule |
| Security audit | PASS | key is environment-only (`SecretStr`), never logged, persisted, keyed, packeted, audited or returned (tests); no key-like string in the tree; sanitized provider errors; audit escapes raw output as data; renderer accepts only passed validation results; request-identity mismatch fails closed with 0 calls |
| Frontend | PASS | 45/45 tests, typecheck, eslint (0 problems in `src`), production build |
| Gemini synthetic conformance | PASS (offline) | CG1, CG2, CG8; adapter suite 101 tests (mock transport, 1 HTTP request per `generate()`) |
| Gemini live conformance | **NOT PASSED — no usable model output** | Two live attempts on `gemini-3.8-flash` (2026-12-01): `503` model capacity, then free-tier `429`. CG3–CG7, CG9 and the injection probe have not been evaluated. `GEMINI_CONFORMED_TUPLES` is empty, so `AETHER_LLM_PROVIDER=gemini` fails fast |
| Documentation | PASS | this file, `EVALUATION-RESULTS.md`, C8A and RESOLUTION §R amendments, `RENDERER.md`, `FRONTEND.md` |

## Known limitations

- **Gemini is not usable yet.** The credential is configured, but CG3–CG7, CG9, the injection probe and the whole E4 evaluation (unsupported claims, pass rate, required content, adequacy) have not received usable model output. Until the gate passes, the configuration fails fast with `provider_not_conformed`.
- **Candidate models (2026-12-01, one probe each; no production switch; recorded in `GEMINI-CONFORMANCE.md`).**
  - `gemini-3.6-flash` reached the model through the existing adapter but returned `503` (high demand). Its `analyst.v2` generation and validation remain unverified.
  - `gemini-3.5-flash-lite` rejected the exact `analyst.v2` schema with `400` (too many constraint states for serving). It is unsuitable under the frozen contract; the contract was not changed to accommodate it.
  - Gemini Decision 1 scores fixed options and does not generate text, so it is not a replacement for the generative `analyst.v2` role.
- **E3 store scope.** The full adversarial catalogue runs through the production orchestrator against the in-memory `SessionStore` port. The PostgreSQL store is covered by representative sessions in the integration suites, not by every fixture.
- **Plain text in open string facts is not rejected by the packet builder.** Hygiene rejects markup and control characters only (C8A §3.3), and the facts are server-written Phase 2 values. The validator and renderer defences are verified; model behaviour is not, until the live probe runs.
- **Cached v1 assessments.** The renderer version is not in the request key (C8A §10), so a completed `analyst.render.v1` session would still be returned for an identical request. v1 assessments existed only in the throw-away test database and the earlier frontend fixtures (recaptured as v2). The local development database was migrated to `0003_phase3_analyst` on 2026-12-01 and holds no analyst assessments.
- **Migration step.** Before using the analyst against an existing local database, run `uv run alembic upgrade head` to apply the additive `0003_phase3_analyst` migration.
- **No regeneration.** `generation` is fixed at 1. `invalid_output` is final for a request; only `failed` sessions can be retried.
- **Frontend tests do not render React.** The node tests cover analyst logic, parsing, polling, gating and source-level guards. The Stage 9/10 UI has not been exercised in a browser in these stages.
- **MVP boundary.** Single user, bound to 127.0.0.1, no authentication. The Gemini free tier may use the data sent: the disclosure says so, and the operator must send only evidence they are content to share (e.g. public demonstration AOIs).

## Live Gemini gate: remaining steps

This is a separate, explicit step. It is not part of this release candidate.

1. Keep `AETHER_LLM_API_KEY` only in the gitignored `apps/api/.env`, never in a committed file. The gate uses synthetic packets only. It spaces independent units 12 s apart, honours `Retry-After`, and aborts when CG3 gets no output or two consecutive units get none.
   ```
   cd apps/api && set -a && . ./.env && set +a
   AETHER_LLM_LIVE_GATE=1 AETHER_LLM_GATE_RECORD=/tmp/gate.json \
     uv run pytest -m live_llm tests/integration/test_live_gemini_conformance.py
   ```
2. If CG3–CG9 and the injection probe pass:
   - record the sanitized results in `GEMINI-CONFORMANCE.md`;
   - add the exact tuple (SDK 3.6.1, `gemini-3.8-flash`, `interactions.v1`, schema sha256 `e9801fd5…`, `provider.gemini.v1`, the model config, tier `free`) to `GEMINI_CONFORMED_TUPLES`, as a reviewed change.
3. Then the owner runs E4 with explicit consent, on public demonstration AOIs only:
   - every evaluation packet × 3 generations, plus the E4 injection probe;
   - review every rendered claim against the §6 rubric;
   - record the numbers in `docs/phase-3/EVALUATION.md` (protocol §7).
4. Phase 3.0 passes when every §5 threshold is met. Any change to the model, adapter, prompt or policy re-runs E4.
