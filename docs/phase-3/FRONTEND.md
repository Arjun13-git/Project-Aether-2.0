# Analyst frontend (Phase 3, Stage 9)

The "AI interpretation" panel implements the C8A §13 frontend contract on top of the Stage 7 API. It presents the analyst as an interpretation layer: **Aether measurements → evidence → AI interpretation**. It computes, formats and infers nothing. Every analyst sentence is the server's rendered text (`analyst.render.v2`), every count is an API field shown verbatim, and it never talks to a model provider.

## Where it appears

- **Change analyses.** A separate, collapsible panel (`AnalystPanel`) below the deterministic change panels. The deterministic panels are unchanged. Snapshot runs show no analyst panel; the API reports them as `analysis_type_not_supported`.
- **Event inspector.** For a selected change event, the validated AI claims for that event (matched by its evidence ID) appear under "AI interpretation", below the unchanged deterministic block.

## Flow

| Step | API | UI |
|---|---|---|
| Preflight | `GET /analyses/{id}/analyst/preflight` | Availability or the server reason. Evidence scope per kind as returned; no totals are computed. Events `returned of total` and the server's truncation flag (event cap). Blocking-limitation codes. Provider, model and tier as metadata. The frozen disclosure text verbatim |
| Consent | `POST /analyses/{id}/analyst` | Native checkbox. The send button stays disabled until the disclosure is acknowledged. Body exactly `{"consent": {"disclosure_version", "acknowledged": true}}`; the server owns `provider_tier` and `acknowledged_at` |
| Status | `GET /analyst/sessions/{sid}` | One poll every 2 s, one timer at a time, stopping on `completed` / `invalid_output` / `failed` and on unmount. Gives up after 5 consecutive errors |
| Result | `GET /analyst/sessions/{sid}/assessment` | The stored `canonical_json`, parsed and shown in server order: banner, run status, blocking limitations, truncation notice, summary, findings, events, limitations, unanswered, disclaimers. Its sha256 is re-checked in the browser, and a mismatch is not shown. Provenance: origin, provider, model, tier, model version, generation time, packet and assessment hashes, versions, and links to the packet and audit JSON |
| Reload | `GET /analyses/{id}/analyst` | The newest session of the run is recovered; polling resumes if it is still queued or running |

The panel has these states:
- **`invalid_output`:** "The analyst could not produce an evidence-backed answer." plus the failed check codes. No partial output. Final, since regeneration is reserved.
- **`failed`:** "The analyst is unavailable" plus the public reason code, and a retry that sends a new request with a fresh acknowledgement.
- **Cancellation:** `failed` with code `cancelled`.

API errors map to safe text by status and code: 4xx shows the server's code; 5xx, network failure and timeout (15 s) show fixed text. Stack traces, raw provider errors and keys are never displayed.

## Provider neutrality

Components are generic (`AnalystPanel`, `AnalystPreflight`, `AnalystSessionStatus`, `AnalystAssessment`). Provider, tier and model are displayed as metadata; no behaviour branches on them. A test guards this.

## Accessibility and layout

The UI uses native buttons and a native checkbox with a label. The send button is described by the gate message, which is a live region. Status updates use `role="status"`; errors, failures and blocking limitations use `role="alert"`, and blocking limitations are labelled in text, not by colour alone. The collapsible panel exposes `aria-expanded` and has visible focus outlines.

Below the `lg` breakpoint the workspace columns stack (workflow → map → results). The desktop layout is unchanged.

## Files and tests

- **Logic:** `apps/web/src/lib/analyst.ts` (types, strict parsers, consent body, views, submit gate, poller); client functions in `src/lib/api.ts` (`analystApi`, `analystCall`).
- **Components:** `src/components/Analyst*.tsx`; integration in `ChangePanel.tsx`; responsive classes in `Workspace.tsx`.
- **Tests:** `src/lib/analyst.test.ts` (24).
- **Fixtures:** `src/lib/__fixtures__/analyst/` (27 real API responses) are captured by `scripts/fixtures/capture_analyst_fixtures.py`. It uses the real FastAPI app, worker and `provider.fake.v1` on the synthetic change worlds, against the test database only. The Gemini free-tier preflight fixture uses the real adapter with a placeholder key and a transport that fails on any request; preflight makes none.

**Contract alignment (Stage 10, C8A §13 as amended; `PHASE-3-RESOLUTION.md` §R).**
- The evidence scope shows `evidence_counts` per kind exactly as returned, with no client-side total.
- The send control is provider-neutral.
- The client polls the session, not the job.
- The banner is the provider-neutral `analyst.render.v2` text, produced by the server; the UI never rewrites server text.
