# Analyst persistence and worker execution (Phase 3, Stage 6)

Stage 6 makes the Stage 5 orchestrator durable. The worker gets its provider from `AETHER_LLM_*` (Stage 8, `PROVIDERS.md`); with none configured, or with a provider lacking a required capability, an analyst job fails closed (`internal_error`) with zero provider calls. Migration 0003 was amended in place at the Stage 8 gate (pre-release, V-4) to rename `llm_tier` to `provider_tier` and add the `provider_tier` column.

## Schema (migration `0003_phase3_analyst`)

| Table | Contents |
|---|---|
| `analyst_packets` | Canonical packet bytes keyed by their sha256 (a CHECK binds the hash to the bytes); immutable; written idempotently |
| `analyst_sessions` | Request identity (versions, prompt and response-schema hashes, provider, `provider_tier` ∈ free/paid/not_applicable, adapter, model, config, generation, request key), consent (`disclosure_version`, `provider_tier` (must equal the column), `acknowledged_at`), status, job, error, timestamps. One non-failed session per (request key, generation). A trigger allows only forward lifecycle changes and freezes terminal rows |
| `analyst_messages` | One immutable row per provider attempt: request hash, raw output (≤ 64 KiB, `raw_output_truncated`), `output_sha256` of the complete output, finish state, the validator's own result, token counts, latency, transport retries. Response fields are all null for an attempt that got no response |
| `analyst_assessments` | The exact rendered assessment bytes of a completed session and their sha256; immutable; never re-rendered |
| `claims`, `claim_evidence` | The validated claims (`cl_` IDs) with their rendered text and evidence links; `report_id` arrives in Phase 4 |

No Phase 1/2 table changes. Analyst jobs are ordinary `jobs` rows with `kind = 'analyst_turn'`, `analysis_run_id = NULL` and payload `{"analyst_session_id": …}`, so the generic queue never touches `analysis_runs`.

## Flow

- **Submit** (`services/analyst_persistence.submit_analyst`): one transaction under the request-key advisory lock. Stores the packet, then reuses an existing session if it is completed, invalid-output, or queued/running with an active job. A queued/running session whose job has already ended is first failed (`cancelled` if its job was cancelled, otherwise `interrupted`) and kept as an audit record; a new session is then created with its job.
- **Execute** (`services/analyst_job.execute`, dispatched by the worker for `analyst_turn` jobs): checks that a provider is configured and that the worker's request identity matches the session's (otherwise `internal_error` with no provider call), then runs the Stage 5 orchestrator with the worker's job deadline and a cancellation checkpoint before each provider call. Attempts are committed one by one; the terminal write is a single transaction covering the session status, error, timestamps, assessment, claims, claim evidence and the job status (completed or invalid output → job succeeded; cancelled → job cancelled; any other failure → job failed, never retried).

Tests: `tests/integration/test_analyst_persistence_db.py` (35) and `tests/integration/test_migration_0003.py` (1).
