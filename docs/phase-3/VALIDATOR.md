# Analyst output schema and validator (Phase 3, Stage 3)

Stage 3 implements the `analyst.v2` output schema and `analyst.validator.v2`. There is still no model call, provider, prompt, repair execution, renderer, persistence, API, job or UI.

| Module | Role |
|---|---|
| `aether/analyst/schema.py` | Strict Pydantic models (`AnalystAnswer`, `Claim`, `Unanswered`), the frozen vocabularies, limits and the exported production JSON Schema |
| `aether/analyst/validator.py` | `validate(packet, raw_text, finish_state, scope=None) -> ValidationResult` |
| `aether/analyst/versions.py` | `VALIDATOR_VERSION = "analyst.validator.v2"`, `ANALYST_V2_SCHEMA_SHA256` (pinned sha256 of the canonical schema bytes) |

## Output contract

The model returns one JSON object with exactly `contract`, `packet_sha256`, `claims`, `caveat_codes` and `unanswered`. Every key is required (nullable where the contract allows), no other key is accepted, and there is no free-text field: every string is an enumerated value, an evidence ID (`ev_` + 32 hex) or the packet hash. Limits: raw response ≤ 32 KiB, 1–40 claims, 1–4 unique evidence IDs per claim, ≤ 16 unique caveat codes, ≤ 10 unanswered items with unique topics.

## Validation stages

| Stage | Rules | Runs when | After a failure |
|---|---|---|---|
| A — envelope | P0 provider finish state | always | stop |
| B — raw / parse | S1 size, S2 exactly one JSON object (no duplicate keys, no NaN/Infinity, no trailing content) | A passed | stop |
| C — structure | S3 required keys, JSON types, array bounds, duplicates | B passed | skip E |
| D — integrity | I1 unknown fields, I2 vocabulary, I3 identifier patterns, S4 packet hash, G2 evidence scope, G5i category override / unsupported comparison | B passed, even if C failed | — |
| E — semantic | G1, G3 evidence kinds, G4 required measurements, G5 parameters, G6 sections and duplicates, G7 caveats, G8 truncation notice, G9 outcome statement | C and D passed | — |

Stage D only inspects values that are present and have the expected JSON type; nothing is coerced. A structural defect therefore never hides an integrity violation.

**Failure classes.** Each of the 34 codes has exactly one class. The 12 integrity codes (`provider_blocked`, `unknown_field`, `value_outside_vocabulary`, `contract_mismatch`, `invalid_identifier`, `packet_mismatch`, `unknown_evidence`, `out_of_run_evidence`, `out_of_aoi_evidence`, `not_in_packet`, `category_mismatch`, `comparison_not_supported`) are never repaired. The 22 other codes are repairable once. Stage 3 only classifies; it does not execute repairs.

**Evidence scope.** An evidence ID is accepted only if it is in the session packet. For IDs outside it, an optional read-only `ScopeOracle` supplied by the caller chooses the diagnostic code (another run, another AOI, cut by the event cap); without one, the code is `unknown_evidence`. All four are integrity failures, so the oracle never changes the outcome. The validator itself performs no database, network or file access.

## Tests

`tests/unit/test_analyst_validator.py` (128 tests) with `tests/analyst_validator_fixtures.py`: 87 adversarial fixtures in categories A1–A24 (each ≥ 3), valid answers for five packet shapes (completed, truncated, exact-cap, no comparison, blocking limitation), stage-order tests, class and provider-call expectations, determinism in and across processes, the pinned schema hash, and agreement between the staged walk and the strict Pydantic model.
