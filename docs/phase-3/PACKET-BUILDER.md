# Analyst evidence packet (Phase 3, Stage 2)

The future AI analyst will receive exactly one thing: a deterministic **evidence packet** (`analyst.packet.v2`) built from one change run. Stage 2 implements only that builder. There is no model call, provider, validator, API endpoint, job or UI yet, and nothing is persisted.

| Module | Role |
|---|---|
| `aether/analyst/versions.py` | Phase 3 version identifiers carried by the packet (`analyst.packet.v2`, `analyst.v2`, `analyst.vocab.v1`, task `run_assessment`). Separate from `aether.science`; Phase 1/2 version maps are not touched |
| `aether/analyst/canonical.py` | Canonical JSON: sorted keys, `,`/`:` separators, ASCII, shortest round-trip floats, NaN/±Inf and non-JSON types rejected; sha256 of those bytes |
| `aether/analyst/packet.py` | Pure builder: eligibility, grounding checks, fact allow-list, event selection, combined limitations, fixed vocabulary, text hygiene, size cap |
| `aether/analyst/packet_source.py` | Read-only loader (`READ ONLY` transaction) selecting only the columns the builder uses; `build_analyst_packet(engine, run_id)` |

## Behaviour

- **Eligible:** `type = change`, `status = succeeded`, any outcome (`completed`, `insufficient_observations`, `insufficient_coverage`, `coregistration_failed`). Snapshot runs → `analysis_type_not_supported`; queued/running → `analysis_not_completed`; failed/cancelled or no outcome → `analysis_not_eligible`. Eligibility is checked before any evidence is read.
- **Evidence:** the run's `coverage_statistic`, `coregistration_check`, `change_summary`, `index_statistic` and `change_event` evidence, plus the AOI's `aoi_measurement`. `scene_metadata` and `catalog_query` are never included. Facts are copied from a fixed per-kind allow-list; everything else (geometry, AOI name, STAC/observation IDs, grid hashes, EPSG, artifacts, notes, the co-registration `gate` string) is omitted.
- **Grounding (fail closed):** evidence of another run, AOI or project, unexpected kinds, orphan or duplicate records, denominators outside their evidence, outcome mismatches, a change-event count that disagrees with the change summary, categories outside the C5 vocabulary, invalid bands, unregistered or mis-flagged limitations, non-finite or inconsistent measurements → `packet_build_rejected` with a `reason`.
- **Events:** largest `event_area` first, ties by `event_label`; at most 20. `events_total`, `events_returned` and `events_truncated` state whether the packet holds every event (Davis: 20 of 28, truncated; Alviso: 20 of 20, not truncated).
- **Text hygiene:** every packet string (keys included) must be ≤ 500 characters with no control characters, `<`, `>`, backticks, `{{` or `}}`; otherwise `packet_build_rejected`. Packets over 256 KiB → `packet_too_large`.
- **Unavailable values** stay `null` with their reason; they are never 0.

## Tests

- `tests/unit/test_analyst_packet.py` (pure, 89 tests) with synthetic and adversarial fixtures in `tests/analyst_packet_fixtures.py`, including separate-process builds under different `PYTHONHASHSEED` values.
- `tests/integration/test_analyst_packet_db.py` (PostGIS, 14 tests): packets built from change runs persisted by the real Phase 2 pipeline for every outcome; repeated builds are byte-identical and leave all evidence, measurements and runs unchanged.
