# CV Stage C: deterministic, model-free core

**Date:** 2026-12-05 · **ADR:** ADR-025 (Accepted 2026-12-05) · **Flag:** `AETHER_CV_DETECTION_ENABLED` (default `false`)

> **Stage C is an engineering integration layer and does not establish real-world object-detection accuracy.**
>
> **No real VHR imagery, detector weights, or trained model are included in Stage C.**

Stage C builds the deterministic plumbing a real detector will later plug into:
- the source boundary;
- the vendor-neutral detector interface;
- postprocessing, A/B matching, CV ↔ spectral fusion;
- the evidence model and persistence.

Every input in this stage is synthetic. The imagery is a seeded texture, every item ID starts with `synthetic:`, and the only detector is a scripted fake. All CV evidence carries `cv_model_not_evaluated`, `cv_synthetic_source` and `cv_synthetic_detector`. Nothing here may be read as a statement about RF-DETR, NAIP or any real place.

## Contracts (frozen; rev. 2026-12-05, pre-implementation)

| Contract | Document |
|---|---|
| `cv.source.v1` | `CV-SOURCE-CONTRACT.md` |
| `cv.detector.v1` | `CV-DETECTOR-CONTRACT.md` |
| `cv.postprocess.v1` | `CV-POSTPROCESS-CONTRACT.md` |
| `cv.match.v2` (incl. `cv.register.v2`; Stage C.1) | `CV-MATCH-CONTRACT.md` (superseded v1 text: `CV-MATCH-CONTRACT-v1.md`, historical only) |
| `cv.fusion.v1` | `CV-FUSION-CONTRACT.md` |
| `cv.eval.v1` | `CV-EVALUATION-PROTOCOL.md` |

Each contract has a revision log. The Stage C amendments add precision and relax nothing:
- vendor-neutral `model_sha256`;
- the synthetic source and its marking;
- explicit drop-reason codes;
- `window_identity` in detection IDs;
- the registration sign convention;
- content-hash IDs for matches and fusion records;
- cross-CRS matching in A's CRS;
- exact fusion predicates.

## Code (`apps/api/src/aether/cv/`)

| Module | Role |
|---|---|
| `versions.py` | Contract versions and every untuned, versioned parameter |
| `canonical.py` | Canonical JSON (sorted, compact, UTF-8, no NaN) and content IDs |
| `errors.py` | `CvRefused` with a closed set of `cv_*` codes |
| `source.py` | `cv.source.v1` admissibility in a fixed order, window read, inspectable mask. Refuses Sentinel-2 first |
| `detector.py` | Frozen civilian vocabulary, `DetectorIdentity`, `Detector` protocol, tiling, input tensor, `FakeDetector` |
| `postprocess.py` | Steps 0–9: validation, clip, core assignment, vocabulary, floor, size, inspectability, class-wise suppression, flags, tiers, IDs |
| `match.py` | Translation-only registration with the post-shift agreement gate (`cv.register.v2`, Stage C.1; was v1), greedy one-to-one matching, unmatched classification |
| `fusion.py` | Temporal semantics, CRS handling, `within` / `overlaps` / `near_boundary` / `outside` / `geometry_invalid`, analysed status |
| `registry.py` | CV evidence kinds and origins, limitation and quantity registries, kept **separate** from the Phase registry |
| `evidence.py` | Deterministic evidence drafts and their validation |
| `artifacts.py` | `cv_detections.gpkg` (same proven settings as `change_events.gpkg`, separate file) |
| `pipeline.py` | Pure end-to-end functions and request keys |
| `persistence.py` | Flag-gated, idempotent, atomic persistence; read-only loader for Phase 2 change runs |
| `claims_policy.py` | Inert CV-E3 boundary: prohibited wording and the no-promotion rule for `origin` |

**Fake detector.**
- One fake *model* holds a script per synthetic item, and its `model_sha256` covers all scripts. A and B therefore share one model identity, as comparison requires.
- It reads no pixels. Its scores are scripted numbers, never probabilities.
- Scripted window boxes are emitted by every tile they overlap, which exercises cross-tile duplicates. Tile-bound records exercise malformed, non-finite and near-duplicate inputs.

## Evidence model

| Kind | `facts.origin` | Notes |
|---|---|---|
| `cv_source_image` | `synthetic` (Stage C) / `observation` (NAIP, Stage D) | Window identity, date, CRS, bands, attribution |
| `model_detection` | `model_output` | One per reported detection; `detector_score` (uncalibrated) is its only measurement |
| `cv_detection_summary` | `model_output` | Counts, out-of-vocabulary count, inspected area/fraction (denominator `aoi_area`), tiles |
| `cv_match`, `cv_comparison_summary` | `model_output` | Status, registration status, IoU, centroid distance, counts |
| `cv_fusion`, `cv_fusion_summary` | `model_output` | Relation, analysed status, Phase 2 event referenced by `evidence_id` (category and band copied verbatim), dates and offsets |

Rules for all CV evidence:
- `confidence_band` is always `n/a` (I-14).
- Facts contain no numbers.
- Evidence and measurement IDs derive from the run's request key and the record identity, with no random UUIDs.
- Limitation codes come from the CV registry. They are not added to `aether.domain.registries.LIMITATIONS`, because the `analyst.v2` response schema derives its caveat enum from that registry.

## Database: migration `0004_cv_evidence_layer`

**Additive only.** Existing CHECKs are replaced by strict supersets:
- `evidence.kind`, plus the `analysis_run_id`-nullable list;
- `processing_runs.kind` (`cv`);
- `artifacts.kind` and its non-raster exemption;
- `measurements.unit` (`d`).

**New:**
- `cv_runs`: immutable; `request_key` UNIQUE; fusion requires `change_run_id`.
- `evidence.cv_run_id`: required exactly for CV kinds, which have `analysis_run_id = NULL`.
- Indexes `cv_runs_aoi_ix`, `cv_runs_change_run_ix`, `evidence_cv_run_ix` (partial).

**Downgrade:** removes CV rows, then restores the original constraints. It is tested up → down → up with CV data present, and Phase rows survive.

**Not stored:** no secrets, signed URLs, imagery (synthetic windows are not stored) or weights. Artifacts are only `cv_detections.json`, `cv_detections.gpkg`, `cv_matches.json` and `cv_fusion.json`, all content-addressed.

**Idempotency:** every persist call takes a transaction-scoped advisory lock on its request key. An existing key returns the existing run (`created = false`) and discards its temp files. The key hashes:
- AOI ID and geometry hash;
- window identity and acquisition date;
- detector identity, including `model_sha256`;
- all contract versions and parameters.

Comparison keys hash both input keys. Fusion keys hash the CV input key, the change run ID with its idempotency key, and the period. No key includes a timestamp or secret.

## Evaluation results (Stage C)

### CV-E1: contract conformance

`tests/unit/test_cv_core.py` (100 tests) and `tests/integration/test_cv_persistence_db.py` (11 tests) all pass. Coverage:
- **Source refusals.** Every code, including Sentinel-2 by source, collection and item-ID pattern, and 10 m, 0.3 m and 1.0 m GSD.
- **Signed hrefs.** Query strings are stripped.
- **Tiling and cores.** Exact origins and core bounds.
- **Vocabulary.** All 26 excluded class names, user-defined names and duplicate indices refuse the model at load.
- **Postprocess.** Exact drop counts per reason, exact quantised boxes and flags, NMS near-duplicate and exact-tie behaviour, half-even quantisation, content-derived IDs (a different georeference gives different IDs), canonical JSON, native and display geometry, NAD83 source, the cap.
- **Evidence.** Kinds, origins, mandatory limitations, no confidence band. The validator rejects origin promotion, numbers in facts, bands and Phase limitation codes.
- **Matching.** Exact statuses for failed and registered registration, one-to-one, deterministic IDs, unassessable paths (CRS differs, no texture), every precondition code.
- **Fusion.**
  - Every relation, including an event that erodes to empty, which is never `within`.
  - Invalid event geometry gives `geometry_invalid` with no repair.
  - Analysed status.
  - Temporal offsets: 321 days before is within the bound; 382 days is blocked; the crossing rule.
  - Every precondition code; mandatory limitations; A ↔ period A and B ↔ period B.
- **Persistence.** Atomic run, evidence IDs equal to the drafts, idempotency, input links, fusion against a real persisted Phase 2 change run, immutability triggers, constraint rejections, `GET /api/v1/evidence/{id}` for CV evidence, migration down/up, flag off refuses before any write.

### CV-E2: determinism

`tests/unit/test_cv_determinism.py` runs the full synthetic scenario (detect A and B, compare, fuse, write GeoPackage, build evidence) in 3 fresh processes (`PYTHONHASHSEED=random`) and twice in-process. All five surfaces and the request keys are byte-identical.

Stage C values, recorded under `cv.match.v1` / `cv.register.v1`, are historical. The current (`v2`) values are in "Stage C.1" below.

| Surface | sha256 under `cv.match.v1` (this platform; scikit-image 0.26, pyogrio 0.13.0 / GDAL 3.12.4) |
|---|---|
| `cv_detections.json` | `c03cb68b801964f4e4edf2dac15fd826584afa71b1a2cfc81ed3b2c4511b4683` |
| `cv_detections.gpkg` | `0b3f89b7e5c9b6d793ff476a7d4c39d103c6403faad9d9a2db4bfe646ab47c5f` |
| `cv_matches.json` | `25557d3b0941d18e92aac99975856729c6a74a50a12dfa572b1ba44c7dabe756` |
| `cv_fusion.json` | `cbc76f98c89177596d313458a32651ed2dead4aade35b1d0693bb953fb3876cb` |
| evidence bundle | `f35ddd88496de9707970bd16b6b31a2519edfd68cf008dd112fb14a95645cc55` |

Identity in the database holds per request key: persisting the same request again returns the same run and adds no rows.

### CV-E3: refusal and analyst-boundary infrastructure

- Every refusal path returns exactly one registered `cv_*` code (CV-E1 above).
- `claims_policy.py` is inert and not imported at runtime. It fixes, as tested data, the wording a future consumer must never produce from `model_output`: ground truth, causal explanation, probability or confidence, verified identity, quality or "best". 14 adversarial phrasings are flagged; every contract-permitted rendering passes; `model_output` can never be promoted to `observation`, `ground_truth`, `verified` or `measurement`.
- `analyst.v2` is isolated:
  - no file under `aether/analyst/` references `aether.cv` or `model_detection`;
  - `CAVEAT_CODES` contains no `cv_` code;
  - the `analyst.v2` packet for a real change run is **byte-identical** before and after CV evidence is persisted for the same AOI (DB test).

### Regression

| Check | Result |
|---|---|
| Phase 1 `repro_check` | 6/6 runs bitwise-identical, 8/8 measured artifacts each (48/48) |
| Phase 2 `repro_change_check` | 2/2 runs identical |
| Full backend suite | (Stage C) 1,145 passed, 2 skipped, 1 deselected (opt-in live tests), 0 failed; includes 112 CV tests and 684 analyst-selected tests. Stage C.1: see below |
| Frontend | 45/45 tests, typecheck, build; `eslint src` 0 problems |
| Lint/types | ruff check and format clean; mypy clean (93 files) |
| Licences | `licence_report.py --fail-on-denied`: 0 unknown, 0 denied; **no dependency added** |

## Known limitations and the remaining blocker

1. **Registration gate: resolved in Stage C.1** (`cv.match.v2` / `cv.register.v2`; see "Stage C.1" below). The v1 gate on the raw phase-correlation error could never pass. v2 gates on post-shift agreement with an **untuned** threshold that is not scientifically validated; CV-E4 must evaluate it.
2. **Synthetic only.** The NAIP STAC adapter, href allow-list, SAS signing, FSA licence condition S-L1, ONNX Runtime and the RF-DETR export are Stage D/E.
3. **Unmatched low-score search is O(n·m) per comparison.** It is bounded by the 5,000-detection cap. Candidate generation uses an STRtree.
4. **No CV API, worker job or UI** (Stage F). CV evidence is reachable only by ID through the generic evidence endpoint.
5. **Infrastructure note.** During Stage C the local Docker bridge network could not start after a kernel upgrade (running 6.18.59, modules for 6.18.66). Tests ran against the same Postgres image and volume on host networking, bound to 127.0.0.1. After a reboot (6.18.66), Stage C.1 ran on the normal `aether-db-1` container.

## Deferred (not in Stage C)

- RF-DETR, ONNX Runtime, PyTorch: no dependency added.
- NAIP and any real VHR imagery; training; CV-E4.
- `analyst.v3`, CV claim types, CV renderer templates, CV analyst API or UI.

## Stage C.1: registration-gate repair and temporal-semantics audit (2026-12-05)

### Diagnostic (scikit-image 0.26.0, synthetic CV world, green band, 564 × 566 px window)

| Input pair | `phase_cross_correlation` shift | raw `error` (phase norm.) | raw `error` (`normalization=None`, not used) | post-shift Pearson r |
|---|---|---|---|---|
| A vs A (identical) | (0, 0) | **1.0** | — | 1.000 |
| A vs B (true content shift +2 rows, +3 cols) | (−2, −3), i.e. (1.8, −1.2) m | **1.0** | 0.0143 | 1.000 at s = (2, 3); 0.696 unregistered |
| A vs unrelated texture | (0, 22.5) px | **1.0** | — | −0.008 |
| A vs B with a wrong shift (s off by (5, 5) / (−4, −6) / (10, 10) px) | stubbed | (not computed) | — | 0.244 / 0.229 / −0.021 |
| A vs B = 0.3 × shifted A + 0.7 × unrelated | (−2, −3) found | 1.0 | — | 0.398 |

**Findings:**
1. **Function and arguments.** v1 called `skimage.registration.phase_cross_correlation(A, B, upsample_factor=10)`, default `normalization="phase"`.
2. **What the error means.** In 0.26 it is `1 − |CC_max|² / (E_A · E_B)`, where `CC_max` comes from the unit-magnitude (phase-normalised) cross-power spectrum and `E` are raw image energies. For image-scale inputs it is 1.0 to machine precision.
3. **No discrimination.** It is 1.0 for identical, correctly shifted and unrelated inputs, and does not change between correct and incorrect registration.
4. **No empirical basis.** The repository contains no justification for 0.30; the value was carried into `cv.match.v1` as a parameter.
5. **Conflict with C-02.** It contradicts the Phase 2 C-02 interpretation (2026-11-09) that the same raw value is a diagnostic and not a quality score.
6. **How v1 used it.** As a hard pass/fail criterion, which made `registered` and `present_in_both` unreachable.

**Defect confirmed.**

### Repair: `cv.match.v2` / `cv.register.v2`

| Item | v1 | v2 |
|---|---|---|
| Gate metric | raw phase-correlation `error` | Pearson r of the green band, A vs B shifted by the estimated whole-pixel shift, over jointly valid **unfilled** pixels (`pearson_r.green.int_shift.v1`) |
| Threshold | `error ≤ 0.30` | `r ≥ 1/2`, exact integer decision; **untuned** |
| Support | window ≥ 256², valid ≥ 0.80 (pre-shift only) | pre-shift as v1, **plus** post-shift overlap ≥ 256 per dimension and jointly valid ≥ 4/5 (exact) |
| Failure modes | `failed` (shift_or_error), `unassessable` (5 reasons) | closed sets. `failed`: `shift_exceeds_bound`, `agreement_below_threshold`. `unassessable`: v1 reasons + `agreement_support_insufficient`, `agreement_input_invalid`, `agreement_no_texture`, `agreement_non_finite` |
| Raw error | gate | recorded diagnostic only (`error_role = diagnostic_only`, null if non-finite) |
| New measurements | — | `cv_reg_agreement` (1), `cv_reg_agreement_support` (count) |

Phase 2 (`aether/geo/coreg.py`, C-01/C-02/C-03, `coreg.phase_corr.v1`) is untouched. Fusion is unchanged: it only passes on the comparison's registration limitation, as before.

**Threshold honesty.** On the synthetic world:
- correct registration gives r = 1.000;
- gross misregistration (≥ 4 px) gives r ≤ 0.25;
- unrelated images give r ≈ 0.

Any threshold in roughly (0.25, 0.97) separates those cases equally, so **the synthetic data does not determine the value**. 1/2 is a round engineering default, recorded as `untuned: true`. It is not validated. CV-E4 step 3 (`CV-EVALUATION-PROTOCOL.md`) is the required real-data evaluation. Limitations are listed in `CV-MATCH-CONTRACT.md` §3.5:
- texture-scale dependence: a 3 px error passes on the σ = 3 px synthetic texture;
- periodic scenes;
- whole-pixel evaluation;
- single band.

### Tests added (`tests/unit/test_cv_register_v2.py`, 38; plus 4 in `test_cv_core.py` and 1 DB test)

| Category | Tests |
|---|---|
| Defect pinned | raw error = 1.0 for identical/shifted/unrelated; error ∈ {0, 0.3, 1, 1e6, NaN} never gates; NaN recorded as null |
| Positive | known shift recovered, (1.8, −1.2) m and r = 1.0; aligned pair; nodata excluded from support (not filled) |
| Negative | 3 deliberately wrong shifts within 12 m fail `agreement_below_threshold`; shift > 12 m fails before agreement; 6 unrelated seeds never register; poorly matching mixes (0.3, 0.2) fail although the shift is found, 0.4 passes |
| Support/degeneracy | overlap < 256; support exactly 4/5 passes and one pixel less fails; constant A, B or both → `agreement_no_texture`; near-constant with independent noise fails; NaN/Inf excluded from support, > 20 % → insufficient; non-integer/negative/out-of-range → `agreement_input_invalid` |
| Threshold | r exactly 1/2 passes (integer construction); above (0.5345) passes; below (0.4472) fails; integer decision at ±1 around the boundary, including 10²⁰-scale integers |
| Reproducibility | registration canonical bytes identical across repeats and fresh admission; failing output identical; CV-E2 runner now also hashes one passing and one failing registration |
| Temporal | 366 days allowed / 367 blocked; comparison with a 736-day A–B gap is accepted (no A–B bound) |
| Fusion | a registered pair inherits no registration limitation; a failed pair carries `cv_pair_not_registered` on every record; relations stay spatial only |
| DB | comparison run persists `cv.match.v2` / `cv.register.v2`, no `reg_max_error`, `cv_reg_agreement` and its support, `cv_reg_error` still recorded |

### CV-E2 hashes under v2 (3 fresh processes + 2 in-process, byte-identical)

| Surface | sha256 |
|---|---|
| `cv_detections.json` | `2f6d058b4eda141f5122936b63fe7a3834fff52c94e328786701f7a205b36ff5` |
| `cv_detections.gpkg` | `0b3f89b7e5c9b6d793ff476a7d4c39d103c6403faad9d9a2db4bfe646ab47c5f` (**unchanged from v1**) |
| `cv_matches.json` | `f06536c2153895cc169e4734af4debd8ef8becd1479e9a5a88fcda1f0be97617` |
| `cv_fusion.json` | `eadc8b00822f228f4d05fa0561a0bbc9b43756673a54fba94426b3533c092e71` |
| evidence bundle | `e9bb21f27db41ca9ef067f248fe5cb10accf19267fc7158dc8f69195c1503283` |
| registration (pass) | `f72b25b9e07667b3718d0900cf72cde68ab762c5958688089b4af25549acaf21` |
| registration (fail) | `14535ce02fa214d10ad4640470a061c15133438832b138e802aa016bfbe96c53` |

Detection IDs and the GeoPackage are unchanged. `cv_detections.json` and the request keys change only because they record the full CV contract-version set (`match`, `register`). Runs recorded under v1 stay attributable via their stored `versions` and `CV-MATCH-CONTRACT-v1.md`.

### Temporal-semantics audit (no change made)

- **`cv.match` §1** (v1 and v2): the A–B gap is **not bounded**; the 366-day bound "applies between each NAIP date and its associated Sentinel-2 period".
- **`cv.source.v1` §6:** records the acquisition date only. How it relates to S2 periods is defined only in `cv.fusion.v1` §3.
- **`cv.fusion.v1` §3:**
  - a detection run is associated with one requested period;
  - a comparison associates image A with period A and image B with period B;
  - any associated offset > 366 days blocks fusion;
  - plus the crossing rule: `naip_a ≤ s2_b.start` and `naip_b ≥ s2_a.end`.
- **Implementation:** `fusion._blocked` enforces exactly that. `match.check_comparable` enforces only `date_A < date_B`.
- **Origin of the wording.** The "A–B comparison limit" phrasing appears only in the Stage C brief's summary of `cv.match` (§9). The approved decision brief (§10) framed the bound as "temporal offset relative to Sentinel-2", and the frozen, accepted contracts state it unambiguously.

**Result: Option B** (VHR A ↔ S2 period A and VHR B ↔ S2 period B), plus the crossing rule. This is coherent for three reasons:
- the bound limits how far a VHR date may sit from the spectral period it is spatially compared with, which is the only place two sensors' dates meet;
- the VHR A ↔ VHR B comparison is detection bookkeeping that records both dates and never claims change;
- a 366-day A–B bound would make NAIP comparisons (2–3-year state cycles) impossible in most states.

The bound is inclusive: 366 is allowed, 367 is blocked (now pinned by a test).

### Stage C.1 regression

| Check | Result |
|---|---|
| CV tests | 154 passed (142 unit/determinism + 12 DB) |
| Full backend suite (with PostGIS) | 1,187 passed, 2 skipped, 1 deselected (opt-in live tests), 0 failed |
| Analyst-selected | 684 passed, 2 skipped |
| Phase 1 `repro_check` | 6/6 runs bitwise-identical, 48/48 measured artifacts |
| Phase 2 `repro_change_check` | 2/2 runs identical |
| Frontend | 45/45 tests; typecheck, build, `eslint src` clean |
| Lint/types | ruff check and format clean (162 files); mypy clean (93 files) |
| Licences | 0 unknown, 0 denied; no dependency or lock-file change |
| Frozen paths | zero diff under `aether/analyst`, `geo`, `services`, `evidence`, `jobs`, `db`, `domain`, `science.py`, migrations 0001–0004 and `apps/web` |
