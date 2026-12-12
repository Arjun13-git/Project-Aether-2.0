# CV evaluation protocol (`cv.eval.v2`): CV-E1 to CV-E4

**Status:** Frozen, v2 (2026-12-12; supersedes `cv.eval.v1`, whose text is kept unchanged in `CV-EVALUATION-PROTOCOL-v1.md`; see Revision log) · **Implementation:** Stage C (deterministic, model-free core; synthetic only) · **Governing ADR:** ADR-025 (Accepted 2026-12-05)

## 0. Claim policy

- **Before an accepted CV-E4 record exists for a given `model_sha256`,** every CV output is engineering and model evidence only. It carries `cv_model_not_evaluated`. No UI, report or analyst text may state or imply how well the detector performs.
- **After CV-E4,** the only quality statements allowed are the measured numbers. Each is stated with its dataset version, split, class, threshold, IoU criterion and model identity. Results never generalise beyond the evaluated GSD, region and years (`cv_evaluation_scope`).
- No accuracy target is set here, because no requirement justifies one. **Owner decision 2026-12-12:** CV-E4 is an objective measurement and reporting gate with no pass/fail threshold; the measured metrics are reported as they are. If the owner wants an acceptance threshold, it must be recorded with a date in this file **before** the test split is first evaluated. A threshold set afterwards is invalid.

## 1. CV-E1: contract and unit conformance (synthetic only; CI)

These tests use synthetic imagery and a fake detector that returns scripted raw outputs. Golden tests cover:
- **Tiling:** origins, anchoring, padding, core assignment, skip rule.
- **Quantisation and identity.**
- **Each postprocess step:** each filter, suppression with exact-integer IoU, ties, flags, cap.
- **Registration** (`cv.register.v2`): registered, failed and unassessable on synthetic shifted textures. This covers:
  - the raw phase-correlation error being non-gating;
  - correct, wrong-shift, unrelated and poorly matching pairs;
  - support, constant-image and non-finite handling;
  - exact threshold boundaries.
- **Matching:** every status, every tie-break, the one-to-one property, and that `failed`/`unassessable` never yield `present_in_both`.
- **Fusion:** every relation, including an event with empty E⁻; analysed status; temporal offsets, bound, crossing rule and ballpark limitation.
- **Evidence schemas:** `origin` consts, no numbers in facts, required limitations.

## 2. CV-E2: determinism

- Run an identical window, ONNX model and configuration in 3 separate processes. The sha256 of `cv_detections.json`, `cv_matches.json` and `cv_fusion.json` must be byte-identical.
- **Stage C** runs it with the fake detector on the synthetic world. The canonical `cv_detections.json`, `cv_detections.gpkg`, `cv_matches.json`, `cv_fusion.json` and the CV evidence bundle (the canonical JSON of every evidence draft, excluding database UUIDs) must have identical sha256 across 3 fresh processes.
- **Stage D** adds a tiny synthetic ONNX model, generated at test time and never committed.
- **Stage E** repeats it with the served model on the evaluation images.
- **ONNX vs PyTorch export parity** (Stage E only). The maximum absolute box difference and the score difference over the validation tiles are recorded. This is informational and not a serving guarantee.

## 3. CV-E3: refusal and safety

Every refusal path returns its code with zero detections:
- a Sentinel-2 item or artifact as input;
- wrong GSD, rotated transform, wrong dtype, wrong bands;
- an AOI that is too small, too large or not within a single item;
- a disallowed href;
- a model hash mismatch;
- an out-of-vocabulary output index;
- an attempt to request a class;
- an excluded class present in a manifest (rejected at load);
- temporal crossing or excess, AOI mismatch, and model mismatch in a comparison.

A deny-list test checks that the §1 prohibited phrases in the postprocess, match and fusion contracts never appear in CV UI or report strings.

## 4. Datasets (CV-E4 prerequisites)

**Licence policy.**
- Imagery: NAIP only, after condition S-L1 is met.
- Labels: **project-owned annotations only** in v1.
- Microsoft building footprints are excluded from the training plan (licence chain unresolved; see the register).
- No dataset in an ADR-020 exclusion is used at any stage, including pretraining experiments.

**Annotation rules (`building`).**
- One axis-aligned box per roofed permanent structure, enclosing the visible roof outline.
- Boxes whose shorter side is < 4 m are marked `ignore` (neither TP nor FP).
- Attached row buildings sharing a continuous roof are one box.
- Greenhouses, tents, shipping containers, vehicles, carports without walls, solar arrays on the ground, and tanks are **not** `building`. They are tagged as hard-negative categories where present.
- Each tile is annotated by one annotator and reviewed by a second. Disagreements are resolved and logged. Agreement (box F1 at IoU 0.5 between first pass and review) is recorded.

**Splits.**
- **Geographic.** Tiles are grouped into 2 km × 2 km blocks. Whole blocks are assigned to `train`, `val` or `test`. Test blocks are separated from train and val blocks by at least one block.
- **Temporal.** The test split includes at least one NAIP year that does not appear in train or val for any block.
- **Hard negatives.** A separate `test_hard_negative` set of tiles is chosen for confusers (greenhouse complexes, parking lots, container yards, solar farms, rock outcrops, agricultural structures), with all buildings labelled.

**Manifest.** `cv_dataset_manifest.json` lists every tile with:
- item ID, window, window sha256, block ID, split;
- label file sha256, annotator and reviewer IDs (pseudonymous).

The manifest's sha256 is the **dataset version**. Labels and imagery are stored outside git (ADR-023).

## 5. CV-E4: scientific evaluation gate

### 5.0 Score domains and thresholds (new in v2)

Four quantities are kept distinct. None is tuned on `test`.

| | Name | Value | Used for |
|---|---|---|---|
| **A** | Evaluation candidate floor `τ_eval` | **0.05** (`EVAL_CANDIDATE_FLOOR_Q = 500`). Untuned; equal to the lowest selectable `τ_det` and to the lowest `τ_floor` §6 allows | The score domain of every curve: the `val` F1 curve (step 1) and the `test` precision-recall curve and AP@0.5 (step 2) |
| **B** | Validation-selected operating threshold `τ_det` | Selected on `val` only (step 1) | Frozen with its hash before `test` is read |
| **C** | Held-out test evaluation | — | Precision, recall and hard-negative false positives at the frozen `τ_det`; AP@0.5 over the domain of A |
| **D** | Production operating threshold | `τ_det` and `τ_floor` of the **implemented** `cv.postprocess` version (now 0.50 / 0.25, untuned) | Serving. `test` stays closed unless D equals the frozen B (§6) |

**Which detections build each number.**
- **Evaluation candidates (A).** The output of `cv.postprocess` steps 0–7 (validation, clipping, core ownership, class mapping, floor, size, centre inspectability, class-wise suppression), run with `τ_eval` in place of `τ_floor`. Nothing else differs from production.
- **Production detections (C, D).** The exact production postprocess, steps 0–9, at its own `τ_floor`.
- **Identity check.** Suppression is greedy by descending score and the detection cap refuses a run rather than truncating it, so the production detections are exactly the evaluation candidates with score ≥ `τ_floor`. CV-E4 checks this on every test tile and refuses (`score_domain_inconsistent`) if it fails.
- **AP@0.5** is computed over the evaluation candidates, so the curve is not truncated at the production floor. Recall below `τ_eval` is not attainable and the AP reported is "AP@0.5 over scores ≥ 0.05". Each result states the domain (`score_domain` in `cv.eval_result.v2`).
- **Precision and recall** are computed from the production detections at the frozen `τ_det`.

**Reproducibility.** A result is reproducible from, and records: the dataset manifest sha256, `model_sha256` and the full detector identity (manifest included), the runtime and session options, the preprocessing version, the decoder version, the detector contract, all CV contract versions (`versions`, including `eval`), `τ_eval`, the frozen `τ_det` and `τ_floor`, the freeze-record hash, and the hash of every test detection list. Bootstrap uses seed 0.

1. **Training** uses `train` only. Choices on `val` are model selection plus `τ_det` (rule: the value in {0.05, 0.10, …, 0.95} that maximises F1 at IoU 0.5 on `val`, computed over the evaluation candidates of §5.0 A; ties go to the higher value). The model, `τ_det` and the postprocess version are **frozen** and their hashes recorded before `test` is evaluated for the first time.
2. **Test metrics,** per class, on `test`, using the served ONNX model and the exact production postprocess:
   - precision and recall at the frozen `τ_det` from the production detections (IoU ≥ 0.5, greedy matching by score; `ignore` boxes excluded);
   - AP@0.5 (101-point interpolated, COCO-style) over the evaluation candidates (§5.0 A: scores ≥ 0.05);
   - each reported with a 95% bootstrap interval over blocks (1,000 resamples, seed 0);
   - false positives per km² on `test_hard_negative`, broken down by confuser category;
   - the same metrics restricted to the held-out year.
3. **Registration gate** (required before `cv.register.v2` is described as anything other than an untuned engineering gate; Stage C.1 follow-up). On real paired NAIP windows with independently established alignment truth (e.g. surveyed or manually digitised tie points), report:
   - the distribution of `cv_reg_agreement` for correctly aligned pairs and for pairs with known imposed offsets (e.g. 1, 2, 4, 8 m);
   - the false-pass rate: wrong offset ≥ `d_registered_m` yet `registered`;
   - the false-abort rate: correctly aligned yet `failed` or `unassessable`;
   - stratification by season difference, year gap and land-cover type, including periodic scenes such as orchards and rows of identical roofs.
   Any replacement of `reg_min_agreement` is a new `cv.register` / `cv.match` version, selected on validation pairs only.
4. **Matching** (optional; required before any matching quality statement). On paired test tiles (two NAIP years) with a labelled pair truth, report precision of `present_in_A_only` and `present_in_B_only` against labelled persistence. Without this, matching statuses stay "detection bookkeeping" only.
5. **Record** in `docs/cv/CV-EVALUATION-RESULTS.md`:
   - model ID and version, `model_sha256`, base weights sha256;
   - dataset version (manifest sha256), split counts, labelling agreement;
   - postprocess, match and fusion versions; `τ_det`; ORT version and session options; platform;
   - all metrics with intervals;
   - the date and who ran it.
6. **Acceptance.** The owner reviews the record. Acceptance links the record to `model_sha256`, so that `cv_evaluation_scope` replaces `cv_model_not_evaluated` on **new** evidence. Existing evidence is immutable and keeps its original limitation.
7. Any change to the model, weights, training data, postprocess parameters or runtime version re-runs CV-E4.

### 5.1 Baselines

A baseline is reported next to the CV-E4 result only when it is a valid comparison: same task, same class definition, same test split, same matching rule.

| Baseline | Status | Reason |
|---|---|---|
| COCO-pretrained RF-DETR Small, zero-shot, before fine-tuning (ADR-025 Decision 5) | **NOT APPLICABLE** | COCO has no `building` class. The COCO head has no output that means `building`, so there is no score to rank and no detection to match. Reporting its zero detections as precision, recall or AP would be a fabricated comparison. No number is reported for it, including 0 |

No other baseline is defined. Adding one (for example a non-learned method, or a model fine-tuned under a different configuration) needs a dated entry here before the test split is first evaluated.

### 5.2 AOI edge: which labelled buildings are scored (determined by `cv.postprocess.v1` step 6)

A labelled building is **in scope** exactly when the production postprocess could report a detection centred on it:
- its box-centre pixel, computed as in postprocess step 6 (`(floor(cx_q / 100), floor(cy_q / 100))`, clamped to the window), lies in the step-6 mask;
- that mask is the *inspected* mask: inspectable (valid and pixel centre inside the AOI, `cv.source.v1` §5) **and** inside a tile that ran (detector §5 skip rule). Step 6 states it covers "nodata, padding, outside the AOI, and lying in a skipped tile".

An out-of-scope building is treated like an `ignore` box: a detection matching it at IoU ≥ 0.5 is neither a hit nor a false positive. Neither labels nor detections are clipped to the AOI; detections are clipped only to the window (step 1), and labels cover the visible part inside the window (annotation spec §1). A building straddling the AOI boundary with an in-scope centre is scored with its whole box.

Known consequence, accepted with the rule: a building whose labelled centre is in scope but whose detection's centre falls outside the mask is a miss, because production cannot report that detection.

### 5.3 Registration gate evaluation (§5 step 3): frozen definitions (owner decision 2026-12-12)

Distances are computed exactly as `cv.match.v2` handles them. D_est (the registration's `displacement_m`) and D_true (the independently established truth) are each rounded to whole millimetres per component with `round`, as `cv.match.v2` §3.4 quantises the registered translation. Let `e` = |D_est − D_true|² in integer mm² and `d` = `d_registered_mm` = 3000.

| Quantity | Definition |
|---|---|
| False pass | status `registered` **and** `e ≥ d²` (the owner's frozen ≥) |
| `false_pass_rate` | false passes / `registered` cases. The reliability of a `registered` declaration |
| Correctly aligned | an estimate exists **and** `e ≤ d²`, the `cv.match.v2` §4 tolerance with its boundary included |
| False abort | correctly aligned **and** status `failed` or `unassessable` |
| `false_abort_rate` | false aborts / correctly aligned cases |

- **Zero denominator:** the rate is `null`, never 0.
- **Counts:** every result reports `false_pass_n`, `false_pass_denominator_n`, `false_abort_n`, `false_abort_denominator_n`, `registered_n`, `no_estimate_n` and the reason counts, overall and per stratum. No rounding is applied to rates.
- **No estimate:** a case without D_est (an early `unassessable`: valid fraction, no texture, estimator error) cannot be judged aligned or not. It is counted in `no_estimate_n` and lies in neither denominator.
- **Boundary:** a `registered` case whose residual is exactly `d` is a false pass (≥) and also correctly aligned (≤). It cannot be a false abort, so no rate double-counts. This follows from the two frozen boundaries and is pinned by a test.
- **Gate unchanged:** `cv.register.v2` and `cv.match.v2` are untouched. These are evaluation definitions only.

## 6. Threshold replacement

The untuned `τ_det = 0.50` and `τ_floor = 0.25` are replaced only by:
- a new postprocess version carrying the validation-selected `τ_det`;
- `τ_floor = max(0.05, τ_det − 0.25)`.

Both are fixed before the test split is evaluated. These thresholds remain "selected on validation data", never "calibrated".

## Revision log

**2026-12-05, pre-implementation.**
- CV-E2 scope per stage (Stage C: fake detector, synthetic world, five canonical surfaces).
- `onnx_sha256` → `model_sha256`.

**2026-12-05, Stage C.1 (additive; CV-E1 scope and the unimplemented CV-E4 only).**
- CV-E1 registration scope is extended for `cv.register.v2`.
- New CV-E4 step 3 (registration-gate evaluation) records that the post-shift agreement threshold 1/2 is untuned and synthetic-only. Later steps are renumbered.
- No implemented behaviour, artifact or identifier changes.

**2026-12-08, Stage D (CV-E2 Stage D executed; no change to any rule).**
- The CV-E2 Stage D run uses a tiny synthetic ONNX model generated at test time. It runs on the pinned CPU-only ONNX Runtime and is byte-identical across 3 fresh processes and 2 in-process runs (`tests/unit/test_cv_onnx_determinism.py`; one platform and library build only).
- The synthetic model is not a detector. CV-E4 has **not started**: no project-owned labels, trained model or production artifact exist.

**2026-12-11, Stage E tooling (no rule changed; CV-E4 NOT STARTED).**
- §4 and §5 are implemented in `aether/cv/annotation.py`, `dataset.py` and `evaluate.py`. The annotation details are in `CV-ANNOTATION-SPEC.md`.
- **Readings the text leaves open. They need owner confirmation before the test split is first evaluated:**
  - *AP floor* (superseded 2026-12-12 by `cv.eval.v2` §5.0). §5 step 2 requires the exact production postprocess, which drops scores below `τ_floor`. AP@0.5 is therefore computed only over scores ≥ `τ_floor`, and the floor is recorded with the result.
  - *AOI edge.* A building whose box centre is not inspectable cannot be reported (postprocess step 6). It is treated like an `ignore` box, not as a miss.
  - *Registration false pass.* Counted when a pair is `registered` although the estimated displacement is ≥ `d_registered_m` from the truth.
- **Baseline (ADR-025 Decision 5) is not computable as written** (resolved 2026-12-12: NOT APPLICABLE, §5.1). COCO has no `building` class, so a COCO-pretrained model before fine-tuning has no building score to evaluate. The owner must redefine or drop it.

**2026-12-12, `cv.eval.v2` (v1 retired; CV-E4 NOT STARTED).**
- **Why v1 was retired.** v1 §5 step 2 requires "the exact production postprocess" for the test metrics but does not say which detections build the precision-recall curve. Read literally, AP@0.5 is computed only over scores ≥ `τ_floor`, a curve truncated by a serving parameter. The 2026-12-11 entry recorded this as an open reading. v2 states it.
- **New §5.0.** Four distinct quantities: A, the evaluation candidate floor `τ_eval = 0.05` (untuned); B, `τ_det` selected on `val` only; C, the held-out test evaluation; D, the production thresholds of the implemented postprocess. AP@0.5 uses A; precision and recall use the production detections at the frozen `τ_det`; every test tile is checked so that production detections equal the evaluation candidates at or above `τ_floor`.
- **New §5.1.** The COCO zero-shot baseline is **NOT APPLICABLE**; the concept of a baseline is kept.
- **Records.** `cv.eval_freeze.v2` and `cv.eval_result.v2` add `eval_version`, `eval_candidate_floor_q`, runtime, preprocessing version, decoder version and detector contract; the result adds `score_domain`.
- **Unchanged.** CV-E1–E3, §4 datasets, the τ_det selection rule and grid, IoU 0.5, greedy matching, 101-point AP, the bootstrap (blocks, 1,000, seed 0), §6 threshold replacement, and the claim policy. No `cv.postprocess` threshold changed.
- **Still open for owner confirmation before the test split is first evaluated:** the *AOI edge* reading (a building whose box centre is not inspectable is treated like `ignore`) and the *registration false pass* reading, both as in the 2026-12-11 entry. The *AP floor* reading is resolved by §5.0.

**2026-12-12, owner decisions and two readings resolved (no version change; CV-E4 NOT STARTED).**
- **Acceptance threshold:** none (§0). CV-E4 reports metrics; any future threshold needs a documented rationale and must be recorded here before the test split is first evaluated.
- **AOI edge (§5.2):** resolved as determined by postprocess step 6, which the 2026-12-11 reading already cited. **Implementation defect fixed:** `evaluate._truth` scoped labels with the source *inspectable* mask, omitting the step-6 skipped-tile condition; it now uses the step-6 inspected mask and centre formula, and each test tile checks that the evaluation and production masks are identical. No evaluation had ever run, so no result changes.
- **Registration false pass (§5.3):** the predicate is resolved from `cv.match.v2`; the rate denominators and "correctly aligned" remain **undefined** and need an owner decision.

**2026-12-12 (later), registration evaluation frozen (no version change; CV-E4 NOT STARTED).** §5.3 now fixes the false-pass and false-abort events, their denominators, null rates on empty denominators, the integer-mm boundary semantics and the reported counts. The "rate denominators NOT DEFINED" status in the entry above is superseded. These are evaluation definitions under `cv.eval.v2`. No registration was ever evaluated, so no result changes, and no algorithm, threshold or other contract changed. No version bump: the protocol's versioning rule (I-17) applies to changes in implemented behaviour or thresholds, and no evaluated quantity existed before.
