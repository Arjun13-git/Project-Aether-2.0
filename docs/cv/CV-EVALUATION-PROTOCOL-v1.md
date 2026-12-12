# CV evaluation protocol (`cv.eval.v1`): CV-E1 to CV-E4

> **RETIRED on 2026-12-12; superseded by `cv.eval.v2` (see `CV-EVALUATION-PROTOCOL.md`).** This file is the v1 text, kept unchanged so that anything recording `cv.eval.v1` stays attributable. Defects: §5 step 2 does not say which detections build the precision-recall curve, so AP@0.5 computed from the exact production postprocess is truncated at `τ_floor`; and the ADR-025 Decision 5 COCO zero-shot baseline cannot be computed because COCO has no `building` class. No CV-E4 evaluation was ever run under v1.

**Status:** Retired (was: Frozen (rev. 2026-12-05, pre-implementation; see Revision log)) · **Implementation:** Stage C (deterministic, model-free core; synthetic only) · **Governing ADR:** ADR-025 (Accepted 2026-12-05)

## 0. Claim policy

- **Before an accepted CV-E4 record exists for a given `model_sha256`,** every CV output is engineering and model evidence only. It carries `cv_model_not_evaluated`. No UI, report or analyst text may state or imply how well the detector performs.
- **After CV-E4,** the only quality statements allowed are the measured numbers. Each is stated with its dataset version, split, class, threshold, IoU criterion and model identity. Results never generalise beyond the evaluated GSD, region and years (`cv_evaluation_scope`).
- No accuracy target is set here, because no requirement justifies one. If the owner wants an acceptance threshold, it must be recorded with a date in this file **before** the test split is first evaluated. A threshold set afterwards is invalid.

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

1. **Training** uses `train` only. Choices on `val` are model selection plus `τ_det` (rule: the value in {0.05, 0.10, …, 0.95} that maximises F1 at IoU 0.5 on `val`; ties go to the higher value). The model, `τ_det` and the postprocess version are **frozen** and their hashes recorded before `test` is evaluated for the first time.
2. **Test metrics,** per class, on `test`, using the served ONNX model and the exact production postprocess:
   - precision and recall at the frozen `τ_det` (IoU ≥ 0.5, greedy matching by score; `ignore` boxes excluded);
   - AP@0.5 (101-point interpolated, COCO-style);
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
  - *AP floor.* §5 step 2 requires the exact production postprocess, which drops scores below `τ_floor`. AP@0.5 is therefore computed only over scores ≥ `τ_floor`, and the floor is recorded with the result.
  - *AOI edge.* A building whose box centre is not inspectable cannot be reported (postprocess step 6). It is treated like an `ignore` box, not as a miss.
  - *Registration false pass.* Counted when a pair is `registered` although the estimated displacement is ≥ `d_registered_m` from the truth.
- **Baseline (ADR-025 Decision 5) is not computable as written.** COCO has no `building` class, so a COCO-pretrained model before fine-tuning has no building score to evaluate. The owner must redefine or drop it.
