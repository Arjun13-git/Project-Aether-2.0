# CV A/B match contract (`cv.match.v2`, including `cv.register.v2`)

**Status:** Frozen, v2 (2026-12-05, Stage C.1; supersedes `cv.match.v1`, whose text is kept unchanged in `CV-MATCH-CONTRACT-v1.md`; see Revision log) · **Implementation:** Stage C (deterministic, model-free core; synthetic only) · **Governing ADR:** ADR-025 (Accepted 2026-12-05)

This contract compares the detections of two CV detection runs on the same AOI, called image A and image B, with A acquired before B. It records which detections have a counterpart.

**It never asserts real-world change.**
- "Only in A" means *not detected in B at the reporting threshold*. It never means demolished, removed or absent.
- "Only in B" never means constructed or new.

## 1. Preconditions (checked first; any failure → outcome, no match evidence)

| Check | Rule | Outcome |
|---|---|---|
| Same AOI | Both runs reference the same `aoi_id` | `cv_compare_aoi_mismatch` |
| Order | `acquisition_date_A < acquisition_date_B`. Equal dates are rejected | `cv_compare_order_invalid` |
| No A–B gap bound | NAIP states are flown every 2–3 years, so the A–B gap is **not** bounded here. The 366-day bound in `cv.fusion.v1` §3 applies between each NAIP date and its associated Sentinel-2 period, which is where the dates are compared with another sensor | — |
| Same model | Identical `model_sha256`, contract versions and parameters | `cv_compare_model_mismatch` |
| Both ok | Both detection runs have outcome `ok` (not capped, not failed) | `cv_compare_input_not_ok` |
| Same CRS and GSD | Identical `crs_epsg`, and GSD within 0.01 m. Otherwise the pair is unregistrable: registration is `unassessable` (§3), not an error | — |

## 2. Parameters

All are **untuned, versioned defaults** and never called calibrated.

| Name | Value |
|---|---|
| `reg_max_shift_m` | 12.0 (twice the NAIP 6 m positional specification; not a measured bound) |
| `reg_agreement_metric` | `pearson_r.green.int_shift.v1` (§3.3) |
| `reg_min_agreement` | r ≥ 1/2, exact rational (§3.3). **Untuned engineering default; not derived from data** (see §3.5) |
| `reg_agreement_min_overlap_px` | 256 in each dimension (post-shift overlap) |
| `reg_agreement_min_support` | 4/5 (jointly valid fraction of the post-shift overlap) |
| `reg_min_window_px` | 256 × 256 |
| `reg_min_valid_fraction` | 0.80 |
| `reg_upsample_factor` | 10 |
| `τ_match` | IoU 0.50 |
| `τ_possible` | IoU 0.10 |
| `d_registered_m` | 3.0 (centroid distance) |
| `d_unregistered_m` | 12.0 |

## 3. A/B registration (`cv.register.v2`, part of this contract)

This is a translation-only, image-content check between the two NAIP windows. It mirrors Phase 2 `coreg.phase_corr.v1` in its estimator, but has its own data, gate and version. **Phase 2 (C-01, C-02, C-03) is unchanged.**

Three things are kept separate:

| | What | Role |
|---|---|---|
| A | Estimated shift `D_m` from phase correlation | Applied to B geometries when registered; bounded by `reg_max_shift_m` |
| B | Raw phase-correlation `error` from scikit-image | **Diagnostic only**, recorded as `cv_reg_error`. Never a gate, threshold or confidence (as Phase 2 C-02) |
| C | Registration-quality gate | Post-shift agreement (§3.3): does B, moved by the estimated shift, agree with A? |

### 3.1 Common window and estimator (unchanged from v1)

1. **Common window.** Take the intersection of both windows' footprints in the shared CRS. On B, use the integer pixel offset `k` nearest to the exact map offset between the grids; the residual sub-pixel origin offset `o_res` is known exactly and recorded.
2. **Pre-checks.** Same CRS and GSD (±0.01 m); window ≥ `reg_min_window_px` in each dimension; jointly valid fraction of the window ≥ `reg_min_valid_fraction`. A pixel is valid if it is not nodata in all bands.
3. **Estimator input.** Green band, float64, invalid pixels median-filled on an **in-memory copy used only by the estimator** (as Phase 2 C-01). A copy with zero standard deviation → `no_texture`.
4. **Estimator.** `skimage.registration.phase_cross_correlation(A_win, B_win, upsample_factor=10)` (scikit-image, already in the register).
   - The returned shift `(sy, sx)` registers B onto A, so B's content displacement in window pixels is `δ_win = −(sy, sx)`.
   - `D = δ_win + o_res` in A pixels; `D_m = (D_col × |a|, −D_row × |e|)` as (x, y) metres.
   - Registered B geometries are translated by `−D_m`, rounded to whole millimetres.
   - `‖D_m‖` is recorded as `cv_reg_shift_m`.

### 3.2 Raw phase-correlation error (diagnostic only)

The `error` returned by the call above is recorded as `cv_reg_error`, exactly as returned, or null if non-finite. It is **not** a registration-quality or confidence score and gates nothing.

Reason (Stage C.1 audit, scikit-image 0.26): with the default `normalization="phase"` the cross-power spectrum is normalised to unit magnitude, but the error is computed as `1 − |CC_max|² / (E_A · E_B)` using the raw image energies. For image-scale inputs this is 1.0 to machine precision for **identical**, correctly shifted and unrelated images alike (pinned in `tests/unit/test_cv_register_v2.py`). This is the same finding as Phase 2 C-02 (2026-11-09).

### 3.3 Registration-quality gate: post-shift agreement

**Metric** `pearson_r.green.int_shift.v1`:

1. **Whole-pixel shift.** `s = round_half_even(δ_win)` per axis, in window pixels. Registered B is `B_reg(p) = B_win(p + s)`. No resampling and no interpolation; the sub-pixel residual is at most 0.5 px per axis.
2. **Overlap.** The window pixels p for which both `p` and `p + s` lie in the window.
3. **Support.** Pixels of the overlap that are valid in A at p **and** valid in B at p + s, using the **unfilled** green values (the estimator's median-filled copy is never used here). Non-finite values, which cannot occur for the frozen `uint8` source dtype, are treated as invalid, never as values.
4. **Support requirement.** The overlap is ≥ `reg_agreement_min_overlap_px` in each dimension **and** `support / overlap_area ≥ reg_agreement_min_support`, as an exact rational test. Otherwise → `agreement_support_insufficient`.
5. **Input domain.** Supported values must be integers in [0, 65536). Otherwise → `agreement_input_invalid`.
6. **Statistic.** With n = support and exact integer sums: `num = nΣab − ΣaΣb`, `den_A = nΣa² − (Σa)²`, `den_B = nΣb² − (Σb)²`.
   - `den_A = 0` or `den_B = 0` (constant over the support) → `agreement_no_texture`. A constant image never passes.
   - `r = num / √(den_A · den_B)`.
7. **Decision.** Pass iff `num ≥ 0` and `q² · num² ≥ p² · den_A · den_B`, where `reg_min_agreement = p/q = 1/2`. This is exact integer arithmetic with no float in the decision. `r` is recorded as the correctly rounded float, rounded to 6 decimals (`cv_reg_agreement`); `support` is recorded as `cv_reg_agreement_support`.
8. A non-finite `r` → `agreement_non_finite`. This is defensive only, since the exact path cannot produce one.

**Interpretation.** r measures linear agreement of green-band intensities between A and the shifted B on jointly valid pixels. It is not a probability, accuracy or confidence. It says nothing about whether the scene changed, or about detection quality.

### 3.4 Outcome

The checks run in this order; the first failure decides.

| Order | Condition | Status | Reason |
|---|---|---|---|
| 1 | CRS or GSD differs | `unassessable` | `crs_or_gsd_differs` |
| 2 | Window < `reg_min_window_px` | `unassessable` | `window_too_small` |
| 3 | Window valid fraction < `reg_min_valid_fraction` | `unassessable` | `valid_fraction_too_low` |
| 4 | Estimator input constant | `unassessable` | `no_texture` |
| 5 | Estimator raises | `unassessable` | `estimator_error` |
| 6 | Shift non-finite | `unassessable` | `estimator_non_finite` |
| 7 | `‖D_m‖ > reg_max_shift_m` | `failed` | `shift_exceeds_bound` (agreement not computed) |
| 8 | §3.3 support insufficient / input invalid / no texture / non-finite | `unassessable` | `agreement_support_insufficient` / `agreement_input_invalid` / `agreement_no_texture` / `agreement_non_finite` |
| 9 | r < `reg_min_agreement` | `failed` | `agreement_below_threshold` |
| — | Otherwise | `registered` | null |

The reason sets are closed (`match.UNASSESSABLE_REASONS`, `match.FAILED_REASONS`).

| Registration status | Effect |
|---|---|
| `registered` | B geometries are translated by `−D_m` (a vector translation; no raster resampling). Matching uses `d_registered_m`. `present_in_both` is allowed |
| `failed` | No translation. Matching uses `d_unregistered_m`. **At most `possible_match`.** Non-blocking limitation `cv_pair_not_registered` on every match record |
| `unassessable` | As `failed`, with limitation `cv_registration_unassessable` instead |

A failed or unassessable registration **never** produces `present_in_both`. The registration record (`registration` in `cv_matches.json`) holds the status, reason, shift, displacement, raw error with `error_role = "diagnostic_only"`, window, valid fraction and the `agreement` object: metric, status, reason, r, threshold, integer shift, overlap and support.

Residual local distortion is not modelled, since translation only is applied. Every match record therefore carries the non-blocking limitation `cv_geolocation_uncertainty`.

### 3.5 Known limitations of the gate (honest status)

- **Untuned threshold.** 1/2 is a round engineering default, with r² = 0.25, chosen as a conservative floor. Synthetic evidence (Stage C.1) shows correct registration at r = 1.000, gross misregistration (≥ 4 px on a smooth texture) at r ≤ 0.25 and unrelated images near 0. **Any threshold between about 0.25 and 0.97 separates those synthetic cases equally, so the synthetic data does not determine the value.**
- **Not scientifically validated.** No real VHR pair has been evaluated. False-pass and false-abort rates on real NAIP pairs (seasonal, illumination, sensor and construction differences) are unknown. **CV-E4 must evaluate the gate** (`CV-EVALUATION-PROTOCOL.md`, CV-E4 registration follow-up).
- **Texture-scale dependence.** The gate's sensitivity to residual misalignment depends on the image's autocorrelation length. On the synthetic texture (Gaussian σ = 3 px) a 3 px error still gives r ≈ 0.78 and passes. That error (1.8 m) is below `d_registered_m` = 3 m.
- **Periodic scenes.** Rows of identical roofs or orchards can produce a wrong phase-correlation peak, at one period offset, with high r. Only `reg_max_shift_m` limits this.
- **Whole-pixel evaluation.** The gate evaluates at the nearest whole pixel; geometries are translated by the sub-pixel `D_m`.
- **Single band.** Green only, as in v1.

## 4. Candidate generation

- All computations use quantised map coordinates in the shared CRS. B geometries are translated if registered.
- A **candidate pair** (a, b) satisfies:
  - a is a `reported` detection of run A and b a `reported` detection of run B;
  - same class;
  - IoU(a, b) ≥ `τ_possible` **or** centroid distance ≤ `d`, with `d` per §3.

## 5. Ordering and assignment

1. Sort candidates by:
   - IoU descending;
   - then centroid distance ascending;
   - then `detection_id_a`;
   - then `detection_id_b`.
   IoU is compared as an exact rational via cross-multiplication; distance in millimetres as an integer.
2. Greedy one-to-one: take the first unassigned pair; skip any pair whose a or b is already assigned.
3. Each assigned pair is classified:
   - `present_in_both`: registration `registered` **and** IoU ≥ `τ_match`;
   - `possible_match`: every other assigned pair.

## 6. Unmatched detections

For each unassigned reported detection x in run X ∈ {A, B}, where Y is the other run, the first matching rule applies:

1. **`outside_counterpart_coverage`.** The centre of x (translated if needed) is not inspectable in run Y: outside its window, nodata, in a skipped tile or in padding. Nothing can be said.
2. **`unmatched_low_score_counterpart`.** Run Y has a `retained_low` detection of the same class satisfying the §4 geometric criterion. This is a threshold artifact, not an appearance or disappearance.
3. **`present_in_A_only`** or **`present_in_B_only`**, i.e. detected in X and not detected in Y above `τ_floor` near that location.

## 7. Identity and ordering

- `match_id = "mat_" + sha256(canonical_json(["cv.match.v2", detections_sha256_a, detections_sha256_b, status, detection_id_a or null, detection_id_b or null]))[:24]`. `detections_sha256_*` is the sha256 of each run's canonical `cv_detections.json` (postprocess §6), so identity is independent of database UUIDs.
- The status enum order is: `present_in_both`, `possible_match`, `outside_counterpart_coverage`, `unmatched_low_score_counterpart`, `present_in_A_only`, `present_in_B_only`.
- For an unmatched B detection, the coverage, low-score and only rules of §6 produce `outside_counterpart_coverage`, `unmatched_low_score_counterpart` or `present_in_B_only` with `detection_id_a = null`. For an unmatched A detection, `detection_id_b = null`.
- Records are sorted by (status enum order, class, `detection_id_a` with nulls last, `detection_id_b` with nulls last).
- **Coordinates.** All match geometry uses map coordinates in integer millimetres in the shared CRS, from the quantised boxes. IoU is an exact rational. Centroid distance is compared as integer squared millimetres and reported in metres rounded to 1 mm.
- When A's detections are tested against B's coverage, A's geometry is translated by `+D_m` if the pair is registered.
- **Different CRSs** (registration is then `unassessable`): B boxes, including B's `retained_low` boxes, are transformed into A's CRS with pyproj (`always_xy=True`) and replaced by the envelope of the transformed corners, rounded to mm. A points are transformed into B's CRS the same way for B-coverage tests. The shared CRS is therefore always A's CRS.
- The canonical `cv_matches.json` is the determinism target.

## 8. Evidence

### `cv_match`

There is one item per record.
- **Facts:**
  - `origin = "model_output"`, `match_id`, `status`, `class`, `registration_status`;
  - `detection_evidence_id_a` / `_b` (nullable);
  - `acquisition_date_a`, `acquisition_date_b`.
- **Measurements** (pairs only): `cv_match_iou` (unitless) and `cv_centroid_distance` (m, in the shared UTM CRS).
- **Limitations:**
  - always `cv_geolocation_uncertainty`, `cv_thresholds_untuned` and `cv_model_not_evaluated` (or `cv_evaluation_scope`);
  - plus the registration limitation if applicable.
- **Quality:** `confidence_band = "n/a"`.

### `cv_comparison_summary`

- **Measurements:** counts per status per class, plus, when computed: `cv_reg_shift_m` (m), `cv_reg_agreement` (unitless r), `cv_reg_agreement_support` (count) and `cv_reg_error` (unitless; **diagnostic only**, never a gate or confidence).
- **Facts:** `registration_status`, `registration_reason` (closed set, §3.4) and the dates.

## 9. Prohibited wording

The following are prohibited in any CV output:
- "appeared", "disappeared", "new building", "demolished", "constructed", "removed", "change in buildings";
- any count presented as a number of real structures gained or lost.

Permitted wording is:
- "detected in the {date_B} image and not detected in the {date_A} image at the reporting threshold";
- "possible match (registration {status})".

## Revision log

**2026-12-05, pre-implementation.**
- Fixed the registration sign convention (`D`, `o_res`, translation by `−D_m`).
- `match_id` now uses `detections_sha256_*` instead of database run IDs.
- Fixed the status enum order, the null rules and integer-millimetre coordinates.
- Recorded explicitly that the A–B gap is unbounded and that the 366-day bound is a fusion rule.
- Clarified that the shared CRS is A's CRS, and defined how B boxes are transformed when the CRSs differ.

**2026-12-05, Stage C.1: `cv.match.v1` → `cv.match.v2`, `cv.register.v1` → `cv.register.v2`.**
- **Defect.** The v1 §3 gate `error ≤ reg_max_error (0.30)` used the raw `phase_cross_correlation` error. Under scikit-image 0.26 (`normalization="phase"`) that value is 1.0 for identical, shifted and unrelated images alike. `registered`, and therefore `present_in_both`, was unreachable, and the 0.30 value had no empirical basis in the repository. It contradicted the Phase 2 C-02 interpretation of the same quantity.
- **Change.**
  - `reg_max_error` is removed. The raw error stays recorded as a diagnostic (§3.2).
  - The new gate is post-shift Pearson agreement with an exact integer decision, explicit support, a no-texture rule and closed reason sets (§3.3, §3.4).
  - New parameters: `reg_agreement_metric`, `reg_min_agreement` = 1/2, `reg_agreement_min_overlap_px` = 256, `reg_agreement_min_support` = 4/5.
  - New measurements: `cv_reg_agreement`, `cv_reg_agreement_support`.
  - `match_id` now hashes `"cv.match.v2"`.
- **Unchanged.** Candidate generation, assignment, unmatched rules, status enum, the A–B gap rule (unbounded; the 366-day bound is a fusion rule), cross-CRS handling and evidence kinds. Phase 2 C-01/C-02/C-03 and `coreg.phase_corr.v1` are untouched.
- **Attribution.** Runs and artifacts recording `cv.match.v1` / `cv.register.v1` remain attributable to `CV-MATCH-CONTRACT-v1.md`. Detection IDs and the detections GeoPackage are unchanged. `cv_detections.json` and request keys change only because they record the full CV contract-version set.
- **Status.** The threshold is untuned and synthetic-only. CV-E4 is required before any claim about registration reliability.
