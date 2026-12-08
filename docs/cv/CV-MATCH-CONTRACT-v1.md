# CV A/B match contract (`cv.match.v1`)

> **SUPERSEDED on 2026-12-05 by `cv.match.v2` / `cv.register.v2` (Stage C.1; see `CV-MATCH-CONTRACT.md`).** This file is the frozen v1 text, kept unchanged so that runs and artifacts recording `cv.match.v1` stay attributable. Defect: the §3 gate `error ≤ 0.30` on the raw phase-correlation error can never pass under scikit-image 0.26 (`normalization="phase"` gives ≈ 1.0 for identical, shifted and unrelated images alike), so `registered` was unreachable.

**Status:** Superseded (was: Frozen, rev. 2026-12-05, pre-implementation; see Revision log) · **Implementation:** Stage C (deterministic, model-free core; synthetic only) · **Governing ADR:** ADR-025 (Accepted 2026-12-05)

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
| `reg_max_error` | 0.30 (phase-correlation normalised error) |
| `reg_min_window_px` | 256 × 256 |
| `reg_min_valid_fraction` | 0.80 |
| `τ_match` | IoU 0.50 |
| `τ_possible` | IoU 0.10 |
| `d_registered_m` | 3.0 (centroid distance) |
| `d_unregistered_m` | 12.0 |

## 3. A/B registration (`cv.register.v1`, part of this contract)

This is a translation-only, image-content check between the two NAIP windows. It mirrors Phase 2 `coreg.phase_corr.v1` but operates on its own data. Phase 2 is unchanged.

1. **Common window.** Take the intersection of both windows' footprints in the shared CRS. On B, use the integer pixel offset nearest to the exact map offset between the grids; the residual sub-pixel origin offset `o_res` is known exactly and recorded.
2. **Input.** For each image: green band, float64, nodata median-filled on an in-memory copy used only by the estimator.
3. **Estimator.** `skimage.registration.phase_cross_correlation(A_win, B_win, upsample_factor=10)`. This is the scikit-image already in the register, so no new dependency.
   - The returned shift `(sy, sx)` registers B onto A, so B's content displacement in window pixels is `δ_win = −(sy, sx)`.
   - The displacement of B relative to A in pixels is `D = δ_win + o_res`, where `o_res = (offset_row, offset_col) − (k_row, k_col)` is the exact sub-pixel remainder of B's window origin relative to A's in A pixels.
   - In map metres: `D_m = (D_col × |a|, −D_row × |e|)` as (x, y).
   - Registered B geometries are translated by `−D_m`, rounded to whole millimetres.
   - `‖D_m‖` is the measured shift `cv_reg_shift_m`. The estimator error is `cv_reg_error`.
4. **Outcome.**

| Registration status | Condition | Effect |
|---|---|---|
| `registered` | The window is at least `reg_min_window_px`, the valid fraction is at least `reg_min_valid_fraction`, the CRS and GSD are the same, `‖D_m‖ ≤ reg_max_shift_m` and error ≤ `reg_max_error` | B geometries are translated by `−D_m` (a vector translation; no raster resampling). Matching uses `d_registered_m`. `present_in_both` is allowed |
| `failed` | The window is assessable but `‖D_m‖ > reg_max_shift_m` or error > `reg_max_error` | No translation. Matching uses `d_unregistered_m`. **At most `possible_match`.** Non-blocking limitation `cv_pair_not_registered` on every match record |
| `unassessable` | The window is too small, the valid fraction is too low, the CRS or GSD differs, or the estimator raises | As `failed`, with limitation `cv_registration_unassessable` instead |

A failed or unassessable registration **never** produces `present_in_both`. Measured shift and error are recorded as measurements (`cv_reg_shift_m`, `cv_reg_error`) whenever they were computed.

Residual local distortion is not modelled, since translation only is applied. Every match record therefore carries the non-blocking limitation `cv_geolocation_uncertainty`.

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

- `match_id = "mat_" + sha256(canonical_json(["cv.match.v1", detections_sha256_a, detections_sha256_b, status, detection_id_a or null, detection_id_b or null]))[:24]`. `detections_sha256_*` is the sha256 of each run's canonical `cv_detections.json` (postprocess §6), so identity is independent of database UUIDs.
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

- **Measurements:** counts per status per class, plus `cv_reg_shift_m` and `cv_reg_error` when computed.
- **Facts:** `registration_status` and the dates.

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
