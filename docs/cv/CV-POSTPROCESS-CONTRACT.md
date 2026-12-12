# CV postprocess contract (`cv.postprocess.v1`)

**Status:** Frozen (rev. 2026-12-05, pre-implementation; see Revision log) · **Implementation:** Stage C (deterministic, model-free core; synthetic only) · **Governing ADR:** ADR-025 (Accepted 2026-12-05)

This contract turns raw per-tile detector outputs (`cv.detector.v2` §6; `cv.detector.v1` §6 before 2026-12-12, same record shape) into a deterministic, normalised detection list and its evidence.

## 1. Parameters

All parameters are **untuned, versioned defaults**. They are never described as calibrated. Changing any value bumps the version. After CV-E4, `τ_det` is replaced only by a validation-selected value under a new version (CV-EVALUATION-PROTOCOL §6).

| Name | Value | Role |
|---|---|---|
| `τ_det` | 0.50 | Reporting threshold: detections with `score_q ≥ τ_det` become evidence |
| `τ_floor` | 0.25 | Recall floor: detections with `τ_floor ≤ score_q < τ_det` are retained **only** in the run artifact, for `cv.match` §6 (v1 and v2 alike). They never become evidence |
| `nms_iou` | 0.50 | Class-wise cross-tile suppression |
| `min_box_side_m` | 2.4 (4 px at 0.6 m) | Smaller boxes are dropped |
| `max_detections` | 5000 per run (above `τ_det`) | Above this, no per-detection evidence (§7) |
| `edge_px` | 1 | Tolerance for the tile-edge flag |

## 2. Quantisation

Every comparison in this contract and in `cv.match` (v1 and v2) operates on quantised integers, never on floats.

- **Box coordinates.** Image-window pixel coordinates, quantised as `q = round_half_even(v × 100)`, i.e. hundredths of a pixel, stored as int64.
- **Score.** `score_q = round_half_even(score × 10000)` as int; thresholds are compared as `score_q ≥ round(τ × 10000)`.
- **Map coordinates.** Derived from quantised pixel coordinates using the source geotransform, in float64, and rounded to 1 mm on output.

## 3. Steps (fixed order)

Every dropped record is counted under exactly one drop reason, the code of the first step that removed it. The counts appear in provenance. Drop reasons are listed in step order:

`non_finite` · `malformed` · `degenerate` · `outside_core` · `out_of_vocabulary` · `inactive_class` · `below_floor` · `too_small` · `not_inspectable` · `suppressed`

0. **Validation.**
   - Drop as `non_finite` if any of the score or the four box values is NaN or ±∞.
   - Drop as `malformed` if `class_index` is not a non-negative integer, `query_index` is not a non-negative integer, or the score is outside [0, 1].
   - Drop as `degenerate` if `xmax ≤ xmin` or `ymax ≤ ymin`.
   - No value is repaired.
1. **Tile → window.**
   - Add the tile origin to the box.
   - Clip to the window bounds `[0, W] × [0, H]` (W, H are the unpadded window size) and quantise (§2).
   - If the clipped box has zero width or height, drop it as `degenerate`.
2. **Core assignment.**
   - Along each axis, consecutive tile origins `o_i < o_{i+1}` share a boundary at `c_i = (o_{i+1} + o_i + 512) / 2`, the midpoint of their overlap. This holds even when the last tile is anchored and the overlap is not 64 px.
   - Tile *i*'s core interval is `[c_{i−1}, c_i)`, with `c_{−1} = 0` and the last interval closed at `W` (likewise for rows with `H`).
   - Keep a detection only if its box centre, in quantised hundredths, lies in the core of the tile that produced it.
   - Every window position belongs to exactly one core, which removes duplicates from overlaps without depending on scores.
3. **Vocabulary filter.** Drop any class index not in `class_index_map` and count it as `cv_out_of_vocabulary_count`. Drop any class not active in v1 (only `building` is active).
4. **Floor filter.** Drop `score_q < τ_floor`.
5. **Size filter.** Drop (`too_small`) boxes whose shorter side is below `min_box_side_m`.
   - The side in metres is `(side_q / 100) × gsd`, where `gsd` is `|a|` for width and `|e|` for height.
   - The comparison is made in float64 on these exact inputs.
6. **Inspectability.** Drop (`not_inspectable`) detections whose box-centre pixel is not inspectable (`cv.source.v1` §5).
   - The centre pixel is `(floor(cx_q / 100), floor(cy_q / 100))`, clamped to `[0, W−1] × [0, H−1]`.
   - That covers nodata, padding, outside the AOI, and lying in a skipped tile.
7. **Cross-tile suppression** (class-wise).
   - Sort by (`score_q` desc, `ymin_q` asc, `xmin_q` asc, `ymax_q` asc, `xmax_q` asc, tile row asc, tile column asc, query index asc).
   - Greedily keep a detection and suppress later ones of the same class with IoU ≥ `nms_iou`.
   - IoU is computed exactly on the quantised integers using 128-bit or Python `int` arithmetic. The comparison is `inter × 100 ≥ nms_iou × 100 × union`, cross-multiplied with no division.
8. **Flags** (a set of strings, sorted):
   - `tile_edge`: the box lies within `edge_px` of an internal tile edge, so it may be truncated;
   - `window_edge`: the box touches the window edge;
   - `aoi_boundary`: the box is not fully inside the AOI polygon.
9. **Split.**
   - `reported` = `score_q ≥ τ_det`;
   - `retained_low` = `τ_floor ≤ score_q < τ_det`.

## 4. Geometry

- **Native.** An axis-aligned box polygon in the source CRS, from the geotransform. Vertices are ordered counter-clockwise from (xmin, ymin), and the ring is closed.
- **Display.** The same polygon transformed to EPSG:4326 with pyproj (`always_xy=True`), with vertex coordinates rounded to 1e-9 degrees.
  - The transformation operation string chosen by pyproj is recorded.
  - If pyproj reports a ballpark (datum-ignoring) operation, the detection carries the non-blocking limitation `cv_crs_transform_ballpark`.
- **Area.** Not reported in v1, because the box overstates the footprint of rotated buildings. No area measurement may be derived from a detection box.

## 5. Identity

- `detection_id = "det_" + hex(sha256(canonical_json([window_identity, model_sha256, "cv.postprocess.v1", class, xmin_q, ymin_q, xmax_q, ymax_q, score_q])))[:24]`. `window_identity` is defined in `cv.source.v1` §5.
- Canonical JSON is UTF-8, sorted keys, no whitespace, `ensure_ascii=False`. Floats appear only inside `window_identity`, serialised by Python `repr` (shortest round-trip).
- If an ID collides within a run, the run fails with `cv_identity_collision`. This is never resolved silently.

## 6. Normalised detection list (the determinism surface)

- The run artifact `cv_detections.json` contains every `reported` and `retained_low` detection, sorted by (class, `ymin_q`, `xmin_q`, `ymax_q`, `xmax_q`, `score_q` desc, `detection_id`).
- Each entry has `detection_id`, `class`, the four `*_q` box values, `score_q`, `tier` (`reported` or `retained_low`), and `flags`.
- It also holds a header with every version, hash and parameter.
- The file is canonical JSON, and its sha256 is the CV-E2 determinism target.
- A companion `cv_detections.gpkg` holds the native geometries.
  - Layer `cv_detections`, driver GPKG, geometry type `Polygon` in the source CRS (EPSG of the window).
  - Fixed ordered fields: `detection_id` (text), `class` (text), `tier` (text), `score_q` (int32), `flags` (text, comma-joined sorted flags).
  - Features are in the same order as the canonical list, FID 1..N.
  - Layer options and pinned date are identical to `change_events.gpkg` (pyogrio 0.13.0, `OGR_CURRENT_DATE` pinned, a fresh file per write). It is byte-identical for the same writer build.
  - `change_events.gpkg` is never touched.

## 7. Evidence

### 7.1 `model_detection` (C7 reserved kind, now given a producer)

There is one item per `reported` detection.

| Field | Value |
|---|---|
| `facts.origin` | `"model_output"` (const) |
| `facts` | `detection_id`, `class`, `model_id`, `model_version`, `flags[]`, `source_evidence_id` (the `cv_source_image`), `acquisition_date` |
| Measurements | `detector_score` (unitless, `score_q / 10000`), stored with the qualifier `uncalibrated = true`. It is **never** presented as a probability or a confidence |
| `quality.confidence_band` | `"n/a"` always. I-14: confidence bands are rule-based. A detector score is not a confidence band |
| `limitations` | Always: `cv_score_uncalibrated` and `cv_thresholds_untuned` (both non-blocking). Plus `cv_synthetic_detector` for a fake detector and `cv_synthetic_source` for a synthetic source. `cv_model_not_evaluated` (non-blocking) unless an accepted CV-E4 record exists for this `model_sha256`, in which case `cv_evaluation_scope` is attached instead. `cv_crs_transform_ballpark` when applicable |
| `geometry` / `geometry_artifact_id` | Display polygon / `cv_detections.gpkg` + `detection_id` |

### 7.2 `cv_detection_summary`

There is one item per CV run.
- **Measurements:**
  - per active class, `cv_detection_count` (reported tier);
  - `cv_out_of_vocabulary_count`;
  - `cv_inspected_area` (m², the inspectable pixels of tiles actually run);
  - `cv_inspected_fraction`, with denominator `aoi_area`, registered in the quantity registry;
  - `cv_tiles_run`, `cv_tiles_skipped`.
- **Facts:** `origin = "model_output"` and the run outcome.
- `retained_low` counts are **not** evidence measurements. They exist only in the artifact.

### 7.3 Cap

If the reported count exceeds `max_detections`:
- the run outcome is `cv_detection_cap_exceeded`;
- the summary is produced, but no `model_detection` items are;
- the artifact is still written.

## 8. Prohibited wording (all CV evidence, UI and reports)

Detections are described as "detected as `building` by model `{model_id} v{version}` at score threshold {τ_det} (uncalibrated)". The following are prohibited:
- "there is a building";
- "confirmed";
- "verified";
- "accurate";
- "probability";
- "confidence: {score}";
- any count presented as a census of real structures.

## 9. Provenance step

`cv_postprocess`:
- the parameters;
- the count removed at each step (3–7);
- the sha256 of `cv_detections.json` and `cv_detections.gpkg`.

## Revision log

**2026-12-05, pre-implementation.**
- Added step 0 validation, `degenerate` after clipping, the explicit drop-reason codes, and exact size and centre-pixel semantics.
- `detection_id` now includes `window_identity`, so identical pixels at different georeferences cannot collide, and `model_sha256`.
- Fixed the canonical-JSON rules and the `cv_detections.gpkg` schema.
- Added the synthetic limitations.
