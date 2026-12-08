# CV ↔ spectral fusion contract (`cv.fusion.v1`)

**Status:** Frozen (rev. 2026-12-05, pre-implementation; see Revision log) · **Implementation:** Stage C (deterministic, model-free core; synthetic only) · **Governing ADR:** ADR-025 (Accepted 2026-12-05)

Fusion records the **spatial relationship only** between CV detections (NAIP, about 0.6 m) and Phase 2 change events (Sentinel-2, 10 m), for one change run and one CV run on the same AOI.

Fusion:
- creates no spectral measurement;
- changes no Phase 2 evidence;
- never interprets either side.

## 1. Prohibited semantics

No fusion record, UI string, report or analyst prompt may say or imply any of the following:
- supports, proves, confirms, corroborates, validates, explains;
- caused by, due to;
- construction occurred, building was constructed, demolition occurred, new development;
- the event "is" a building.

I-15 still applies: change events are index changes. A detection lying within an event is a coincidence in space, recorded as such.

## 2. Inputs and preconditions

| Check | Rule | Outcome |
|---|---|---|
| Change run | `type = change`, `status = succeeded`, `outcome = completed` (Phase 2 semantics, unchanged). A completed run with zero events is valid: every detection gets `outside_all_events` | `cv_fusion_change_run_invalid` |
| CV input | One `cv_detection` run with outcome `ok`, **or** one `cv_comparison` run whose inputs are `ok` | `cv_fusion_cv_run_invalid` |
| Same AOI | Identical `aoi_id` | `cv_fusion_aoi_mismatch` |
| Period | A detection-run fusion names `period ∈ {a, b}`. A comparison fusion names no period | `cv_fusion_period_invalid` |
| Temporal | Per §3 | blocking → `cv_fusion_temporal_offset_exceeded` |

## 3. Temporal semantics (frozen)

**A NAIP image is never labelled as a Sentinel-2 period.** The record states the dates themselves.

- **Recorded on every fusion record and summary:**
  - `naip_acquisition_date` (or `_a` / `_b` for a comparison);
  - `s2_period_a = [start, end]`, `s2_period_b = [start, end]` (from the change run);
  - for each NAIP date, its offset to the period it is associated with.
- **Offset.** `offset_days(date, [s, e])` is `0` if `s ≤ date ≤ e`, otherwise the number of days to the nearer bound. It is always non-negative, with the side recorded as `before`, `within` or `after`.
- **Association.**
  - A single detection run is associated with **one** period, chosen by the request (`period = a | b`). It is never inferred.
  - A comparison run associates image A with period A and image B with period B.
- **Bound.** `max_offset_days = 366`, an untuned, versioned default.
  - Any associated offset > 366 makes the fusion **blocked**: outcome `cv_fusion_temporal_offset_exceeded`, no relation records, and the summary carries the blocking limitation `cv_temporal_offset_exceeded`.
- **Crossing rule** (comparison only). The fusion is blocked with the same code unless both of these hold:
  - `naip_date_a ≤ s2_period_b.start`;
  - `naip_date_b ≥ s2_period_a.end`.
  This ensures no image sits on the wrong side of the other period.
- **Within the bound but nonzero.** Non-blocking limitation `cv_temporal_offset` on every record.
- **Rendering.** The only permitted rendering is: "NAIP image acquired {date} ({n} days {before/after} Sentinel-2 period {A/B}, {start}–{end})".

**Worked example.** Davis, CA. NAIP 2022 vs 2024 compared with an S2 run of June–August 2023 vs June–August 2024:
- **2024 image:** if acquired within the 2024 period, its offset is 0.
- **2022 image** (e.g. 2022-07-15): offset to 2023-06-01 is 321 days, which is within the bound. Records carry `cv_temporal_offset`.
- **A 2020 image** would exceed 366 days and be blocked.

## 4. Coordinate handling

- **Working CRS.** The change run's UTM CRS (WGS84/UTM, EPSG 326xx/327xx).
- **Detection geometry.** Transformed from its native CRS (NAD83/UTM) with pyproj (`always_xy=True`). Vertices are densified to 1 m spacing before transformation, and the operation string is recorded.
  - A ballpark operation adds the non-blocking limitation `cv_crs_transform_ballpark`. NAD83 and WGS84 differ by about 1–2 m in CONUS; this is absorbed by `τ_geo` but disclosed.
- **Event geometry.** Read from the authoritative `change_events.gpkg` feature, not the EPSG:4326 display geometry. It is used exactly as Phase 2 wrote it.
- **Validity.**
  - Invalid geometries (`shapely.is_valid` false) are never repaired. The record gets relation `geometry_invalid` and no other relation.
  - Empty geometries are the same.

## 5. Spatial relation (deterministic)

Parameters (untuned, versioned): `τ_geo = 10.0 m`.
- It is set at one Sentinel-2 G10 pixel edge, which is at least the 6 m NAIP positional specification.
- It is not derived from a measured joint error budget, and the Sentinel-2 geolocation figure is unverified.

Let D be the detection polygon, E the event polygon, and `E⁻ = E.buffer(−τ_geo)` with mitre joins and `quad_segs = 8`. E⁻ may be empty for small events.

| Relation | Rule (evaluated in this order) |
|---|---|
| `geometry_invalid` | D or E invalid or empty |
| `within` | E⁻ is non-empty and `E⁻.covers(D)`. D lies inside the event even after any shift ≤ τ_geo |
| `overlaps` | `area(D ∩ E⁻) > 0`. Part of D lies inside the event under any shift ≤ τ_geo; point or line contact does not count |
| `near_boundary` | distance(D, E) ≤ τ_geo. **Indeterminate:** positional uncertainty prevents a decision |
| `outside` | distance(D, E) > τ_geo |

Notes on the rules:
- Small events whose E⁻ is empty can only be `near_boundary` or `outside`. That is the honest consequence of 10 m pixels and roughly 6 m geolocation.
- No relation implies agreement, causation or support.

**Analysed status of the detection footprint.** This is evaluated against the change run's joint-valid mask on the G10 grid.
- A cell counts when its square intersects `D.buffer(τ_geo, join_style="mitre")` with positive area (all-touched, computed geometrically on the lattice; no raster resampling). Cells outside the joint-valid grid count as not joint-valid.
- `analysed`: all counted cells are joint-valid.
- `not_analysed`: none are.
- `partially_analysed`: otherwise.

**Rendering rule.** `outside` with an analysed status other than `analysed` must not be rendered as "no change detected at this location".

## 6. Records

- **Detections fused.**
  - For a detection run: its `reported` detections, all associated with the requested period.
  - For a comparison run: the `reported` detections of A (associated with period a) and of B (associated with period b). Each record carries that detection's `match_id` and `match_status` as facts.
  - Registration translations are **not** applied in fusion. Each detection keeps its own georeference, and its uncertainty is covered by τ_geo.
- **Invalid detection.** If D is invalid or empty, one record with relation `geometry_invalid` and `event_evidence_id = null`.
- **Pairs.** For each valid D and each event E with relation ∈ {`within`, `overlaps`, `near_boundary`, `geometry_invalid`}, one `cv_fusion` record.
- **Outside every event.** One record with relation `outside_all_events`.
- **Ordering.** The relation enum order is `geometry_invalid`, `within`, `overlaps`, `near_boundary`, `outside_all_events`. Records are sorted by (`detection_id`, relation enum order, `event_evidence_id` with nulls last).
- **Identity.** `fusion_id = "fus_" + sha256(canonical_json(["cv.fusion.v1", change_run_id, cv_input_sha256, detection_id, event_evidence_id or null, relation]))[:24]`.
  - `cv_input_sha256` is the canonical `cv_detections.json` sha256 for a detection run, or `cv_matches.json` sha256 for a comparison.
  - `change_run_id` is the Phase 2 analysis run's own identity. Fusion references Phase 2 events by `evidence_id` and never copies or alters them.
- **Cap.** At most 20,000 records. Beyond that, the outcome is `cv_fusion_cap_exceeded` and only the summary is produced.

## 7. Evidence

### `cv_fusion`

- **Facts:**
  - `origin = "model_output"`, because one side is model output;
  - `fusion_id`, `relation`, `analysed_status`;
  - `detection_evidence_id` (or `match_evidence_id`), `event_evidence_id`;
  - `event_category` and `event_confidence_band`, copied verbatim from the Phase 2 evidence;
  - the dates and offsets from §3.
- **Measurements:**
  - `cv_event_distance` (m; 0 if the two intersect), only on pair records;
  - `cv_temporal_offset_days` (unit `d`), one per record, for the detection's associated date.
- **Limitations:**
  - always `cv_resolution_mismatch` and `cv_geolocation_uncertainty`;
  - `cv_model_not_evaluated` or `cv_evaluation_scope`;
  - `cv_thresholds_untuned`;
  - when applicable: `cv_temporal_offset`, `cv_crs_transform_ballpark`, and any registration limitation inherited from a comparison.
- **Quality:** `confidence_band = "n/a"`. A Phase 2 band is copied as a fact; it is never re-derived.

### `cv_fusion_summary`

- Counts per relation × analysed status × event category.
- The temporal block (§3).
- The run outcome.

## 8. Provenance

Step kinds:
- `cv_crs_transform`: the operation strings;
- `cv_fusion`: the parameters, the input run IDs and the record count.

## Revision log

**2026-12-05, pre-implementation.**
- Exact predicates: `covers`, positive-area overlap, mitre buffer for analysed status.
- Defined which detections are fused for comparisons, and stated that registration translations are not applied.
- Added the invalid-detection record, the relation enum order and `fusion_id` from content hashes.
- Measurement scoping; unit `d` (added to the measurement unit CHECK by migration 0004).
