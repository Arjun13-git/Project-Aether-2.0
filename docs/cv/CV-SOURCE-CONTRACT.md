# CV source contract (`cv.source.v1`)

**Status:** Frozen (rev. 2026-12-05, pre-implementation; see Revision log) · **Implementation:** Stage C (deterministic, model-free core; synthetic only); Stage D (NAIP adapter implemented and tested offline); Stage E (first real NAIP reads 2026-12-13: 17 dataset windows, stored outside git; `docs/cv/STAGE-E.md`) · **Governing ADR:** ADR-025 (Accepted 2026-12-05) (VHR CV evidence layer) · **Feature flag:** `cv.detection` (off by default)

This contract defines which imagery may reach the detector, how it is selected and read, and what is recorded about it. An implementation must not choose any value this document fixes. Changing any value is a version bump (`cv.source.v2`).

## 1. Scope and separation from Sentinel-2

- The only accepted source in v1 is **USDA NAIP** from the Planetary Computer STAC collection `naip`.
- **Sentinel-2 data (any collection, any product, any composite or display artifact) is never passed to the detector.** The source reader is a separate module. It has no code path that accepts an Earth Search item, a Sentinel-2 artifact, or a Phase 1/2 artifact ID. A request that names one fails with `cv_source_not_allowed` before any read.
- NAIP is never used for any Phase 1/2 spectral measurement, composite, index or change rule. I-16 (one collection per analysis) is unaffected, because a CV run is not an analysis run (§9).
- User-uploaded imagery, screenshots, basemap tiles and any other VHR source are rejected with `cv_source_not_allowed`.
- **Synthetic sources (engineering only).** Source `synthetic` exists for tests and the Stage C engineering build.
  - Its `item_id` must start with `synthetic:`.
  - Its evidence carries `facts.origin = "synthetic"`, the attribution `"Synthetic test imagery; not an observation"` and the non-blocking limitation `cv_synthetic_source`.
  - It is constructed in code only; no API path or setting can create one.
  - A synthetic source never claims a real place, date or sensor, even though it carries a georeference and an acquisition date so that the contracts can be exercised.
- The set of accepted `source` values is exactly {`usda_naip`, `synthetic`}. Anything else, including any Sentinel-2 or Earth Search identifier or collection, gives `cv_source_not_allowed`.

## 2. Licence and access conditions

These conditions come from the licence register (§F, NAIP row; status `PERMITTED_WITH_CONDITIONS`):

| ID | Condition |
|---|---|
| S-L1 | **Before the first real NAIP read (Stage D),** record the USDA FSA primary statement of NAIP's public-domain status, by URL and quotation, in the licence register. Until then, Stage C uses synthetic imagery only. |
| S-L2 | Attribution travels with every CV artifact, evidence item and UI display, using the `attribution` string in §8. |
| S-L3 | No NAIP pixel data is committed to the repository (ADR-023 §4 still applies). Test fixtures for CV are synthetic. |
| S-L4 | Access is via Planetary Computer STAC and SAS-signed blob reads. The requester-pays AWS and Earth Search `naip` buckets are not used. |
| S-L5 | SAS tokens are secrets. They are never logged, persisted, placed in provenance, returned by the API or written into errors. Provenance records the href with the query string removed. |

## 3. Discovery

- STAC API: `https://planetarycomputer.microsoft.com/api/stac/v1`, collection `naip`.
- Search: `intersects` = the AOI geometry (EPSG:4326) and `naip:year` = the requested year (an integer from the request).
- **Single-item rule.** v1 requires one item whose footprint (item `geometry`) **contains** the whole AOI. Multi-item mosaicking is not supported.
  - If no single item contains the AOI, the outcome is `cv_aoi_not_within_single_item`.
  - If several items contain it, pick the item with the lexicographically smallest `id`. Record all candidate IDs in the provenance step.
- **Asset.** Only the asset with key `image` (a COG) is read. If it is missing, the outcome is `cv_asset_missing`.
- **Href allow-list.** The href scheme is `https`, the host is the exact blob host observed in recorded STAC responses at Stage D (recorded in the C1-style allow-list constant), and the path prefix is `/naip/`. Anything else fails with `cv_href_not_allowed` before GDAL sees it.

## 4. Admissibility (all checks run before inference; any failure rejects the item)

The checks run in the order of this table, after the §1 source check. The first failing check sets the outcome.

| Check | Rule | Failure code |
|---|---|---|
| Date | The item has a single `datetime`, not a range. Its UTC calendar date is the **acquisition date**. Its year equals `naip:year` | `cv_acquisition_date_invalid` |
| CRS | Projected UTM: EPSG 26901–26923 (NAD83 / UTM) or 32601–32660 (WGS84 / UTM north). The CRS must parse in pyproj with its EPSG authority code | `cv_crs_unsupported` |
| Geotransform | North-up with no rotation or shear: `b = d = 0`, `a > 0`, `e < 0` | `cv_geotransform_unsupported` |
| GSD | The pixel size from the COG geotransform is in [0.55, 0.65] m on both axes. The item `gsd` property, if present, agrees within 0.01 m. v1 is trained and evaluated at 0.6 m only. 0.3 m, 0.5 m and 1.0 m imagery are rejected. No resampling is performed | `cv_gsd_unsupported` |
| Dtype | `uint8` for all bands | `cv_dtype_unsupported` |
| Bands | Count is 3 or 4. Bands 1–3 are red, green and blue. Band 4, if present, is NIR. Order is taken from asset `eo:bands` names when present; otherwise the NAIP convention R, G, B, N is assumed **and** recorded as `band_order_source = "naip_convention"` | `cv_bands_unsupported` |
| Footprint | The AOI (transformed to the item CRS) lies within the item image bounds. This is the Stage C equivalent of the single-item rule in §3 | `cv_aoi_not_within_single_item` |
| AOI size | AOI geodesic area ≤ 10 km² (an untuned engineering limit on CPU time) | `cv_aoi_too_large` |
| Window size | The AOI bounding window (§5) is at least 128 × 128 px | `cv_aoi_too_small` |

The detector uses **RGB only**. NIR is not read by `cv.detector` (v1 or v2); its presence is recorded as a fact.

## 5. Reading

- **Window.** The AOI bounding box is transformed to the item CRS with pyproj (`always_xy=True`). It is expanded by 32 px on each side and snapped outward to whole pixels. It is clipped to the image bounds. Only bands 1–3 are read, with no resampling.
- **Nodata.** A pixel is nodata only if the COG declares a nodata value and all three RGB values equal it. If no nodata is declared, every pixel is valid.
- **Valid mask.** A pixel is *inspectable* if it is valid **and** its centre lies inside the AOI polygon (transformed to the item CRS).
- **Content address.** `window_sha256` is the sha256 of the window's raw bytes: C-order `uint8` array, shape (3, height, width), band order R, G, B.
  - Real (NAIP) windows are stored as content-addressed artifacts (ADR-018, Stage D) under the licence conditions in §2.
  - Synthetic windows are **not** stored. They are regenerated from code and identified by `window_sha256` alone.
- **Window identity.** `window_identity = [source, item_id, crs_epsg, window_transform (6 floats), width, height, window_sha256]`. This identity enters detection IDs (postprocess §5) and request keys.

## 6. Temporal record

Each source image records its acquisition date (§4). How a NAIP date relates to Sentinel-2 periods is defined only in `cv.fusion.v1` §3. The source contract never labels a NAIP image as "period A" or "period B".

## 7. Outcomes

`ok` · `cv_source_not_allowed` · `cv_no_item` · `cv_aoi_not_within_single_item` · `cv_asset_missing` · `cv_href_not_allowed` · any §4 failure code · `cv_read_failed` (transport; at most 3 attempts with the C1 back-off policy).

A failed outcome produces no detection evidence. It produces a `cv_source_image` evidence item with that outcome, so the refusal is itself recorded.

## 8. Evidence: `cv_source_image`

| Field | Value |
|---|---|
| `kind` | `cv_source_image` |
| `facts.origin` | `"observation"` for `usda_naip`; `"synthetic"` for `synthetic` |
| `facts` | `source = "usda_naip"`, `stac_api`, `collection = "naip"`, `item_id`, `candidate_item_ids[]`, `acquisition_date` (ISO date), `naip_state` (item property, if present), `crs_epsg` (allow-listed identifier), `bands_present` (`"rgb"` or `"rgbn"`), `band_order_source`, `outcome`, `licence_status_ref = "LICENSE-REGISTER §F NAIP"`, `attribution` |
| Measurements | `cv_gsd_x`, `cv_gsd_y` (m); `cv_window_width_px`, `cv_window_height_px` (px); `cv_inspectable_area` (m², pixel count × pixel area in the item's UTM CRS with the C3 §7 areal scale factor); `aoi_area` (referenced, not recomputed) |
| `artifact_ids` | The window artifact (sha256) |
| `geometry` | The window footprint (EPSG:4326) |
| `attribution` | `"NAIP imagery: USDA Farm Production and Conservation Business Center, Geospatial Enterprise Operations"`. Originally provisional (from FSA website policy as quoted in the Earth Engine catalogue), final since S-L1 was met. The verbatim USDA credit wording is recorded separately in the admission record (`attribution.credit_requested`) |

## 9. Run identity

- A CV source read belongs to a **CV run**, stored in a new `cv_runs` table (migration 0004).
- A CV run is never a row in `analysis_runs`, so the Phase 1/2 `type` CHECK is unchanged.
- The CV run's idempotency key is the sha256 of the canonical JSON of:
  - `aoi_id`, `naip_year`;
  - every CV contract version;
  - the model identity (`cv.detector.v2` §2; unchanged from v1);
  - the parameters.

## 10. Provenance steps (additive kinds)

- `cv_source_search`: request, candidate IDs, chosen ID and reason.
- `cv_source_read`: href without query string, window, `window_sha256`, GDAL version, attempts.
- `cv_source_rejected`: code and the checked value.

## Revision log

**2026-12-05, pre-implementation (Stage B amendment for Stage C).** None of these changes relaxes a rule.
- Added the synthetic source, its marking and the `cv_synthetic_source` limitation.
- Fixed the exact accepted-source set.
- Made the check order explicit, and added a footprint check as the Stage C stand-in for the single-item rule.
- Synthetic windows are not stored.
- Defined `window_identity`.

**2026-12-08, Stage D (adapter; additive, nothing relaxed).**
- **§3 allow-list host recorded.** `naipeuwest.blob.core.windows.net`, observed in a live Planetary Computer STAC response (collection `naip`, metadata only).
  - Allowed: scheme `https`, exactly that host, no port, user info, query or fragment, path under `/naip/` ending `.tif`, no `..` or `//` segments.
  - Anything else gives `cv_href_not_allowed` before GDAL is called.
- **Licence recorded as supplied.** The `naip` collection's `license` (observed: `"proprietary"`, no licence link), its licence links and its licensor providers (observed: "USDA Farm Service Agency") are recorded verbatim in `cv_source_search` and in `cv_source_image` facts (`licence_as_supplied`). No licence is assumed or rewritten. A collection record without a licence field fails with `cv_read_failed`.
- **S-L4 / S-L5.** Reads use an anonymous SAS token from the fixed token endpoint. The token is passed to GDAL only as the `AZURE_STORAGE_SAS_TOKEN` configuration option on a `/vsiaz/naip/<key>` path, so it never forms part of a URL, error, log line, provenance or evidence (tested).
- **§4 checks.** The header facts (CRS, transform, dtype, band count, nodata) come from the COG itself.
  - An item `proj:code` / `proj:epsg` that disagrees with the COG CRS, or a COG without an EPSG CRS, gives `cv_crs_unsupported`.
  - An item `naip:year` (a string in Planetary Computer) that differs from the requested year gives `cv_acquisition_date_invalid`.
  - Only the admitted window is read (bands 1–3, whole pixels, no resampling).
- **§7 outcomes.**
  - `cv_no_item`, `cv_asset_missing`, `cv_href_not_allowed` and `cv_read_failed` are now registered codes.
  - A malformed catalogue response gives `cv_read_failed`; a non-`naip` item gives `cv_source_not_allowed`.
  - Transport failures get at most 3 attempts with the C1 back-off (1 s, 2 s).
- **§5 storage.** Storing real windows as content-addressed artifacts needs an additive artifact kind and is **not built in Stage D**. Until it exists, persisting a non-synthetic run is refused (`cv_source_not_allowed`), so no real-source evidence can exist without its window artifact.
- **S-L1 (authoritative current status).** S-L1 owner decision recorded 2026-12-12 as cv.licence_admission.v1. Record `docs/cv/naip-licence-admission.v1.json`; contract CV-LICENCE-ADMISSION-CONTRACT. The USDA statements are quoted there by URL, retrieval date and hash. All adapter tests use tiny synthetic GeoTIFFs written at test time. The first real NAIP reads (17 Stage E dataset windows, 2026-12-13) went through this adapter unchanged in its rules; see `docs/cv/STAGE-E.md`.
