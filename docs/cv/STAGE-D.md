# CV Stage D: ONNX inference infrastructure and NAIP source adapter

**Date:** 2026-12-08 · **ADR:** ADR-025 (Accepted 2026-12-05) · **Flag:** `AETHER_CV_DETECTION_ENABLED` (default `false`)

> **Status: ONNX inference infrastructure validated; production detector artifact not yet available.**
>
> - **Production RF-DETR model: NOT AVAILABLE.** No trained Aether model and no production ONNX export exist.
> - **Project-owned labels: NOT AVAILABLE.**
> - **CV-E4: NOT STARTED.** No detector accuracy result of any kind exists.
>
> Stage D validates the *engineering boundary* only. The ONNX model used here is a tiny synthetic graph that the
> test suite generates at test time. It is not a detector and not RF-DETR, and nothing it outputs says anything
> about object detection quality.

## What Stage D adds

```text
NAIP (Planetary Computer STAC)          [naip.py: discovery, allow-list, SAS via GDAL config, admission]
        ↓
validated image window + window_sha256  [source.py: unchanged cv.source.v1 §4 checks; lazy window read]
        ↓
ONNX Runtime 1.32.0, CPU only           [onnx_detector.py: manifest, sha256 pin, session, I/O validation]
        ↓
§6 decoding (no threshold)              [onnx_detector.decode]
        ↓
cv.postprocess.v1 → cv.match.v2 → cv.fusion.v1 → CV evidence   (all unchanged)
```

| Module | Role |
|---|---|
| `model_manifest.py` | `cv.model_manifest.v1`. Strict schema (unknown or missing keys refuse) carrying family, variant, weights ID, `model_sha256`, runtime and version, execution provider, opset, preprocessing and decoder IDs, I/O names and shapes, class map. `synthetic_test` vs `production` classes. No paths |
| `onnx_detector.py` | Reads the model bytes once, checks sha256 **before** any session exists, then builds the session from the same bytes. `providers=["CPUExecutionProvider"]` only (asserted). Single-threaded sequential session. Validates the I/O signature against the manifest and validates every output. Applies the §6 decoding. `load_served_detector` accepts `production` manifests only |
| `naip.py` | Catalogue licence recorded **as supplied**. Single-item rule. Asset `image` only. Exact-host href allow-list. SAS token passed only as GDAL `AZURE_STORAGE_SAS_TOKEN` on `/vsiaz/`. COG header → `SourceCandidate` → unchanged `admit_source`. At most 3 attempts with C1 back-off |
| `source.py` | Accepts a lazy `WindowReader` (reads only the admitted window), plus a catalogue-record pass-through. In-memory behaviour is unchanged |
| `detector.py` | `DetectorIdentity.manifest` (optional, serialised only when present) and `synthetic` |
| `evidence.py`, `postprocess.py`, `persistence.py`, `pipeline.py` | Catalogue facts on `cv_source_image` (real sources only). Runtime and manifest facts on ONNX detection summaries. Platform tag in ONNX `cv_inference` provenance. `synthetic` taken from the identity. `detect_image`. Real-source runs are refused at persistence (see Limitations) |
| `errors.py`, `versions.py` | The `cv.source.v1` §7 codes `cv_no_item`, `cv_asset_missing`, `cv_href_not_allowed`, `cv_read_failed`. Stage D constants are kept **outside** `VERSIONS` |

Stage C is untouched in behaviour: the Stage C CV-E2 runner output is byte-identical to the committed hashes
(sha256 of the runner JSON `92245aa5…dc76`).

## Dependencies

| Package | Version | Scope | Licence (verified 2026-12-08) | Hash |
|---|---|---|---|---|
| `onnxruntime` | 1.32.0 | runtime | MIT: bundled `onnxruntime/LICENSE`, "Copyright (c) Microsoft Corporation"; `ThirdPartyNotices.txt` bundled | wheel cp313 manylinux_2_28 x86_64 `02ea12a28c069ea8510093d95a7f6ff8126bfd9fc5c0d3381c03b80fb2b424ba` (in `uv.lock`) |
| `flatbuffers` | 25.12.19 | runtime (ORT dep) | Apache-2.0 | `uv.lock` |
| `protobuf` | 7.36.2 | runtime (ORT dep) | BSD-3-Clause | `uv.lock` |
| `onnx` | 1.23.2 | **dev only** (builds the test model) | Apache-2.0: bundled `licenses/LICENSE` + `NOTICE` | wheel cp312-abi3 `7abf381d278f31ac62487fddedc9dd42da842dce94d5d43536836ee3efdf4a2b` (in `uv.lock`) |
| `ml-dtypes` | 0.7.0 | dev (onnx dep) | Apache-2.0 | `uv.lock` |

- Not added: PyTorch, `rfdetr`, CUDA, Ultralytics or any model weights.
- `onnxruntime` is imported only by `aether.cv.onnx_detector`. Importing the API app or the worker does not load it (tested).
- Licence report: 0 unknown, 0 denied.

## Runtime and preprocessing

- **Runtime.**
  - `onnxruntime==1.32.0`; the installed version must equal the pin.
  - Provider is `CPUExecutionProvider` only; the wheel also offers `AzureExecutionProvider`, which is never registered.
  - Session options: intra/inter-op threads 1, `ORT_SEQUENTIAL`, `ORT_ENABLE_BASIC`, `use_deterministic_compute`.
  - No GPU path exists.
- **Preprocessing** `cv.preprocess.rgb8_div255_imagenet_nchw512.v1` (detector §5, unchanged):
  - 512 px tiles, stride 448, last origin anchored, high-side zero padding;
  - RGB uint8 / 255, ImageNet mean/std, NCHW float32;
  - no resize or augmentation.
- **Decoding** `cv.decode.cxcywh_sigmoid_argmax.v1` (detector §6): sigmoid, per-query argmax with ties to the lower index, normalised cx/cy/w/h → tile px in float64, no threshold.
- **Both identifiers are PROVISIONAL for RF-DETR.** They implement the contract text. They have **not** been verified against an RF-DETR export, and the output names, query count and logit layout of a real export are unknown. Stage E must verify them; any difference is a `cv.detector` version bump (detector §5).

## The synthetic test model (`tests/cv_onnx_fixture.py`)

- **Construction.** Generated with `onnx` at test time, never committed. It is a fixed graph: `logits = L + mean(tile)·P`, `boxes = B`.
- **Query table.** Its 8 queries cover two reportable `building` boxes, an inactive class, an unmapped (out-of-vocabulary) index, a below-floor score, a degenerate box, a NaN logit and a tile-edge box.
- **Probe.** One probe logit depends on the tile mean, which proves the tile content reaches the runtime.
- **Identity.**
  - Manifest: `artifact_class: synthetic_test`, `model_id: aether.cv.synthetic_test.boundary`, `model_family: synthetic-test`.
  - The manifest parser refuses a `synthetic_test` model that names RF-DETR or uses the production ID.
  - Its evidence carries `cv_synthetic_detector`, `cv_model_not_evaluated` and `cv_score_uncalibrated`.
  - The serving loader refuses it.

## CV-E2 (Stage D)

`tests/unit/test_cv_onnx_determinism.py` runs `tests/cv_e2_onnx_runner.py`, which goes model generation → hash-verified load → A/B detection → `cv.match.v2` → `cv.fusion.v1` → evidence. Every surface is byte-identical across 3 fresh processes (`PYTHONHASHSEED=random`) and 2 in-process runs.

Values on this platform (Linux x86_64, Python 3.13, onnx 1.23.2, onnxruntime 1.32.0, GDAL 3.12.4). Cross-machine identity is **not** claimed:

| Surface | sha256 |
|---|---|
| synthetic `model_sha256` | `7d8d8b81ad4e380fd3f73b88672c41f5c41b8075edd797631ee95f90c4f6d35d` |
| detector identity | `3c2fcfd71a1451b481c3461358a0bedcf8f3f96c74735eeee22b588e139829b6` |
| `input_tensors_sha256` (A) | `38bf96397d549c080f55503168e1670af035a67ae3e64aae4de1c0b5a363c3ff` |
| `cv_detections.json` (A / B) | `8a2a6873c5f98299e0d1cdb67cbaf6f5559e6dad46a641ac52139a92a5160e8f` / `b834f7a1efd76a58458d425325a7a5eba431a1650e349d2bfb3a6f979dfa66e4` |
| `cv_detections.gpkg` | `f73f59ea8c6d302f96a82b52d4ccec2df3bc297ab4de8fb4af4b0471bf9dbf43` |
| `cv_matches.json` | `bbb05e27f0fb158073c3f04de1c9f8fc04ed9dc3e9641b2fae06deb89dbddb5e` |
| registration | `f72b25b9e07667b3718d0900cf72cde68ab762c5958688089b4af25549acaf21` (equal to Stage C `registration_pass`: same image pair) |
| `cv_fusion.json` | `16890e2a74695e2d3c39a1c95e1c2fe1ea09559913d7b9b6693661b70abec674` |
| evidence bundle | `6e80e011c14f62da85df11b695d969efed6b7c9a450d062a24a606022b4c02c2` (corrected 2026-12-11; was `0b7ff5de…468e`, see `STAGE-E.md` §Defect fixed) |
| request keys | `ea8e60d45a1e` / `09e8012a909a` / `a16a3a47ae1f` / `ab79866daa9d` |

The model hash depends on the `onnx` serialiser version. It is pinned through `uv.lock`, not as a test constant.

## Failure behaviour (all fail closed; tested)

| Condition | Result |
|---|---|
| Model missing, unreadable, not a file, > 1 GiB, or sha256 ≠ manifest | `cv_model_unavailable` (no session is created) |
| Manifest: unsupported version, unknown or missing key, wrong runtime/version/provider/opset/preprocessing/decoder/input size/score semantics, NaN, non-object, > 64 KiB, synthetic model naming RF-DETR | `cv_model_unavailable` |
| Excluded or unknown class in the class map | `cv_model_vocabulary_invalid` |
| Installed onnxruntime ≠ 1.32.0; session providers ≠ [CPU]; I/O signature ≠ manifest | `cv_model_unavailable` |
| Corrupted model with a matching hash; model with external data | `cv_inference_failed` (session creation) |
| Runtime exception on any tile; wrong input tensor; output count, rank, shape or dtype ≠ manifest | `cv_inference_failed`: the whole run fails, no partial detections |
| NaN/Inf score or box, invalid box, out-of-range class, inactive class, below-floor score | Passed through unchanged; `cv.postprocess.v1` step 0–4 drops and counts them (`non_finite`, `degenerate`, `out_of_vocabulary`, `inactive_class`, `below_floor`) |
| Served model not configured, or configured with a `synthetic_test` manifest | `cv_model_unavailable` (the current production state) |
| Sentinel-2 / non-`naip` item, S2 product ID | `cv_source_not_allowed` (before any read) |
| No item; no item covering the AOI | `cv_no_item`; `cv_aoi_not_within_single_item` |
| No `image` asset; href off the allow-list (scheme, host, port, user info, path, `..`, query, extension) | `cv_asset_missing`; `cv_href_not_allowed` (GDAL never called) |
| Missing or non-EPSG CRS, item/COG CRS mismatch, non-UTM; rotated transform; GSD ≠ 0.6 m (0.3 and 1.0 m rejected, never resampled); item `gsd` disagreement; non-uint8; 2 bands or wrong `eo:bands` order; missing `datetime`; `naip:year` mismatch or missing | `cv.source.v1` §4 code |
| Catalogue without a licence field; malformed STAC item; transport failure after 3 attempts | `cv_read_failed` (error details carry exception type names only) |

## Security

- **Model loading.**
  - Model paths come only from server settings (`AETHER_CV_MODEL_MANIFEST_PATH`, `AETHER_CV_MODEL_PATH`), never from a request or the manifest.
  - There is no download, "latest" or fallback model.
  - A model with external data cannot make the runtime open other files.
- **URLs.**
  - Only fixed endpoints are contacted: the PC STAC API and the PC token endpoint.
  - Asset hrefs must pass the exact-host allow-list before GDAL.
- **Tokens.** The SAS token is never in a URL, log, error, provenance step or evidence. Tests check provenance, evidence, request keys, error details and captured logs at DEBUG.
- **Code safety.** There is no subprocess, `eval`/`exec`, pickle or archive extraction in `aether/cv`. Catalogue and manifest content is treated as data only.
- **Analyst isolation.** CV evidence stays out of `analyst.v2`: the packet is byte-identical after an ONNX CV run is persisted (tested).

## NAIP: what is and is not demonstrated

- **Demonstrated offline:**
  - discovery and the single-item rule;
  - the allow-list and licence recording;
  - every §4 admission check on real GeoTIFF headers (tiny synthetic files written at test time);
  - window reads equal to a direct read, with no resampling;
  - retries and token hygiene.
- **Observed live (metadata only, 2026-12-08):**
  - collection `license: "proprietary"`, no licence link, FSA as licensor;
  - blob host `naipeuwest.blob.core.windows.net`, `naip:year` as a string, `proj:code`;
  - `eo:bands` R, G, B, NIR;
  - the token endpoint returns `token` and `msft:expiry`.
- **Not demonstrated:**
  - no real NAIP pixel has been read through `GdalAzureOpener`;
  - S-L1 evidence (FSA Notice AP-26; USDA data.gov public-domain label) is recorded in the licence register, but **owner confirmation is pending**;
  - the first real read must follow that confirmation.
  - *Historical (Stage D state); superseded: S-L1 owner decision recorded 2026-12-12 as cv.licence_admission.v1 (`docs/cv/CV-LICENCE-ADMISSION-CONTRACT.md`). First real reads through `GdalAzureOpener`: 2026-12-13, Stage E pilot (`docs/cv/STAGE-E.md`).*

## Limitations

- **No production detector.** Every Stage D result comes from the synthetic test model.
- **Preprocessing and decoding are provisional** for RF-DETR (see above).
- **Real-source persistence is refused.**
  - Source §5 requires real windows to be stored as content-addressed artifacts referenced by `cv_source_image`, and that needs an additive artifact kind (a migration). It is not built.
  - `persist_detection` therefore refuses non-synthetic runs (`cv_source_not_allowed`). Real NAIP evidence cannot exist without its window artifact.
- **No refusal evidence.** A refused source read raises `CvRefused`; source §7's refusal evidence item is not produced (same as Stage C).
- **No API, worker job or UI** for CV (Stage F).
- **Determinism is per platform and library build.** It is established on one machine only.

## Tests

| Suite | Count |
|---|---|
| `tests/unit/test_cv_onnx.py` (manifest, hash pin, runtime pin, provider, signature, decoding, failures, postprocess hand-off, tile boundary, AOI clipping, repeat inference, evidence and provenance, served loader) | 58 |
| `tests/unit/test_cv_naip.py` (discovery, allow-list, admission refusals, licence as supplied, retries, token hygiene, signer, opener, persistence refusal) | 25 |
| `tests/unit/test_cv_onnx_determinism.py` (CV-E2 Stage D) | 1 |
| `tests/integration/test_cv_persistence_db.py` (+1: synthetic ONNX run persisted with identity; analyst packet byte-identical) | 1 new |

## Stage E (next)

Stage E covers:
- project-owned NAIP annotations under `cv.eval.v1` §4 (two-person review, block splits, held-out year, hard negatives);
- offline RF-DETR Small fine-tuning, outside the API lock;
- ONNX export and verification of the §5/§6 identifiers against it;
- a `production` model manifest;
- real-window artifact storage;
- CV-E4, including registration-gate step 3.

`analyst.v3` remains blocked on CV-E4 acceptance and the Phase 3 gates (ADR-025 Decision 11).
