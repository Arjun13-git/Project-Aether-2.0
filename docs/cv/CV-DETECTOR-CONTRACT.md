# CV detector contract (`cv.detector.v2`)

**Status:** Frozen, v2 (2026-12-12; supersedes `cv.detector.v1`, whose text is kept unchanged in `CV-DETECTOR-CONTRACT-v1.md`; see Revision log) · **Implementation:** Stage C (deterministic, model-free core; synthetic only); Stage D (ONNX Runtime boundary, test-generated synthetic model only; **no production model exists**) · **Governing ADR:** ADR-025 (Accepted 2026-12-05)

This contract defines:
- the model identity;
- the vocabulary;
- the serving runtime;
- the exact input tensor;
- what the detector returns to `cv.postprocess.v1`.

## 1. Framing

RF-DETR Small is the **selected engineering baseline**. It was chosen because it offers:
- a permissively licensed detector and weights path;
- documented ONNX export with CPU inference;
- a maintained fine-tuning path.

Its suitability for Aether's overhead task is **unestablished** until CV-E4 (`CV-EVALUATION-PROTOCOL.md`). No document, UI or report may call it the "best", "accurate" or "state-of-the-art" overhead detector.

## 2. Model identity

### 2.1 Base model (upstream, reviewed 2026-12-04; not downloaded)

| Field | Value | Source |
|---|---|---|
| `detector_family` | `rf-detr` | github.com/roboflow/rf-detr |
| `detector_variant` | `RFDETRSmall` (detection), `size = "rfdetr-small"` | `src/rfdetr/variants.py` |
| `source_repository` | `https://github.com/roboflow/rf-detr` | — |
| `source_version` | `rfdetr==1.13.0` (PyPI; reviewed version). See the pin rule below | pypi.org/pypi/rfdetr/json |
| `base_weights_identifier` | `rf-detr-small.pth` ← `https://repo.roboflow.com/rfdetr/small_coco/checkpoint_best_regular.pth` | `src/rfdetr/assets/model_weights.py` |
| `base_weights_upstream_md5` | `fb37061c1af7bace359c91b723a8d5c1` (as recorded in upstream code) | same |
| `base_weights_sha256` | **Not obtainable without downloading.** Computed on first fetch in Stage E, then frozen in the model manifest. The fetch fails closed if the MD5 does not match | — |
| `model_license` | Apache-2.0 ("RF-DETR Nano, Small, Medium and Large detection — Apache 2.0", README licence table) | README |
| `pretraining_data` | COCO (stated by the docs). The paper reports Objects365 pretraining for at least the segmentation models; whether the published Small detection checkpoint also saw Objects365 is **UNVERIFIED** | rfdetr docs; arXiv 2511.09554 |
| `backbone` | DINOv2 (code Apache-2.0) | README; dinov2 LICENSE |
| `input_resolution` | 512 × 512 | README model table |

**Pin rule.**
- `rfdetr` 1.13.0 was released on 2026-12-04, the day of review.
- Stage E pins the then-current release only after re-checking the README licence table for the Small detection row.
- The base weights are identified by URL and MD5 plus the computed sha256, never by package version alone.

**Excluded variants.**
- Atto, Femto, Pico, XL and 2XL detection and the NAS models are under PML 1.0 and are excluded.
- The Nano, Medium and Large Apache-2.0 variants are not part of v1 or v2. Using one is a version bump.

### 2.2a Detector identity (vendor-neutral; every detector, real or fake)

Every detector exposes an identity that is separate from its detections:

| Field | Meaning |
|---|---|
| `detector_contract` | `cv.detector.v2` |
| `detector_kind` | `onnx` (Stage D+) or `fake` (Stage C engineering only) |
| `model_id`, `model_version` | e.g. `aether.cv.building.rfdetr_s` / `1`; the fake detector uses `aether.cv.fake` / `1` |
| `model_sha256` | ONNX detector: the sha256 of the served ONNX file. Fake detector: the sha256 of its canonical script JSON |
| `class_index_map` | Ordered `(index, class)` pairs. Every class must be in the vocabulary (§3), otherwise load fails with `cv_model_vocabulary_invalid`. An excluded class name always fails |
| `input_size` | 512 |
| `score_semantics` | `uncalibrated_detector_score`. A score is never a probability |
| `runtime` | Name/version string pairs (e.g. onnxruntime version and session options). For the fake detector: `{"name": "fake"}` |

**Detector interface.**
- A detector receives one normalised tile tensor (§5) and its tile key.
- It returns per-query records `(query_index, class_index, score, xmin, ymin, xmax, ymax)` in tile pixel coordinates.
- Vendor-specific decoding (for example RF-DETR's mapped-class argmax and sigmoid, §6) belongs inside that detector's adapter, never in postprocess.

**Fake detector (Stage C).** The fake detector:
- returns scripted records, deterministically;
- has no ML dependency and does not read pixel values;
- carries the non-blocking limitation `cv_synthetic_detector` on all of its evidence;
- has outputs that say nothing about any real detector's performance.

### 2.2 Served model (project artifact; produced in Stage E)

The **model manifest** (`cv_model_manifest.json`, an artifact) contains:
- `model_id` = `aether.cv.building.rfdetr_s`, and `model_version` (e.g. `1`);
- the base identity (§2.1);
- the training-dataset manifest sha256 (CV-EVALUATION-PROTOCOL §3);
- the training config hash, seed and the PyTorch, rfdetr, CUDA and driver versions;
- `onnx_sha256`, `onnx_opset = 17`;
- `class_index_map` (§3), and the normalisation constants (§5).

Served weights are **never in git** (ADR-023). They are fetched from a project-controlled location and verified by `onnx_sha256` before a session is created. A mismatch means the feature is disabled with `cv_model_unavailable`, and deterministic Phase 1–3 results are unaffected.

## 3. Vocabulary (frozen, civilian)

| Class | Status (v1 and v2) | Definition |
|---|---|---|
| `building` | **Active** | A permanent roofed structure, labelled as an axis-aligned box around the visible roof outline. Labelling rules are in CV-EVALUATION-PROTOCOL §4 |
| `solar_array` | **Deferred** | Not trained, served or emitted until a labelled source with a verified licence exists (Bradbury dataset licence UNVERIFIED; see the register). Activation requires a new detector version and its own CV-E4 |

**Permanently excluded** (never trained, never mapped, never emitted, never accepted from a request): person, any vehicle, aircraft, ship or boat, military or tactical object, weapon, and any arbitrary or user-defined class.

**Class mapping.**
- `class_index_map` maps model output indices to vocabulary classes. Any output index not in the map is **dropped** and counted (`cv_out_of_vocabulary_count`).
- COCO-pretrained class heads are never served. Only the fine-tuned head over the active vocabulary is exported.
- An API request cannot name a class. The vocabulary is a server constant.

## 4. Runtime

| Item | Value |
|---|---|
| Serving runtime | `onnxruntime==1.32.0` (PyPI, released 2026-11-13, MIT per PyPI metadata, `requires_python >=3.11`). Wheel `onnxruntime-1.32.0-cp313-cp313-manylinux_2_28_x86_64.whl`, sha256 `02ea12a28c069ea8510093d95a7f6ff8126bfd9fc5c0d3381c03b80fb2b424ba` |
| Licence condition | The LICENSE text is UNVERIFIED (the GitHub repository returned 404 on 2026-12-04). Before the dependency enters the lock file, read the licence file bundled in the installed wheel's `dist-info` and record it. A licence other than MIT blocks adoption |
| Execution provider | `CPUExecutionProvider` only. Other providers are not registered in serving |
| Session options | `intra_op_num_threads = 1`, `inter_op_num_threads = 1`, `execution_mode = ORT_SEQUENTIAL`, `graph_optimization_level = ORT_ENABLE_BASIC`, `use_deterministic_compute = True` (documented property; its effect on the CPU EP is unverified, so the golden tests in §7 are the proof) |
| Process isolation | Inference runs in the worker, never in the API process. PyTorch, `rfdetr`, `onnx` and CUDA are **not** serving dependencies; they live in an offline `cv-train` environment only |
| Not used | TensorRT, OpenVINO, INT8 or FP16 quantisation (any of these is a version bump) |

## 5. Input tensor

- **Tiling** (deterministic). Tile size 512 × 512 px, stride 448 px (64 px overlap).
  - Tile origins along each axis are `0, 448, 896, …`. The last origin is anchored at `max(0, W − 512)`, and duplicates are removed.
  - If the window is smaller than 512 px on an axis, the tile is padded on the high side with zeros, and padded pixels are not inspectable.
  - Tiles are processed in row-major order of (row origin, column origin).
- **Skip rule.** A tile whose inspectable fraction is < 0.05 is not run. Its inspectable pixels are counted as `not_inspected`.
- **Normalisation.**
  1. `x = uint8 / 255.0` as float32.
  2. Per channel, `(x − mean) / std` with mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]` in RGB order.
  3. Layout is NCHW, batch size 1.
  4. These constants must equal those used in training; Stage E confirms them against the `rfdetr` source. If they differ, the constants are changed and this contract version is bumped before any evidence is produced.
- **No other transform.** No resizing, colour adjustment or augmentation at inference.

## 6. Output (to `cv.postprocess.v1`)

Per tile, the raw ONNX outputs are:
- **boxes:** normalised `(cx, cy, w, h)` per query;
- **class logits:** one row per query, `num_logits` wide. For RF-DETR this is `num_classes + 1`: one slot per trained class plus a **trailing no-object slot** (rfdetr 1.13.1, `export/_runtime/adapters.py`).

Let `M` be the set of logit indices that appear in the manifest's `class_index_map` (§3). For each query the detector stage applies only:
1. **Mapped classes only.** It reads the logits at the indices in `M` and nothing else. An index outside `M` (the RF-DETR no-object slot, or any other unmapped slot) never competes, never produces a record and is never counted.
2. **Class.** The index in `M` with the largest logit. Ties go to the lower index.
3. **Score.** The sigmoid of that logit, in float64. Each class is scored independently; no softmax and no comparison with the no-object slot. This is what upstream does: `export/_runtime/decode.py` scores every slot with a sigmoid and removes the background slot before ranking.
4. **Non-finite.** If any logit in `M` for that query is NaN or ±inf, the record's score is NaN. A NaN or infinite box value is passed on unchanged. `cv.postprocess.v1` step 0 drops and counts the record (`non_finite`), as before.
5. **Box.** Conversion to tile pixel coordinates `(xmin, ymin, xmax, ymax)` in float64.

It applies no threshold. Everything else, including the floor, `τ_det`, suppression and the inactive-class drop, belongs to `cv.postprocess.v1`, which is unchanged.

**Consequences.**
- The no-object slot can no longer hide a `building`. Whether a query becomes a detection depends only on its `building` score and the postprocess rules.
- A query with a low `building` logit still yields a record, with a low score; the postprocess floor removes it.
- An ONNX adapter never emits an index outside `M`, so `cv_out_of_vocabulary_count` from an ONNX run is 0. The postprocess out-of-vocabulary rule is still enforced for every detector (e.g. the fake detector, CV-E1).
- Implemented identifier: `cv.decode.cxcywh_sigmoid_mapped_argmax.v2` (v1: `cv.decode.cxcywh_sigmoid_argmax.v1`, retired).

**This is a semantic correctness repair of the decoding contract. It is not a model or performance change**, says nothing about how well any detector performs, and does not validate RF-DETR for overhead imagery (CV-E4 has not started).

## 7. Determinism requirements

- For an identical `window_sha256`, `model_sha256`, contract versions, runtime version and platform tag, the normalised detection list (postprocess §6) must be **byte-identical** across processes and runs. This is tested in CV-E2.
- Results across platforms or CPU instruction sets are not assumed identical. Provenance records the platform (`machine`, `processor`, ORT version, numpy version) so a difference is attributable.
- **ONNX vs PyTorch parity** is an export-time check only (Stage E). It is not a serving guarantee.

## 8. Failure behaviour

| Condition | Result |
|---|---|
| Model artifact missing or sha256 mismatch | `cv_model_unavailable`; no detections; feature reported as disabled |
| ORT session creation error, or an inference exception on any tile | The CV run fails with `cv_inference_failed` and no partial detection evidence. A partial run never emits detections |
| Out of memory | `cv_inference_failed` (the CPU-only path has no fallback) |

## 9. Provenance step

`cv_inference`:
- detector identity (§2.3), including `model_sha256`;
- ORT version and session options;
- tile grid (count, size, stride), skipped tile count;
- `input_tensors_sha256`: the sha256 over the concatenated sha256 of every tile tensor that was run, in processing order;
- platform tag and wall time (wall time is non-gating).

## Revision log

**2026-12-05, pre-implementation.**
- Added the vendor-neutral detector identity and interface (§2.2a), so that `model_sha256` replaces `onnx_sha256` everywhere.
- Added the fake detector and `cv_model_vocabulary_invalid`.
- Added `input_tensors_sha256` to the inference provenance.
- The RF-DETR-specific decoding in §6 is now scoped to the ONNX adapter.

**2026-12-08, Stage D (infrastructure; additive, nothing relaxed).**
- **Model manifest `cv.model_manifest.v1`** (`aether/cv/model_manifest.py`). It fixes the §2.2 fields as a strict schema: unknown or missing keys refuse the model. It also records:
  - `artifact_class` (`synthetic_test` | `production`), `model_family`, `model_variant`, `weights_id`;
  - `runtime` / `runtime_version` / `execution_provider` (must equal §4), `preprocessing_version`, `decoder_version`;
  - input and output names, `num_queries`, `num_logits`.

  A `production` manifest must also state `base_weights_sha256`, `training_dataset_sha256`, `training_config_sha256`, `training_seed` and `export_toolchain`. No production manifest exists.
- **Synthetic test models.** A `synthetic_test` model must be identified as `synthetic-test` and may never name RF-DETR. It cannot be served: the serving loader accepts `production` only, so it refuses with `cv_model_unavailable` today. Its evidence carries `cv_synthetic_detector`.
- **Identity (§2.2a).** `DetectorIdentity` gains an optional `manifest` (sorted string pairs, including the manifest sha256). It is serialised only when present, so the fake detector's identity, the Stage C request keys and the CV-E2 hashes are unchanged.
- **Implemented identifiers.**
  - §5 tensor: `cv.preprocess.rgb8_div255_imagenet_nchw512.v1`.
  - §6 decoding: `cv.decode.cxcywh_sigmoid_argmax.v1`.
  - **Both are PROVISIONAL for RF-DETR.** They implement this contract as written, but have not been verified against an RF-DETR export. Stage E must confirm them (§5 item 4); any difference is a `cv.detector` version bump.
- **§4 runtime.**
  - `onnxruntime==1.32.0` is now locked; its bundled LICENSE is MIT, verified 2026-12-08.
  - The session receives `providers=["CPUExecutionProvider"]` only, and its providers are asserted after creation; the installed wheel also offers `AzureExecutionProvider`, which is never used.
  - The session options are as in §4. The installed ORT version must equal the pin.
- **§8 mapping.**
  - A missing artifact, a sha256 mismatch, a manifest deviation or an I/O signature mismatch gives `cv_model_unavailable`.
  - A session-creation error (including a corrupted model whose hash matches, or a model with external data, which cannot load from verified bytes) gives `cv_inference_failed`.
  - An inference exception, or an output whose structure differs from the manifest, gives `cv_inference_failed` for the whole run.
- **Non-finite values.** Non-finite values inside a structurally valid output are not an adapter failure. They pass to `cv.postprocess.v1` step 0, which drops and counts them (`non_finite`), as before.
- **Verified bytes only.** The model is hashed from the bytes read once, and the session is built from those same bytes. Model paths come only from server settings (`cv_model_manifest_path`, `cv_model_path`); the manifest contains no path.
- **§9 provenance.** The `cv_inference` step records a platform tag for ONNX runs.

**2026-12-11, Stage E (findings only; no rule changed).** Checked against `rfdetr==1.13.1` source and a real ONNX export of a randomly initialised RF-DETR Small (no weights, no imagery; `ml/cv_train/export.py probe`).
- **§5 confirmed.** Aether's tensor is identical to upstream's own export preprocessing on 512 px tiles (maximum difference 0.0). Constants: `rfdetr/export/_runtime/preprocess.py`.
- **§6 box and score decoding confirmed** against upstream's `PostProcess`: differences ≤ 2e-5 px and ≤ 5e-9.
- **Interface observed:** `input` [1, 3, 512, 512] → `dets` [1, 300, 4], `labels` [1, 300, 2]; opset 17, IR 8; no suppression in the graph; class scores are raw logits.
- **§6 gap** (closed 2026-12-12 by `cv.detector.v2`, below). The head has `num_classes + 1` logits. The last one is a no-object slot that upstream removes *before* ranking. §6 takes the argmax over all logits, so a query whose no-object logit is the larger is dropped as out of vocabulary, even when its `building` score is above `τ_det`.
  - Proposed for owner decision: `cv.detector.v2`, where the argmax runs over mapped class indices only.
  - Until then the frozen behaviour stands, and `export.py` refuses a trained model for which any query at or above `τ_floor` would be lost this way.
- The identifiers stay **provisional** until the checks pass on a *trained* export.
- `rfdetr` 1.13.1 supersedes the reviewed 1.13.0; the Small licence row, weights URL and MD5 are unchanged.

**2026-12-12, `cv.detector.v2` (semantic repair; v1 retired).**
- **Why v1 was retired.** v1 §6 takes the per-query argmax over *all* logits. RF-DETR's head has `num_classes + 1` logits, the last being a no-object slot. Under v1, a query whose no-object logit exceeded its `building` logit was emitted with the no-object index and dropped as out of vocabulary, even when its `building` score was above `τ_det`. The random-weight probe (`ml/cv_train/export.py probe`, 2026-12-11) lost 163 of 1200 queries this way, none at or above `τ_floor`. A trained model could lose real buildings.
- **Evidence for v2.** rfdetr 1.13.1 `export/_runtime/decode.py` applies an independent sigmoid per slot, removes the background slot (`_exclude_background_class`) and ranks only the remaining class scores. v2 §6 reads the mapped indices only, which for a single-class model with `class_index_map = [[0, "building"]]` is the same rule.
- **Deliberate difference from upstream.** Upstream clips logits to ±88, so ±inf becomes a finite score. v2 makes a non-finite mapped logit a NaN score, so the record is dropped and counted (fail closed).
- **What changed in code.** `DETECTOR_VERSION = cv.detector.v2`, `DECODER_ID = cv.decode.cxcywh_sigmoid_mapped_argmax.v2`. A model manifest must state both. Because `VERSIONS` changes, every CV request key, `cv_detections.json` and evidence bundle hash changes; detection IDs do not (they do not include the detector contract). Stage C/D CV-E2 hashes recorded under v1 are historical (`STAGE-E.md` records the v2 values).
- **What did not change.** §1–§5, §7–§9, the vocabulary, the tensor (`cv.preprocess.rgb8_div255_imagenet_nchw512.v1`), the runtime, `cv.postprocess.v1` and all thresholds. The fake detector emits records directly and has no decoding, so its outputs are unchanged apart from the identity's `detector_contract`.
- **Provenance (separate repair, same date).** `DetectorIdentity.synthetic` is the one predicate that decides `cv_synthetic_detector`. `DetectorIdentity.validate` now refuses an identity whose provenance is inconsistent: the fake detector must be `aether.cv.fake`; a `synthetic_test` ONNX identity must have the synthetic model-ID prefix and family `synthetic-test`; a `production` identity must be `aether.cv.building.rfdetr_s`, family `rf-detr`.
- The preprocessing and decoder identifiers remain **provisional** until the export checks pass on a *trained* model.
