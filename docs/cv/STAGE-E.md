# CV Stage E: building dataset, RF-DETR Small training and CV-E4

**Date:** 2026-12-11; contract repair 2026-12-12 · **ADR:** ADR-025 · **Flag:** `AETHER_CV_DETECTION_ENABLED` (default `false`)

> **Status: tooling implemented and tested synthetically. Waiting for human decisions and labels.**
>
> - **S-L1 owner decision recorded 2026-12-12 as cv.licence_admission.v1.** This is the authoritative S-L1 status for Stage E: record `docs/cv/naip-licence-admission.v1.json`, basis in §"S-L1 admission, 2026-12-12" below.
> - **Real NAIP pilot: 17 windows acquired 2026-12-13** outside git (§"Pilot acquisition, 2026-12-13"). Provenance verified, every window reproduced byte for byte; annotation package ready. **HUMAN ANNOTATION NOT YET PERFORMED.**
> - **Project-owned labels: NOT AVAILABLE.** No person has labelled anything.
> - **Production RF-DETR model: NOT AVAILABLE.** No weights were downloaded and nothing was trained on real data.
> - **CV-E4: NOT STARTED.** No detector quality result exists.

## State by gate

| Gate | Implemented | Tested synthetically | Real data | Scientifically evaluated |
|---|---|---|---|---|
| E0 licence | Yes: refused without a valid `cv.licence_admission.v1` record | Yes | Decision recorded; 17 pilot windows acquired under it (2026-12-13) | n/a |
| E1 annotation | Yes: spec frozen 2026-12-12; annotator package (`package`) | Yes | Package for 17 windows ready; **no person has labelled anything** (needs three people) | n/a |
| E2 dataset | Yes; label-free `preflight` | Yes | Pilot preflight passed (17 windows); the `cv.dataset_manifest.v2` manifest needs labels and does not exist | n/a |
| E3 training | Yes | One-epoch CPU smoke run, random weights | No | No |
| E4 ONNX export | Yes | Real graph, random weights | No trained model | No |
| E5 production manifest | Yes: written only if every export check passes | Not exercised | No | No |
| E6 CV-E4 | Yes | Arithmetic only | No | **No** |
| E7 real inference | No: needs a model and window storage | No | No | No |

## Modules

| Path | Role |
|---|---|
| `aether/cv/annotation.py` | Label files: two people, adjudication, derived final boxes, agreement |
| `aether/cv/dataset.py` | S-L1 gate, storage outside git, quality and leakage checks, split proposal, manifest (its sha256 is the dataset version) |
| `aether/cv/evaluate.py` | Threshold choice on `val`, freeze record, guarded test metrics, registration rates |
| `scripts/cv_dataset.py` | Command line for all of the above |
| `ml/cv_train/` | Offline environment with its own lock: `train.py`, `export.py` |

## Guarantees in code

- **Licence.** `acquire`, `check` and `build` refuse NAIP until `licence_admission.json` holds a valid `cv.licence_admission.v1` record (CV-LICENCE-ADMISSION-CONTRACT). The check runs before any network access or pixel read.
- **Labels.** Nothing is repaired. Missing, malformed, duplicate, out-of-bounds, single-person or undecided labels block the manifest.
- **Leakage.** Whole 2 km blocks per split, at least one block between test and train/val, a test year absent from train/val. Tiles may not straddle blocks or overlap.
- **Test split.** It opens only for the frozen dataset, model, threshold and versions, and only once the postprocess version implements that threshold. Every run is logged.
- **Synthetic results** are stamped `engineering_only`. Real ones are stamped `cv_e4_measurement_pending_owner_review`.
- **Training.** Reads `train` and `val` only, downloads nothing, checks the base weights' MD5 and records their sha256.

## RF-DETR findings (real export, random weights)

`rfdetr` 1.13.1, wheel sha256 `4b7d313df784b666e4050cc43c17454be146f995557df9981c21cf0fda4c5abd`, Apache-2.0. Export on torch 2.15.0+cpu, onnx 1.23.2, onnxruntime 1.32.0.

| Check | Result |
|---|---|
| Preprocessing vs upstream | Identical (maximum difference 0.0) |
| Box and score decoding vs upstream | ≤ 2e-5 px, ≤ 5e-9 |
| Repeat inference | Byte-identical |
| ONNX vs PyTorch, 1200 queries on noise tiles | 1194 agree. Largest difference 160 px: two proposals whose scores differ by about 1e-6 swap rank, which re-pairs two query slots |
| Queries hidden by the no-object slot | Under retired v1: 163 of 1200, none at or above `τ_floor`. Under `cv.detector.v2`: **0** (see below) |

Random weights show structure only. Every check repeats on the trained model before a manifest is written.

**Re-run under `cv.detector.v2` (2026-12-12, same random-weight export; ONNX sha256 `ab9c49fd…4d62`, unchanged).** The decoder now agrees with upstream on **all 1200** queries (score ≤ 4.1e-9, box ≤ 1.24e-5 px), including the 163 whose no-object logit is higher. 0 records outside the class map; verdict empty. These are structural checks of decoding against upstream code. They are **not** model validation and say nothing about detection quality.

## Contract repair (2026-12-12)

| Repair | Version | What changed | Record |
|---|---|---|---|
| No-object slot | `cv.detector.v1` → **`cv.detector.v2`** (v1 retired, text kept in `CV-DETECTOR-CONTRACT-v1.md`) | §6 argmax over mapped class indices only; no-object never read; non-finite mapped logit → NaN score → dropped at postprocess step 0. Decoder ID `cv.decode.cxcywh_sigmoid_mapped_argmax.v2` | CV-DETECTOR-CONTRACT revision 2026-12-12 |
| Synthetic provenance | none (corrective) | `DetectorIdentity.synthetic` is the single predicate; `validate` refuses inconsistent synthetic/production identities; limitation text covers synthetic ONNX graphs | `tests/unit/test_cv_synthetic_provenance.py` |
| AP@0.5 score domain | `cv.eval.v1` → **`cv.eval.v2`** (v1 retired, text kept in `CV-EVALUATION-PROTOCOL-v1.md`) | §5.0: A evaluation floor 0.05 (AP and the val curve), B val-selected `τ_det`, C test, D production thresholds; per-tile identity check; freeze/result records `.v2` | CV-EVALUATION-PROTOCOL §5.0 |
| COCO baseline | `cv.eval.v2` §5.1 | **NOT APPLICABLE**: COCO has no `building` class; no number reported | CV-EVALUATION-PROTOCOL §5.1 |

This is a semantic correctness repair. No threshold, postprocess rule, Phase 1/2 or analyst path changed, and no detector is claimed to perform well.

### CV-E2 hashes under `cv.detector.v2` / `cv.eval.v2`

Both runners were byte-identical across 3 fresh processes (`PYTHONHASHSEED=random`). Stage C/D values recorded under v1 are historical. The runner JSON sha256 is `2a7befa4…2401` (Stage C) and `6ff6e714…a038` (Stage D ONNX).

| Surface | Stage C (fake detector) | Stage D (synthetic ONNX) |
|---|---|---|
| `cv_detections.json` | `89ceb045169037686f9e8a46c7ebcc605f84fa1f4c0f4678b53b1c3e42457e46` | `136c3250b533595a3331b68cafba28876df2fdb917a3a6a9e463ed40cfca00b3` |
| `cv_detections.gpkg` | `0b3f89b7e5c9b6d793ff476a7d4c39d103c6403faad9d9a2db4bfe646ab47c5f` (**unchanged**) | `f73f59ea8c6d302f96a82b52d4ccec2df3bc297ab4de8fb4af4b0471bf9dbf43` (**unchanged**) |
| `cv_matches.json` | `584899da41f28d7b78b9ea21324c19530fd98e0d0f30562f5478c08fa72734b5` | `5e36df4bfbcfe8855da406e6a8efc8470b79f0b1d8476d4831dcbc6369bb8a7d` |
| `cv_fusion.json` | `fe9a5f9b5ccac4f9c5c1bcfad068c49f115af10fbad00a6382996d7adadc9ec8` | `9ba2dc8dd4e14e57e450889401c7cb795c424fef0fcf6314740361868a4cabeb` |
| evidence bundle | `5f4880f78adcc97187bd2a3e95192531b1db8fb72d0e408703d7f45d6f9284c6` | `eef6833812fc827747c1c8c5da369bd7cfd3527a7361c57c6778ea9020923636` |
| registration pass / fail | `f72b25b9…af21` / `14535ce0…6c53` (**unchanged**) | `f72b25b9…af21` (**unchanged**) |

The GeoPackages, synthetic `model_sha256` (`7d8d8b81…d35d`) and input tensors (`38bf9639…c3ff`) are unchanged. Detection IDs and the detections themselves are identical; only surfaces that record the contract-version set (`versions`, `detector_contract`, `decoder_version`) changed. Under v2 the synthetic graph's unmapped-index query decodes to a low building score and is dropped `below_floor` instead of `out_of_vocabulary`; no reported detection changes.

## Defect fixed

Fusion evidence from a synthetic ONNX test model lacked `cv_synthetic_detector` (Stage D). It is now marked. Stage C hashes are unchanged; in the Stage D CV-E2 table only the evidence bundle hash changes.

## Real-data pass, 2026-12-12: stopped at E0 (historical; superseded)

> **Historical record.** This section describes the state before the owner decision and is superseded by "S-L1 admission, 2026-12-12" below. It is kept unchanged as the record of that attempt.

**At that time S-L1 was unresolved, so no real NAIP pixel was fetched, stored, labelled or evaluated.** No licence admission record was created.

Evidence sought on 2026-12-12 (automated fetch; none of it amounts to an admission):

| Source | Result |
|---|---|
| Planetary Computer terms (`/terms`, `/terms-of-use`), NAIP dataset page | JavaScript shell only; no terms text retrievable |
| `github.com/microsoft/PlanetaryComputer` LICENSE | MIT, covers "the Software" only; says nothing about data |
| PC STAC `collections/naip` | `"license": "proprietary"`, no licence link; USDA FSA listed as producer and licensor. Not read as permission or as prohibition |
| FSA NAIP page, FSA policies page | Timed out (twice each) |
| usda.gov policies | HTTP 403 |
| data.gov NAIP record (USGS-published) | No licence or rights field; "Access Level: public". Secondary, not a licence |

What S-L1 then still needed (since done; see below) was a person who could read these pages:
- the primary FSA public-domain and credit statement (and whether FSA Notice AP-26 / the NAIP information sheet applies);
- the Planetary Computer terms for the STAC and SAS-token access path;
- an owner decision recorded in `licence_admission.json` in the dataset root.

That decision must cover local processing, annotation, training, derived weights, redistribution of derived outputs, attribution and any restrictions.

**Tooling repaired before any real label is accepted** (E1 requirement):
- `cv.annotation.v2`: per-pass UTC start and completion times; adjudicator identity, decision time, category and reason; originals preserved; v1 refused.
- `cv.dataset_manifest.v2`: per-row GSD, window bounds, annotation version, completion times, adjudication provenance, hard-negative count; the S-L1 record sha256.
- `dataset_audit` (`cv.dataset_audit.v1`, CLI `audit`): the E3 report. It describes only: it neither balances nor drops data, and it lists only the structural gaps under which a protocol metric would be undefined. Size adequacy stays an owner judgement, because the protocol sets no minimum.

## Decisions needed from the owner

1. ~~S-L1~~ decided 2026-12-12: see the section below and `docs/cv/naip-licence-admission.v1.json`.
2. ~~Planetary Computer terms of use~~ reviewed 2026-12-12 (supplemental terms, January 2023): Preview accepted with risk, recorded in the S-L1 record.
3. ~~`cv.detector.v2`~~ implemented 2026-12-12 (above). Review it before training.
4. ~~Evaluation definitions~~ frozen 2026-12-12. AOI-edge scope (CV-EVALUATION-PROTOCOL §5.2, from postprocess step 6), registration false-pass and false-abort definitions and denominators (§5.3), AP floor and COCO baseline (`cv.eval.v2`). No acceptance threshold: CV-E4 is a reporting gate.
5. ~~Annotation rules~~ frozen 2026-12-12 (CV-ANNOTATION-SPEC §0 and §7), including the third-person adjudicator. Inter-annotator agreement is reported with no minimum.
6. **GPU training.** The lock holds CPU builds only. CUDA builds bring NVIDIA-licensed packages that need review first. Project policy is a rented GPU; the local card has 4 GB.

## Not built

- Storage of real windows as **evidence artifacts** (ADR-018) for real CV runs (E7). It needs an additive migration, and real-source runs are refused at persistence until then. The training dataset does not need it: its windows live in the dataset root outside git (`aether/cv/dataset.py`, ADR-023), content-addressed by `window_sha256`, with per-window provenance.
- The `cv_source_image` refusal record (source contract §7).

## S-L1 admission, 2026-12-12

- **Evidence.** The primary sources were retrieved directly on 2026-12-12, and each record entry carries the SHA-256 of the bytes retrieved:
  - USDA FSA Notice AP-26;
  - the USDA data.gov record (public-domain label, modified 2025-07-09);
  - the USDA ISO metadata (access constraints none; credit FPAC-BC GEO for derived products);
  - the Planetary Computer supplemental terms (January 2023);
  - the token documentation and the NAIP STAC record.

  The Microsoft Services Agreement has no hash and says why.
- **Schema.** The earlier record format could not hold a decision per operation. It was replaced by `cv.licence_admission.v1` (`aether/cv/licence_admission.py`, CV-LICENCE-ADMISSION-CONTRACT), which fails closed.
- **Decision.** The owner admitted NAIP through Planetary Computer.
  - Local processing, annotation and evaluation are allowed.
  - Training and derived weights are allowed **by project interpretation**; USDA does not mention them.
  - Original imagery is not redistributed (Aether policy).
  - Aether's annotations, weights and metrics may be, with credit.
  - SAS tokens never are.
  - The Preview service is accepted with risk.
- **Not done (at the time of the decision).** No imagery was downloaded, no window stored, no label drawn, nothing trained. Superseded for acquisition by §"Pilot acquisition, 2026-12-13".

## Pilot acquisition, 2026-12-13

**Annotation gate (2026-12-13).**
- **Package frozen:** `cv.annotation.v2`, package manifest sha256 `fc37040433bd6f190d96ed8fa82f7bbba554414428bda0a9b36defb7f8eb40a5`.
- **No labels yet:** no label may be generated, inferred or model-assisted. Each window needs two independent human passes, pseudonymous IDs, UTC times, and a third-person adjudicator with a written decision for every disagreement.
- **Manifest:** `cv.dataset_manifest.v2` is built only after all 17 windows hold valid, adjudicated labels, and only after `check` and `audit` pass.

**What exists:** 17 real NAIP RGB windows, their provenance and an annotator package, in a dataset root **outside git**. The repository holds no pixel, label or model. **HUMAN ANNOTATION NOT YET PERFORMED**, so no label, agreement figure, dataset manifest or metric exists.

**Pre-registered design** (`pilot_design.json` in the dataset root, sha256 `5c437a26f982f4ad476a48c42cbdc50b86a994e9bb34b7a1f04870c74f8e49a2`).
- Written from catalogue **metadata only**, before any pixel was read. Nothing about image content, labels or any model informed it.
- **Sites.** 18 civilian sites chosen by land-use type:
  - dense urban, suburban, rural residential, industrial/commercial and mixed vegetation/built;
  - 4 hard-negative areas: greenhouses, a solar farm, a container yard, a large parking area.
- **One recorded drop:** Gwinnett, GA. Its eligible items span two UTM zones, so it has no single block identity. No substitute was taken.
- **AOI.** A 300 m square around the site point, shifted (never shrunk) to lie at least 10 m inside one 2 km block. This is an untuned pilot choice, so each window is 565 × 565 px with the 32 px margin.
- **Eligible years.** The item `gsd` is in [0.55, 0.65], and the `cv.source.v1` single-item rule selects an item covering the AOI.
- **Split.** Hard-negative sites go to `test_hard_negative`. The rest go through `propose_splits` (salt `aether-naip-pilot-v1`, test 0.2, val 0.2).
- **Year.** Train and val take the earliest eligible year; test and hard negatives take the latest. The design is refused unless every test year is absent from train and val.
- **Pilot parameters frozen 2026-12-13.** These are **owner-approved parameters for this pilot dataset only**, not globally frozen evaluation protocol values; `cv.eval.v2` is unchanged. They are recorded in `pilot_parameters.json` in the dataset root, which is bound to the design, `tiles.json` and the package manifest by sha256. The basis is the owner's instruction of 2026-12-13; no name or signature is recorded.

  | Parameter | Value |
  |---|---|
  | Split salt | `aether-naip-pilot-v1` |
  | Validation fraction | 0.20 |
  | Test fraction | 0.20 |
  | AOI | 300 m square |
  | Train/val year | earliest eligible year |
  | Test year | latest eligible year |
  | Hard-negative sites | forced into `test_hard_negative` |

**Result.**
- **Splits.** All 17 designed windows were acquired: train 8, val 2, test 3, test_hard_negative 4.
- **Years.** Train/val 2017–2019; test 2021, 2024, 2025 (all held out); hard negatives 2023–2025.
- **Pixels.** Every window is 0.6 m × 0.6 m, `uint8`, 3 bands, 565 × 565 px, with 0 nodata pixels.

| Site | Split | Acquired | Item | Block | `window_sha256` |
|---|---|---|---|---|---|
| Dense urban, Philadelphia PA ¹ | train | 2019-07-26 | `nj_m_3907507_se_18_060_20190726_20191209` | `26918:242:2209` | `b6c618d9ff7c6217b2ffa6ae406108d7c127dc475d73c0071dd3b8b525daf439` |
| Dense urban, Chicago IL | test | 2025-08-03 | `il_m_4108703_sw_16_060_20250803` | `26916:220:2320` | `63443766653681d06bc57066ee3f1235d44e6a9849a6b9f303ba2d4b4e1cc8ff` |
| Suburban, Gilbert AZ | train | 2017-06-04 | `az_m_3311142_ne_12_.6_20170604_20171128` | `26912:214:1844` | `173ba0f7b1b5908ac4a50a65420f654309b610fc71b1d5a22c504a1fd023fee4` |
| Suburban, Dublin OH | train | 2019-10-13 | `oh_m_4008364_nw_17_060_20191013_20200107` | `26917:159:2220` | `a0491710f82a254fdc0a5f498a59dcec6d301c02ed6e4e23cebd50df68b2b0cf` |
| Rural residential, Story County IA | train | 2019-08-23 | `ia_m_4109302_ne_15_060_20190823_20191105` | `26915:218:2325` | `ee49229d3d59cec7e20669a2e80496ca210fc93e10ee0ec2451a3fa77d9bdf91` |
| Rural residential, VT | test | 2021-09-20 | `vt_m_4407244_sw_18_060_20210920` | `26918:345:2453` | `548a3266f8e6ab69c48ee0a82572242026a4fed0d2706dae41f92cb5226d37cf` |
| Small town, Hays KS | train | 2019-07-11 | `ks_m_3809906_sw_14_060_20190711_20191001` | `26914:236:2151` | `b6948d50418fbfea3fb49e51f10429adbf9fc325bd883fd4909909fe10fcc4dc` |
| Industrial, Houston TX | train | 2018-12-04 | `tx_m_2909514_sw_15_060_20181204_20190428` | `26915:137:1649` | `2c2e3e69a78a9eef5ba794a8f5655fb7a8aba4fc567ab396ba6a7f52ba4c9c2b` |
| Commercial, Dallas TX | train | 2018-11-26 | `tx_m_3209602_se_14_060_20181126_20190301` | `26914:354:1822` | `f6b2b8dd640f8d5051f0c13254c51422a89c348a75b44fa855749c918e92686d` |
| Mixed vegetation/built, Raleigh NC | train | 2018-08-27 | `nc_m_3507811_ne_17_060_20180827_20190210` | `26917:354:1984` | `6483d31134d3fee569578403b330a650c423083f01854b1114ca4e7316488869` |
| Mixed vegetation/built, Portland OR | test | 2024-07-08 | `or_m_4512236_nw_10_060_20240708` | `26910:264:2518` | `3f3d7dcd29c9d813cc65584078f4374324ebc990f223590e105e83079f9e0a4f` |
| Desert residential, Albuquerque NM | val | 2018-05-28 | `nm_m_3510660_ne_13_060_20180528_20190427` | `26913:179:1942` | `407acfef183b1fe69f9fce28b783e2f5a2971d3519013022d91e1fe513c30994` |
| Mountain town, Durango CO | val | 2019-09-09 | `co_m_3710741_se_13_060_20190909_20191120` | `26913:122:2064` | `e142184309f6b08f77bd7e8ccd8d0f7f6689c5b32d2c489018950634c2fd0e71` |
| Hard negative: greenhouses, Oxnard CA | test_hard_negative | 2024-07-28 | `ca_m_3411956_nw_11_060_20240728` | `26911:153:1893` | `83205815589999a85c9683f6a252e3df2f02b0bd1e4e5a22b76b3c1a8ac8952f` |
| Hard negative: solar farm, Boulder City NV | test_hard_negative | 2024-05-16 | `nv_m_3511409_sw_11_060_20240516` | `26911:341:1981` | `83480cab622ae4b3c25857a9240a9fafdd3645ba702497eb713408c0511b8ed1` |
| Hard negative: container yard, Savannah GA | test_hard_negative | 2023-10-17 | `ga_m_3208163_ne_17_060_20231017_20240103` | `26917:242:1776` | `2836120a837bbaf8b544aea1fa8778a6b2a378b2432aa5a82fa51e96a7f16f9f` |
| Hard negative: parking, Bloomington MN | test_hard_negative | 2025-09-16 | `mn_m_4409315_nw_15_060_20250916` | `26915:240:2483` | `776208b671bd39f7eb5f54ce3978a6c02060fa4cc5fb61edc52c2b48ea7def84` |

¹ Two 2019 items cover this AOI (NJ and PA state tiles). The `cv.source.v1` single-item rule picks the lexicographically smallest ID; both candidates are recorded in provenance.

**Verification.**
- **Gate.** Every read went through `acquire`, which validates `cv.licence_admission.v1` first. Every window records licence sha256 `bedd28e903790283f45e0691c1d6ab7b832bed68e11e2e887b429e5dc263b921`.
- **Reproducibility.**
  - `acquire` reads each window twice, with independent tokens, and stores nothing unless the bytes and metadata are identical.
  - A third read, later the same day in a separate process, matched for 17 of 17 windows.
- **Provenance.** Per window: the adapter's `cv_source_search` (with the item bbox) and `cv_source_read` (href without query, asset key), plus `cv_dataset_acquisition`, which records:
  - contract and licence versions and hashes;
  - acquisition date and year, CRS, transform, GSD, window bounds;
  - block, split, access path and the time of acquisition.
- **Secrets.** No token, signed URL or credential appears in any file (pattern scan of every JSON file in the root).
- **Preflight** (`cv.dataset_preflight.v1`, label-free): passed, 0 errors. It checks windows re-admitted under `cv.source.v1`, provenance cross-checks, duplicates, overlaps, block separation, splits and held-out years.
- **Manifest builder.** It refuses the dataset until every window has a complete two-person, third-adjudicator label. This is correct: no manifest and no dataset version exist yet.

**Annotator package** (`annotation_package/`, manifest sha256 `fc37040433bd6f190d96ed8fa82f7bbba554414428bda0a9b36defb7f8eb40a5`).
- **Contents:** 17 lossless PNGs named by `window_sha256`, with no georeference; an empty COCO template (images and categories only); `INSTRUCTIONS.md`, byte-identical to CV-ANNOTATION-SPEC (`cv.annotation.v2`).
- **Not included:** split, location, item ID, model output, footprint or any other label.
- **Import guard.** `import-coco` refuses an annotation carrying a model `score`.

**Tooling added for this step** (additive; no contract value changed).
- `acquire` now:
  - rereads each window and compares the reads;
  - refuses a tile that straddles blocks before storing;
  - refuses provenance containing credential material;
  - writes the `cv_dataset_acquisition` record.
- The adapter's search step records the item bbox, and its read step the asset key.
- New CLI commands: `preflight` and `package`.
- **Pre-commit audit repairs:**
  - `preflight` always returns a full report: a bad licence record or malformed provenance (`provenance_malformed`) is reported, never a crash;
  - `package` builds in `annotation_package.partial` and renames only when complete, so an interrupted run never leaves a usable-looking package.
