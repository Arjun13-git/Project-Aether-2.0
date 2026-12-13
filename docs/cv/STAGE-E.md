# CV Stage E: building dataset, RF-DETR Small training and CV-E4

**Date:** 2026-12-11; contract repair 2026-12-12 · **ADR:** ADR-025 · **Flag:** `AETHER_CV_DETECTION_ENABLED` (default `false`)

> **Status: tooling implemented and tested synthetically. Waiting for human decisions and labels.**
>
> - **S-L1 owner decision recorded 2026-12-12 as cv.licence_admission.v1.** This is the authoritative S-L1 status for Stage E: record `docs/cv/naip-licence-admission.v1.json`, basis in §"S-L1 admission, 2026-12-12" below. No real NAIP pixel has been read yet.
> - **Project-owned labels: NOT AVAILABLE.** No person has labelled anything.
> - **Production RF-DETR model: NOT AVAILABLE.** No weights were downloaded and nothing was trained on real data.
> - **CV-E4: NOT STARTED.** No detector quality result exists.

## State by gate

| Gate | Implemented | Tested synthetically | Real data | Scientifically evaluated |
|---|---|---|---|---|
| E0 licence | Yes: refused without a valid `cv.licence_admission.v1` record | Yes | Decision recorded (see the status above); no pixels read yet | n/a |
| E1 annotation | Yes: spec is a draft | Yes | **Blocked** (two people) | n/a |
| E2 dataset | Yes | Yes | No | n/a |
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

- Storage of real windows as artifacts. It needs an additive migration, and real-source runs are refused at persistence until then.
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
- **Not done.** No imagery was downloaded, no window stored, no label drawn, nothing trained.
