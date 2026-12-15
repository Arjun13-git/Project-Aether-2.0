# Project Aether

**Evidence-first Earth observation, from spectral change to object-aware change.**

[![ci](https://github.com/Arjun13-git/Project-Aether-2.0/actions/workflows/ci.yml/badge.svg)](https://github.com/Arjun13-git/Project-Aether-2.0/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![PostGIS](https://img.shields.io/badge/PostgreSQL-PostGIS-336791?logo=postgresql&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-CPU-005CED?logo=onnx&logoColor=white)
![Next.js 16](https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6?logo=typescript&logoColor=white)
![MapLibre](https://img.shields.io/badge/MapLibre-GL-396CB2)

Project Aether is an Earth-observation change-analysis system. It measures change on the ground deterministically and reproducibly, and records every number as evidence with full provenance. Only then does it let an AI analyst interpret that evidence, and only that evidence.

**Today**, Aether turns an area of interest and two comparable time periods into:
- cloud-masked Sentinel-2 index composites;
- a co-registration check;
- per-pixel spectral change and polygon change events;
- every number as a traceable measurement.

An optional, strictly scoped AI analyst explains that evidence in validated, server-rendered sentences. Every claim is linked to the evidence IDs that support it.

**Next**, Aether is extending the same evidence discipline to sub-metre aerial imagery and computer vision. The goal is object-level evidence (buildings, matched across time) sitting beside spectral evidence, with both traceable to source pixels. The deterministic CV foundation, ONNX inference boundary and NAIP aerial source are built and tested. A real pilot dataset has been acquired. The first detector has **not** been trained yet: **human annotation is the next step.**

> ### AI does not perform the measurement.
>
> Aether does not ask an LLM to look at an image and guess what changed. Deterministic pipelines (and, once CV-E4 has run, independently evaluated models) produce the measurements first. The AI analyst may only interpret validated evidence. Anything it says that the evidence cannot support is rejected as a whole.
>
> **measure → validate → preserve provenance → interpret**

**Stack:** Python 3.13 · FastAPI · PostgreSQL/PostGIS · rasterio/GDAL · NumPy/SciPy/scikit-image · Shapely/pyproj · ONNX Runtime (CPU) · Next.js 16 · React 19 · TypeScript · Tailwind CSS 4 · MapLibre GL.

---

## Contents

- [Current status at a glance](#current-status-at-a-glance)
- [Overview](#overview)
- [Why Aether?](#why-aether)
- [What Aether is becoming](#what-aether-is-becoming)
- [Architecture](#architecture)
- [Core design principles](#core-design-principles)
- [Technical capabilities](#technical-capabilities)
- [Implementation](#implementation)
- [Computer vision track](#computer-vision-track)
- [AI grounding and safety](#ai-grounding-and-safety)
- [Reproducibility and validation](#reproducibility-and-validation)
- [Target evaluation for the first CV model](#target-evaluation-for-the-first-cv-model)
- [What we expect to demonstrate](#what-we-expect-to-demonstrate)
- [Web application](#web-application)
- [API](#api)
- [Repository structure](#repository-structure)
- [Local development](#local-development)
- [Testing](#testing)
- [Roadmap](#roadmap)
- [Limitations](#limitations)
- [What is proven, and what is not](#what-is-proven-and-what-is-not)
- [Documentation](#documentation)

## Current status at a glance

### Verified today

Each item below is implemented and checked by tests or recorded runs in this repository. "Verified" means engineering verification: correct, deterministic, reproducible behaviour under the contracts. It is **not** a scientific accuracy claim.

**Sentinel-2 evidence pipeline (Phases 1–2)**
- Phase 1 deterministic Sentinel-2 snapshot pipeline.
- Phase 2 deterministic change analysis (`change.index_diff.v1`).
- Two live end-to-end A/B change runs on real Earth Search data (Davis, CA and Alviso, CA).
- Phase 1 reproduction: 6/6 stored runs re-executed, **48/48** measured artifacts byte-identical.
- Phase 2 reproduction: 2/2 stored change runs re-executed with identical artifacts.

**Evidence-constrained analyst (Phase 3, `analyst.v2`)**
- Packet builder, staged validator and deterministic renderer.
- Persistence, worker, API and UI.
- **87** adversarial fixtures and **44** injection checks, all failing closed.
- **19/19** packets byte-identical across processes.
- Provider-neutral architecture with a capability gate; offline fake provider; Gemini adapter implemented (live conformance **not yet passed**, see below).

**Computer vision foundation (Stages C–E)**
- Deterministic, model-free CV core: source admission, postprocessing, registration and matching (`cv.match.v2` / `cv.register.v2`), CV ↔ spectral fusion (`cv.fusion.v1`), CV evidence and persistence. Tested on synthetic inputs only.
- Hash-pinned, CPU-only ONNX Runtime detector boundary with a strict model manifest. Tested with a synthetic test graph, not a detector.
- NAIP source adapter for Microsoft Planetary Computer, with an exact-host allow-list.
- NAIP licence admission recorded as `cv.licence_admission.v1`; acquisition refuses without it.
- **17 real NAIP pilot windows** acquired (0.6 m, RGB) in **17 unique 2 km blocks**. Each was read twice at acquisition and reproduced byte for byte. Provenance is cross-checked.
- Geographic and temporal leakage checks passed: test blocks are separated from train/val blocks, and test years are absent from train/val.
- Frozen annotation protocol (`cv.annotation.v2`). Two independent annotators and a **third-person** adjudicator, with model-assisted and external labels prohibited and refused by code.
- Annotator package built: lossless images, an empty COCO template and the frozen instructions. No location, split or model output is included.

### Not done yet

- **No trained detector.** No production RF-DETR model or production ONNX export exists.
- **No labels.** No person has labelled the pilot windows yet.
- **CV-E4 not started.** No detection metric of any kind exists.
- **No real CV inference result.**
- **Gemini live conformance: NOT PASSED.** Live attempts received only `503`/`429` responses and no usable model output. Gemini stays disabled until the gate passes.
- **No `analyst.v3`, no Stage F (CV API, worker, UI), no reports.**

### Next milestone

```text
Human annotation → RF-DETR Small training → ONNX production model → CV-E4 → real CV inference → Stage F integration
     (next)
```

## Overview

Satellite change analysis is easy to make look convincing and hard to make trustworthy. Many steps decide the result: scene selection, cloud masking, compositing, grid alignment, thresholds, area denominators. When those steps are implicit, results cannot be reproduced or audited. When a language model is placed on top, it can produce fluent claims that no measurement supports.

Aether separates the two concerns explicitly.

1. **A deterministic measurement layer.** Every value is computed by versioned algorithms on the native Sentinel-2 grid. It is stored as immutable evidence linked to its source scenes, parameters, algorithm versions and artifacts.
2. **A constrained interpretation layer.**
   - The AI analyst receives a bounded, hashed evidence packet and must answer in a fixed structured schema.
   - A deterministic validator checks the answer against that packet.
   - A deterministic server renderer, not the model, writes every sentence and inserts every number.

## Why Aether?

Typical EO analysis workflows suffer from:
- **fragmented preprocessing:** masking, compositing and resampling choices scattered across scripts;
- **weak reproducibility:** results that cannot be regenerated byte for byte;
- **weak provenance:** numbers that cannot be traced to scenes, parameters and code;
- **opaque interpretation:** conclusions that mix measurement with inference;
- **uncontrolled LLM claims:** models that invent areas, coordinates, causes or confidence.

Aether's answer to each:
- **Deterministic processing:** fixed radiometry, masking, compositing and change rules, each versioned.
- **Evidence-backed measurements:** every displayed number is a `Measurement` inside immutable `Evidence`.
- **Explicit provenance:** source items, processing steps, parameters and content hashes are recorded for every run.
- **Strict contracts:** typed API, packet, schema, validator and renderer versions; any semantic change requires a version bump.
- **Validation and reproducibility:** regression, determinism and adversarial test suites, plus scripts that re-execute stored runs and compare the bytes.
- **Constrained AI interpretation:** the model can only cite evidence and choose from fixed vocabularies. It never produces text that a user sees.

## What Aether is becoming

### From spectral change to object-aware change

Aether is evolving from deterministic Sentinel-2 change analysis toward a **multimodal evidence system**. That system is designed to combine:
- medium-resolution multispectral observations;
- sub-metre aerial imagery;
- object detections from an independently evaluated model;
- temporal object matching;
- spectral change events;
- the spatial relationships between objects and events;
- end-to-end provenance;
- constrained AI interpretation.

The goal is not to replace deterministic analysis with AI. **The goal is to make AI operate on top of a trustworthy evidence layer.**

```text
                      ┌───────────────────────── evidence layer ─────────────────────────┐
  AOI ──┬─▶ Sentinel-2 L2A ─▶ indices ─▶ composites ─▶ Δ change events ──┐               │
        │     (10–20 m)        built ✔                  built ✔          │               │
        │                                                               ▼               │
        │                                                  spectral ↔ object fusion ─▶ evidence graph ─▶ constrained analyst ─▶ evidence-backed report
        │                                                   core built ✔ (synthetic)    │                 v2 built ✔ / v3 planned     planned
        │                                                               ▲               │
        └─▶ NAIP aerial ─▶ detector (ONNX) ─▶ postprocess ─▶ A/B object matching ───────┘
              (0.6 m)       infra built ✔      built ✔        core built ✔ (synthetic)
              pilot ✔       model: NOT TRAINED
                      └───────────────────────────────────────────────────────────────────┘
```

### Two complementary scales

| | **Spectral scale** (built) | **Object scale** (CV track; foundation built, model pending) |
|---|---|---|
| Source | Sentinel-2 L2A, 10–20 m | NAIP aerial imagery, about 0.6 m (current pilot source) |
| What it measures | NDVI, NDWI, MNDWI, NDBI; deterministic change statistics; SCL cloud masking | Building detections; matched, appeared and disappeared objects between two dates |
| How | Versioned deterministic algorithms on the native grid | RF-DETR Small (selected engineering baseline) via hash-pinned ONNX, then deterministic postprocessing, registration and matching |
| Evidence | Measurements, events, denominators, limitations | Detections, matches and fusion records, each with model provenance |

The two scales are **complementary evidence sources**. Neither one validates the other. The fusion contract records only the **spatial relationship** between a detection and a change event (`within`, `overlaps`, `near_boundary`, `outside`). It explicitly prohibits words such as "confirms", "proves", "caused by" or "construction occurred". A detection inside a spectral event is recorded as a coincidence in space, nothing more.

## Architecture

```mermaid
flowchart TD
    U["User · AOI + two periods"] --> CAT["Earth Search STAC catalogue<br/>Sentinel-2 L2A (sentinel-2-c1-l2a)"]

    subgraph M["Deterministic measurement layer"]
        CAT --> EL["Eligibility E1–E7 · observations"]
        EL --> RAD["Radiometry (scale/offset from STAC metadata)<br/>SCL cloud mask + dilation"]
        RAD --> IDX["Per-observation indices<br/>NDVI · NDWI · MNDWI · NDBI"]
        IDX --> CMP["Per-period median index composites<br/>native UTM grid (10 m / 20 m)"]
        CMP --> CHG["Change analysis change.index_diff.v1<br/>joint validity · co-registration · Δ = B − A<br/>categories · events · pixel-edge polygons"]
        CHG --> EV[("Evidence + measurements + provenance<br/>PostGIS · content-addressed artifacts · GeoPackage")]
    end

    subgraph CV["CV evidence layer (foundation built · model not yet trained · flag off)"]
        NAIP["NAIP via Planetary Computer<br/>licence admission · allow-list"] --> DET["ONNX Runtime detector (CPU)<br/>hash-pinned manifest"]
        DET --> PP["cv.postprocess.v1"]
        PP --> MT["cv.match.v2 / cv.register.v2<br/>A/B object matching"]
        MT --> FU["cv.fusion.v1<br/>spatial relation to change events"]
        CHG -. read-only .-> FU
        FU --> CVE[("CV evidence<br/>separate registry")]
    end

    subgraph I["Evidence-constrained interpretation layer"]
        EV --> PK["Analyst packet analyst.packet.v2<br/>allow-listed facts · hashed · event cap"]
        PK --> LLM["AI analyst (provider adapter)<br/>structured output only"]
        LLM --> VAL["Validator analyst.validator.v2<br/>parse · schema · integrity · semantics"]
        VAL -- "repairable: one repair" --> LLM
        VAL -- "integrity failure" --> REJ["invalid_output<br/>nothing rendered"]
        VAL -- "passed" --> REN["Deterministic renderer analyst.render.v2<br/>templates + Aether-inserted numbers"]
    end

    REN --> OUT["Web UI · REST API · audit records"]
    EV --> OUT
```

The analyst sits entirely downstream of the evidence. It cannot reach imagery, geometry, the database or the network, and nothing it outputs is shown verbatim. CV evidence is **not** part of the analyst packet today: `analyst.v3` is blocked until CV-E4 has been run and reviewed.

## Core design principles

| Principle | What it means in Aether |
|---|---|
| **Evidence first** | The AI receives a bounded, allow-listed evidence packet, never raw application state, geometry, names, imagery or catalogue strings. |
| **Deterministic measurement** | Indices, composites, coverage, co-registration, change significance, events and their statistics are computed by versioned deterministic algorithms. |
| **AI as interpreter** | The model cannot introduce measurements, geometry, coordinates, confidence values, or cause, intent and identity claims. Its schema has no free text. |
| **Fail closed** | Malformed, out-of-scope, unsupported or unsafe output is rejected as a whole. The system shows a refusal state, never partial output. |
| **Reproducibility** | Packets, validation results and rendered assessments are byte-deterministic. Stored analysis runs can be re-executed and compared with what was stored. |
| **Provider neutrality** | Analyst semantics are defined independently of any vendor. The provider, tier and model are configuration behind a capability-gated adapter. |
| **Provenance** | Every rendered claim carries the evidence IDs it rests on, which link back to measurements, artifacts and source scenes. |
| **Measure before you claim** | No model enters the evidence path until its data, licence, task, baseline and evaluation protocol are documented and frozen, **before** training. |

## Technical capabilities

| Layer | Technology / approach |
|---|---|
| EO imagery | Sentinel-2 Level-2A, collection `sentinel-2-c1-l2a` |
| Catalogue | Earth Search (STAC) via `pystac-client`; asset hrefs checked against an allow-listed prefix before any read |
| Radiometry | DN × scale + offset from per-asset STAC `raster:bands`; unexpected metadata excludes the item |
| Spatial grid | AOI's UTM zone on the native Sentinel-2 lattice (10 m and 20 m grids, 20 m nesting 10 m exactly); reflectance never reprojected or interpolated |
| Cloud masking | Sentinel-2 Scene Classification Layer (`mask.scl.v1`): valid classes 4/5/6; cloud and shadow classes dilated by a 60 m disk |
| Indices | NDVI, NDWI (McFeeters), MNDWI, NDBI, computed per observation (`indices.s2.v1`) |
| Compositing | Per-pixel median of per-observation indices, with a count of valid observations per pixel |
| Co-registration | Phase correlation on NIR composites (scikit-image); residual gate 0.5 px |
| Change analysis | `change.index_diff.v1`: Δ = B − A over jointly valid pixels; robust-reference and absolute thresholds; six change categories; 8-connected events with a minimum mapping unit |
| Geometry | Pixel-edge polygons in native UTM; authoritative `change_events.gpkg` (pyogrio), EPSG:4326 GeoJSON copy |
| Evidence | Immutable, run-scoped evidence and measurements with denominators, limitations, confidence bands and provenance |
| AI packet | `analyst.packet.v2`: canonical JSON, SHA-256 bound, allow-listed facts, top-20 event cap with explicit truncation metadata |
| AI schema / validation | `analyst.v2` structured output, validated by `analyst.validator.v2` (staged; repairable vs integrity failures) |
| Rendering | `analyst.render.v2` frozen templates with `analyst.precision.v1` number formatting |
| Provider architecture | Vendor-neutral `(provider, provider_tier, model)` interface with a capability gate; offline fake provider; Gemini adapter on the `google-genai` SDK (Interactions API) |
| Aerial imagery (CV) | NAIP via Microsoft Planetary Computer STAC; exact-host allow-list; GSD admission; licence admission record required before any read |
| Detector runtime (CV) | ONNX Runtime 1.32.0, `CPUExecutionProvider` only; model bytes sha256-checked before a session exists; strict `cv.model_manifest.v1` |
| Detector baseline (CV) | RF-DETR Small (Apache-2.0) as the **selected engineering baseline**, to be trained offline in a separate environment (`ml/cv_train`). Not trained yet |
| CV core | `cv.postprocess.v1`, `cv.match.v2` / `cv.register.v2`, `cv.fusion.v1`, separate CV evidence registry, `cv_detections.gpkg` |
| Jobs | PostgreSQL job table with `SELECT … FOR UPDATE SKIP LOCKED` worker, heartbeats and cancellation |
| Storage | Content-addressed artifact store (cloud-optimised GeoTIFFs, GeoPackage) |
| Backend | Python 3.13, FastAPI, Pydantic, SQLAlchemy, Alembic, rasterio/GDAL, rio-tiler map tiles |
| Database | PostgreSQL + PostGIS (Docker Compose for local development) |
| Frontend | Next.js 16, React 19, TypeScript, Tailwind CSS 4, MapLibre GL, OpenFreeMap basemap |
| Quality | pytest (unit, PostGIS integration, adversarial, determinism), Node test runner, ruff, mypy, ESLint, `tsc`, licence audit, CI on GitHub Actions |

Not used anywhere: Ultralytics/YOLO, CUDA in serving, or weights trained on DOTA, LEVIR or xView.

## Implementation

### Phase 1: deterministic EO snapshot

For one AOI and one period, Aether:
- validates the AOI (geodesic area up to 100 km²);
- searches Earth Search and applies eligibility rules (E1–E7);
- reads exact-lattice windows of six assets (blue, green, red and NIR at 10 m; SWIR and SCL at 20 m);
- normalises reflectance and applies the SCL mask;
- computes the four indices per observation, then builds median composites.

Coverage and index statistics are persisted as measurements inside immutable evidence, with outcomes that distinguish valid results from insufficient data. Results appear on the map as true-colour, index, valid-observation-count and no-data layers.

### Phase 2: deterministic change analysis

For one AOI and two season-matched periods A and B (each 30–120 days, with midpoints within 30 days of each other in the year), one self-contained run:
- runs the snapshot engine for each period, requiring at least 3 usable observations per period;
- computes **joint validity** and AOI joint coverage (minimum 0.5);
- checks **co-registration** with phase correlation. Registration that cannot be assessed is recorded as a blocking limitation, never silently ignored.
- computes **Δ = B − A** for NDVI, MNDWI and NDBI, flags significant change, and assigns one of six categories: water increase or decrease, built/bare increase, vegetation loss or gain, other significant;
- extracts **8-connected change events** with pixel-edge polygons and per-event measurements (area, median Δ per index, strength, support), plus a rule-based confidence band (`higher` / `moderate` / `lower`);
- reports change fractions over `joint_valid_area`, never over the whole AOI;
- writes an authoritative **GeoPackage** and persists everything in one transaction.

Scientific outcomes (`completed`, `insufficient_observations`, `insufficient_coverage`, `coregistration_failed`) are kept distinct from infrastructure failures. Identical requests return the existing run.

### Phase 3: evidence-constrained AI analyst

| Component | Implementation |
|---|---|
| Analyst packet | Deterministic builder that reads a completed change run read-only and emits allow-listed facts, measurements and limitations. Canonical JSON is SHA-256 bound. Text hygiene rejects markup or control characters in any field. |
| Structured schema | `analyst.v2`: claim types, sections, parameters, caveats and "unanswered" items drawn only from fixed vocabularies. There is no free text. |
| Staged validator | Parse → schema → integrity (evidence scope, packet binding, identifiers) → semantics → cross-field rules. Repairable failures get exactly one repair; integrity failures never do. |
| Deterministic renderer | Frozen templates and phrase tables. Aether inserts every number from packet measurements with fixed precision. Output is byte-identical across processes. |
| Provider abstraction | A vendor-neutral provider interface with a capability gate: structured JSON Schema output, system instruction, single request with no SDK retries, continuation disabled, output-token limit. |
| Orchestration | One shared retry and deadline budget (110 s global, at most 40 s per call, at most 5 provider requests). Timeout, rate-limit, unavailability and cancellation are each classified separately. |
| Persistence and worker | Additive migration `0003`. Sessions with one active session per request identity under concurrency. Immutable attempts, assessments, claims and claim-to-evidence links. A forward-only lifecycle with a single atomic terminal transaction. |
| API | Preflight, explicit consent with a versioned disclosure, idempotent submission, session polling, assessment, packet and audit retrieval. The API never calls a model; only the worker does. |
| Frontend | A collapsible "AI interpretation" panel below the deterministic results. It shows consent, a polled status, the rendered assessment, evidence links to the existing evidence panel, provenance, and AI claims inside the event inspector. |

Provider adapters support integration with compatible structured-output LLMs. The current development target is **Gemini** (`gemini-3.8-flash`, free tier, `google-genai` 3.6.1 Interactions API). Each provider, model and configuration must pass a live conformance gate on synthetic packets before it can be enabled. **Gemini has not passed that gate:** live attempts received only `503` capacity and `429` quota responses, so no tuple is conformed and the configuration fails fast with `provider_not_conformed`. An offline fake provider drives development and the test suites.

## Computer vision track

The CV track adds object-level evidence under the same rules as the spectral pipeline: frozen contracts first, deterministic code second, a model only after its data, licence and evaluation protocol are fixed. Everything is behind `AETHER_CV_DETECTION_ENABLED`, which defaults to `false`. Governing decision: ADR-025.

| Stage | Scope | State |
|---|---|---|
| **C** | Deterministic, model-free CV core: source admission, detector interface, postprocessing, registration and A/B matching, CV ↔ spectral fusion, CV evidence, persistence (migration `0004`) | **Built**; synthetic inputs and a scripted fake detector only |
| **D** | ONNX Runtime inference boundary (hash-pinned manifest, CPU only) and the NAIP Planetary Computer source adapter | **Built**; tested with a synthetic ONNX graph that is not a detector |
| **E** | Licence admission, annotation, dataset, training, export and CV-E4 evaluation tooling; real NAIP pilot | Tooling **built**; licence admitted; **17 pilot windows acquired**; annotation package ready; **labels, training and CV-E4 not done** |
| **F** | CV API, worker job and UI | Planned |
| **G** | `analyst.v3`: CV-aware analyst claims | Planned; blocked on CV-E4 |

**Evaluation gates.**
- **CV-E1:** contract conformance. Passed (engineering).
- **CV-E2:** determinism. Passed: byte-identical runner output across fresh processes.
- **CV-E3:** refusal and analyst-boundary checks. Passed (engineering).
- **CV-E4:** detection quality on held-out real data. **Not started.**

**The NAIP pilot (2026-12-13).**
- 17 windows of 565 × 565 px at 0.6 m (RGB, `uint8`, no nodata), each in its own 2 km block.
- Split by a pre-registered, hash-ordered design: 8 train, 2 val, 3 test and 4 hard-negative test windows. The hard negatives are a greenhouse complex, a solar farm, a container yard and a parking lot.
- Train/val use 2017–2019 imagery. Test and hard negatives use 2021 and 2023–2025, so no year is shared.
- Pixels, provenance and the annotator package are stored **outside git** under the licence admission record, as the repository's fixture policy requires.
- The split parameters are owner-approved for **this pilot dataset only**. They are not general protocol values.

RF-DETR Small is the **selected engineering baseline**. It was chosen for a permissively licensed (Apache-2.0) detector and weights path, documented ONNX export with CPU inference, and a maintained fine-tuning path. It is not claimed to be the best model for overhead imagery: its suitability is unestablished until CV-E4. Stage E checked the export structurally on a **randomly initialised** network: preprocessing matched upstream exactly, decoding agreed with upstream on all 1,200 probe queries, and repeat inference was byte-identical. These are code-correctness checks. They say nothing about detection quality.

## AI grounding and safety

Model output is treated as **untrusted input**.

- **Bounded input.** The packet contains only allow-listed facts and measurements for one run, with no geometry, AOI names, imagery or catalogue strings. Instruction-like markup in any packet string fails the build.
- **Evidence IDs and scoping.** Every claim must cite evidence IDs in the packet. IDs from another run or AOI, unknown IDs and events outside the packet are integrity failures.
- **Packet binding.** The answer must echo the packet's SHA-256. The request identity covers the packet hash, prompt hash, response-schema hash, provider, tier, adapter, model and configuration.
- **Vocabulary-only output.** Claim types, categories, topics and reasons are closed enums. Unknown fields, free text, cause, intent, identity and activity claims are rejected.
- **Fail closed.** An answer that fails integrity checks ends as `invalid_output` and nothing is rendered. A repairable answer gets one repair at most. A renderer failure becomes `internal_error`, never a partial answer.
- **Deterministic rendering.** Users see only server templates. Numbers come from Aether's measurements, and the frontend formats or computes nothing.
- **Immutable audit.** Packets, raw model outputs (as escaped data), validation reports and rendered assessments are stored immutably. Packet and audit endpoints expose them for review.
- **Consent and data handling.** Each request requires explicit acknowledgement of a disclosure specific to the provider and tier. API keys come from the environment only and are never logged, persisted, hashed into identities or returned.
- **Provider-neutral semantics.** Changing the provider or model changes configuration and request identity, never the packet, schema, validator, renderer or API meaning.

## Reproducibility and validation

**Engineering validation** establishes deterministic behaviour, contract enforcement, reproducibility and failure handling. **Scientific accuracy evaluation** asks how well detected change, or detected objects, match reality on the ground. It is a separate, pre-registered protocol. No accuracy is inferred from software tests.

| Check | Recorded result |
|---|---|
| Phase 1 reproduction (`scripts/repro_check.py`) | 6/6 stored snapshot runs re-executed; 48/48 measured artifacts byte-identical |
| Phase 2 reproduction (`scripts/repro_change_check.py`) | 2/2 stored change runs re-executed; artifacts including the GeoPackage, evidence, measurements and events identical |
| Packet determinism | 19/19 evaluation packets byte- and hash-identical across three processes with different hash seeds |
| Adversarial evaluation | 87 fixtures across 24 categories: all rejected with the exact expected codes, and all end `invalid_output` with nothing rendered and the exact number of provider calls |
| Injection evaluation | 44 synthetic checks: markup fails closed; plain instruction text stays packet data, never reaches the system instruction or rendered output; a provider that obeys the injection is rejected |
| Infrastructure fixtures | Retry, rate-limit, timeout, deadline, cancellation and reaper scenarios with exact provider-call counts |
| Renderer and orchestration | Byte-identical rendered assessments across processes; identical responses give identical terminal sessions |
| CV-E2 determinism | Stage C (fake detector) and Stage D (synthetic ONNX) runner outputs byte-identical across fresh processes; hashes recorded in [`docs/cv/STAGE-E.md`](docs/cv/STAGE-E.md) |
| NAIP pilot reproducibility | 17/17 windows read twice at acquisition with identical pixels; a later independent re-read matched 17/17; label-free dataset preflight passed with 0 errors |

The deterministic pipeline has also run end to end on real Sentinel-2 data: two live A/B change runs on civilian demonstration areas (Davis, CA and Alviso, CA). These show the pipeline works on real imagery; they are not accuracy measurements. Details are in [`docs/phase-2/README.md`](docs/phase-2/README.md) and [`docs/phase-3/EVALUATION-RESULTS.md`](docs/phase-3/EVALUATION-RESULTS.md).

## Target evaluation for the first CV model

> **No CV metric exists yet.** Everything in this section describes how the first model **will be** evaluated. Values will be published only after CV-E4 has run on the frozen test split.

The engineering objective is ambitious: a building detector that holds up on **geography and years it has never seen**, including scenes built to fool it. The evaluation protocol (`cv.eval.v2`, [`CV-EVALUATION-PROTOCOL.md`](docs/cv/CV-EVALUATION-PROTOCOL.md)) is frozen **before** any label or model exists:

| Aspect | Protocol |
|---|---|
| Geographic holdout | Whole 2 km blocks per split; test blocks separated from train/val by at least one block |
| Temporal holdout | At least one test year absent from train and val |
| Hard negatives | A separate `test_hard_negative` set (greenhouses, solar farms, container yards, parking lots and similar), reported as false positives per km² by confuser category |
| Metrics | Precision and recall at IoU 0.5 at a threshold frozen on `val`; AP@0.5 (101-point, COCO-style) |
| Uncertainty | 95% bootstrap intervals over blocks (1,000 resamples, seed 0) |
| Test discipline | The test split opens only once the dataset, model, threshold and versions are frozen and hashed. Every run is logged |
| Labels | Human only: two independent annotators plus a third-person adjudicator. Model-assisted, footprint and OSM labels are refused by code |

**No numeric pass mark is set.** By owner decision (2026-12-12), CV-E4 is a measurement and reporting gate: the metrics are reported as measured, with their intervals. An acceptance threshold can only be added, with a date, **before** the test split is first opened. A threshold chosen after seeing results is invalid by rule. The 17-window pilot exists to exercise the whole loop on real data. It is too small to support strong accuracy claims, and its results will be reported as pilot results.

## What we expect to demonstrate

> **Planned, not yet demonstrated.** These are evaluation goals for after CV-E4.

After CV-E4, Aether is intended to demonstrate that deterministic spectral change evidence and independently evaluated aerial object detections can be combined into a single provenance-preserving evidence layer. Specifically, it aims to show:

- building detection measured on **held-out geography and held-out years**, with honest uncertainty;
- **temporal building comparison**: buildings matched, appeared or disappeared between two aerial dates;
- **object-level change evidence**, stored with the same immutability and provenance as spectral evidence;
- the **spatial relationship** between object detections and Sentinel-2 change events, recorded as a relation, never as a causal claim;
- **unbroken provenance** from source imagery → model hash → detection → match → fusion → analyst claim;
- **AI interpretation constrained to those validated artifacts**, under the same fail-closed validator discipline as `analyst.v2`.

## Web application

1. **Select or create an AOI** by pasting a GeoJSON geometry. It is validated and measured geodesically.
2. **Choose the analysis mode:** a snapshot of one period, or change between Period A and Period B.
3. **Run preflight**, which checks catalogue availability, eligible observations and grid support without reading pixels.
4. **Submit the analysis** and follow job progress, with cancellation if needed.
5. **Inspect the layers:** true colour, index composites, valid-observation counts, Δ layers, change categories and the not-compared mask.
6. **Inspect change events** in the event inspector: category, area, confidence band and boundary flag.
7. **Open evidence and provenance:** measurements, limitations, source scenes, processing steps and artifacts.
8. **Request an AI interpretation:** review what will be sent, read the disclosure, acknowledge it and send.
9. **Review structured findings:** summary, findings, per-event interpretation, limitations, and topics the analyst explicitly leaves unanswered.
10. **Trace each finding to evidence:** every evidence ID on a claim opens the evidence panel.

CV results are not shown in the web application yet. That is Stage F.

## API

All routes are under `/api/v1`. The OpenAPI document is served at `/docs` when the API is running.

| Area | Method and route | Purpose |
|---|---|---|
| Meta | `GET /health` | Status, algorithm and analyst versions, capabilities |
| Projects and AOIs | `POST/GET /projects` · `GET/DELETE /projects/{project_id}` · `POST/GET /projects/{project_id}/aois` · `GET /aois/{aoi_id}` | Projects and immutable AOIs |
| Catalogue | `POST /catalog/search` | Earth Search scene search with eligibility |
| Analyses | `POST /analyses/preflight` · `POST /analyses` · `GET /analyses/{analysis_id}` · `GET /projects/{project_id}/analyses` | Preflight, submit (snapshot or change), status |
| Results | `GET /analyses/{analysis_id}/layers` · `GET /changes` · `GET /analyses/{run_a}/compare/{run_b}` | Map layers, change events as GeoJSON, whether two snapshots may be shown side by side (computes nothing) |
| Evidence | `GET /evidence/{evidence_id}` · `GET /evidence/{evidence_id}/provenance` | Evidence and its full provenance chain |
| Jobs | `GET /jobs/{job_id}` · `POST /jobs/{job_id}/cancel` | Job status and cancellation |
| Tiles | `GET /tiles/{artifact_id}/{z}/{x}/{y}.png` | Map tiles rendered from stored artifacts |
| Analyst | `GET /analyses/{analysis_id}/analyst/preflight` | Eligibility, packet hash and scope, provider and tier, disclosure (no model call) |
| | `POST /analyses/{analysis_id}/analyst` | Submit with explicit consent; idempotent per request identity |
| | `GET /analyses/{analysis_id}/analyst` | Analyst sessions of a run, newest first |
| | `GET /analyst/sessions/{session_id}` | Session status, provider metadata, error code |
| | `GET /analyst/sessions/{session_id}/assessment` | The stored rendered assessment (completed sessions only) |
| | `GET /analyst/sessions/{session_id}/packet` | The exact canonical packet that was sent |
| | `GET /analyst/sessions/{session_id}/audit` | Per-attempt raw output (as data), validation report and retries |

There are no CV endpoints yet (Stage F). Endpoint details: [`docs/phase-1/API.md`](docs/phase-1/API.md), [`docs/phase-2/API.md`](docs/phase-2/API.md), [`docs/phase-3/API.md`](docs/phase-3/API.md).

## Repository structure

```text
Project-Aether-2.0/
├── apps/
│   ├── api/                      Python 3.13 backend (uv)
│   │   ├── src/aether/
│   │   │   ├── geo/              deterministic EO engine: AOI, grid, STAC, radiometry, masks,
│   │   │   │                     indices, composites, co-registration, change analysis
│   │   │   ├── evidence/         evidence, measurements and provenance
│   │   │   ├── analyst/          packet, schema, validator, renderer, prompt, orchestrator,
│   │   │   │                     provider interface, fake and Gemini adapters
│   │   │   ├── cv/               CV core: source, NAIP adapter, licence admission, ONNX detector,
│   │   │   │                     postprocess, match, fusion, CV evidence, annotation, dataset, evaluation
│   │   │   ├── services/         snapshot, change and analyst persistence
│   │   │   ├── jobs/             queue and worker
│   │   │   ├── api/              FastAPI app, analyst routes, tiles
│   │   │   ├── db/ domain/ storage/
│   │   ├── migrations/versions/  0001 Phase 1 · 0002 Phase 2 · 0003 Phase 3 analyst · 0004 CV evidence layer
│   │   └── tests/                unit, integration (PostGIS), fixtures
│   └── web/                      Next.js frontend (pnpm)
│       └── src/{app,components,lib}
├── ml/cv_train/                  offline training and ONNX export environment (own lock; never a serving dependency)
├── docs/                         LOCAL-DEV, phase-1, phase-2, phase-3, cv (contracts and stage records)
├── infra/                        PostGIS via Docker Compose
└── scripts/                      reproduction checks, demo, CV dataset tooling, licence report, fixture tools
```

## Local development

Single user, localhost only. The API refuses to bind to a non-loopback address. No GPU is needed. Full guide: [`docs/LOCAL-DEV.md`](docs/LOCAL-DEV.md).

**Prerequisites:**
- Docker with Compose, which runs PostGIS only;
- `uv`, which installs Python 3.13 and the locked dependencies;
- Node.js 26 and pnpm 11;
- HTTPS access to Earth Search and its Sentinel-2 bucket.

**Database**

```bash
cp infra/.env.example infra/.env            # set AETHER_DB_PASSWORD (git-ignored)
docker compose -f infra/compose.yaml up -d  # PostGIS on 127.0.0.1:55432 (databases aether + aether_test)
```

**Backend:** all commands run from `apps/api`.

```bash
cd apps/api
cp .env.example .env                  # set AETHER_DATABASE_URL with the password from infra/.env
uv sync                               # Python 3.13 environment from uv.lock
uv run alembic upgrade head           # migrations 0001 → 0004
uv run python -m aether.api.app       # API on http://127.0.0.1:8000 (OpenAPI at /docs)
uv run python -m aether.jobs.worker   # worker, in a second terminal
```

**Frontend**

```bash
cd apps/web
pnpm install
pnpm dev                              # http://127.0.0.1:3000, proxies /api to the backend
```

**Environment.**
- `apps/api/.env.example` documents every setting: database, storage root, STAC endpoint, log level, test database, and the optional AI analyst.
- `.env` files are git-ignored. Never commit real credentials.
- With no analyst provider configured, the analyst reports itself unavailable and the rest of the application is unaffected.
- Provider configuration and the conformance gate are described in [`docs/phase-3/PROVIDERS.md`](docs/phase-3/PROVIDERS.md).

## Testing

```bash
# Backend (from apps/api)
uv run pytest                                      # unit tests; network and live-model tests excluded by default
AETHER_TEST_DATABASE_URL=… uv run pytest           # plus PostGIS integration tests (separate, disposable database)
uv run ruff check src tests migrations ../../scripts
uv run ruff format --check src tests
uv run mypy src
uv run python ../../scripts/licence_report.py --fail-on-denied

# Reproduction of stored runs (from apps/api, against the development database)
uv run python ../../scripts/repro_check.py         # snapshot runs
uv run python ../../scripts/repro_change_check.py  # change runs

# Frontend (from apps/web)
pnpm test                                          # presentation-logic tests (Node test runner)
pnpm typecheck && pnpm lint && pnpm build
```

The suites include:
- the analyst evaluation: `tests/unit/test_analyst_validator.py` and `test_analyst_evaluation.py` for the adversarial, injection and determinism checks;
- `tests/integration/test_analyst_evaluation_db.py` for packets built from persisted runs;
- the CV suites (`tests/unit/test_cv_*.py`): contract conformance, determinism, refusal paths, the ONNX boundary, the NAIP adapter, licence admission, acquisition, annotation and dataset leakage checks. All CV tests run offline on synthetic inputs.

Tests that reach external services are opt-in markers, never part of the default run:
- `live` reaches Earth Search;
- `live_llm` runs the live model conformance gate.

CI (`.github/workflows/ci.yml`) runs the backend checks against a PostGIS service and the frontend checks.

## Roadmap

Roadmap **states**, not measured progress. A full bar means built and verified to the engineering standard of that stage; a partial bar means the stage is under way.

```text
Phase 1  ████████████████████  Sentinel-2 evidence                      built · reproducible
Phase 2  ████████████████████  Deterministic change analysis            built · reproducible
Phase 3  ████████████████░░░░  Evidence-grounded AI analyst             built offline · live provider gate not passed
Stage C  ████████████████████  Deterministic CV foundation              built · synthetic only
Stage D  ████████████████████  ONNX + NAIP infrastructure               built · no production model
Stage E  ██████████░░░░░░░░░░  Human labels → model → CV-E4             pilot acquired · annotation next
Stage F  ░░░░░░░░░░░░░░░░░░░░  CV API / worker / frontend               planned
Stage G  ░░░░░░░░░░░░░░░░░░░░  Analyst v3 (CV-aware)                    planned · blocked on CV-E4
Phase 4  ░░░░░░░░░░░░░░░░░░░░  Evidence-backed reporting                planned
```

**Immediate (Stage E):**
- human annotation of the 17 pilot windows: two independent annotators and a third-person adjudicator;
- the `cv.dataset_manifest.v2` manifest, whose hash becomes the dataset version;
- RF-DETR Small fine-tuning offline, on `train` only, with model selection on `val`;
- ONNX export with structural checks repeated on the trained model, then a production manifest;
- **CV-E4** on the frozen test split, with results reported as measured.

**Then:**
- **Stage F:** CV API, worker job and map layers for detections, matches and fusion relations.
- **Stage G / `analyst.v3`:** CV-aware claim types and templates, under the same validator discipline. This happens only after CV-E4 has been reviewed.
- **Live provider conformance:** complete the gate and the owner-reviewed live evaluation before any model is enabled as the default analyst.
- **Reports (Phase 4):** evidence-templated reports built only from validated claims.
- **Interactive analyst:** a question-and-answer mode over read-only evidence tools, under the same contracts.
- **Scientific evaluation of spectral change:** a labelled protocol for change-detection accuracy, and calibration of today's engineering thresholds.
- **Additional providers:** further structured-output model adapters, each with its own disclosure and conformance gate.
- **Deployment hardening:** an S3-compatible artifact store and an authentication design before any non-local deployment.
- **Further learned models (post-MVP):** candidates such as learned cloud masking or segmentation, each gated by an architecture decision, licensed data and an evaluation, as the building detector is.

## Limitations

**Spectral pipeline**
- **Resolution and sensor.** Sentinel-2 at 10–20 m from one collection; small features and sub-pixel change are out of reach.
- **Observation availability.** Cloud cover and too few usable observations yield explicit `insufficient_*` outcomes rather than numbers. SCL masking can miss thin cloud and confuse bright surfaces.
- **Seasonal comparability.** Periods must be season-matched; phenology and illumination still influence index differences.
- **Engineering thresholds.** Change thresholds, minimum mapping unit and confidence-band rules are versioned, untuned engineering defaults, not calibrated values. Confidence bands indicate data quality, not probability.
- **Categories.** Category names describe a typical correlate of an index change, not verified land cover.
- **Co-registration support.** AOIs narrower than about 2.16 km on either axis cannot have registration verified; their events carry a blocking limitation and a `lower` band.

**AI analyst**
- **Interpretation scope.** The AI analyst can only be as informative as the deterministic evidence. It interprets at most the 20 largest events per run, with an explicit truncation notice.
- **Live provider.** No live provider has passed conformance. The analyst has been verified offline with a fake provider only. A live model's answer quality has not been evaluated.

**Computer vision**
- **No model.** There is no trained detector, no production ONNX model and no real CV inference result. CV-E4 has not started.
- **Synthetic verification only.** Matching, registration and fusion are verified on synthetic inputs. The CV registration gate uses an untuned threshold that CV-E4 must evaluate.
- **Small pilot.** 17 windows from 17 US sites is a pilot. Any first metrics will carry wide uncertainty and will be reported as pilot results.
- **NAIP coverage.** NAIP is US-only aerial imagery acquired on state cycles of about 2–3 years, so A/B object comparisons span years, not months.
- **Off by default.** CV is behind a feature flag and has no API or UI yet.

**Scope of use.** Single user, local deployment, no authentication. Aether is an observation and measurement tool, not a targeting or attribution system.

## What is proven, and what is not

| Claim | Status |
|---|---|
| The Sentinel-2 pipeline is deterministic and reproducible | **Verified by engineering checks:** byte-identical re-execution of stored runs |
| The pipeline runs end to end on real imagery | **Demonstrated:** two live A/B runs |
| The analyst rejects unsupported claims | **Verified offline:** every adversarial and injection fixture fails closed; nothing is rendered |
| Spectral change matches change on the ground | **Not evaluated.** Thresholds are untuned engineering defaults |
| A live LLM conforms to the analyst contract | **Not established:** Gemini gate not passed |
| The CV pipeline is deterministic and fails closed | **Verified on synthetic inputs** (CV-E1–E3) |
| Real NAIP windows are admitted, reproducible and leakage-checked | **Verified** for the 17-window pilot |
| A detector finds buildings accurately | **Unknown.** No model exists yet. CV-E4 will measure it |
| Object and spectral evidence can be fused usefully | **Planned.** The fusion core exists; real-data demonstration follows CV-E4 |

## Documentation

- [Local development](docs/LOCAL-DEV.md)
- Phase 1: [architecture and scientific pipeline](docs/phase-1/ARCHITECTURE.md) · [API](docs/phase-1/API.md) · [known limitations](docs/phase-1/KNOWN-LIMITATIONS.md)
- Phase 2: [change analysis](docs/phase-2/README.md) · [API](docs/phase-2/API.md) · [known limitations](docs/phase-2/KNOWN-LIMITATIONS.md)
- Phase 3:
  - [packet builder](docs/phase-3/PACKET-BUILDER.md) · [validator](docs/phase-3/VALIDATOR.md) · [renderer](docs/phase-3/RENDERER.md) · [orchestration](docs/phase-3/ORCHESTRATION.md)
  - [providers](docs/phase-3/PROVIDERS.md) · [persistence](docs/phase-3/PERSISTENCE.md) · [API](docs/phase-3/API.md) · [frontend](docs/phase-3/FRONTEND.md)
  - [evaluation results](docs/phase-3/EVALUATION-RESULTS.md) · [release readiness](docs/phase-3/RELEASE-READINESS.md) · [provider conformance record](docs/phase-3/GEMINI-CONFORMANCE.md)
- Computer vision:
  - stage records: [Stage C](docs/cv/STAGE-C.md) · [Stage D](docs/cv/STAGE-D.md) · [Stage E](docs/cv/STAGE-E.md)
  - contracts: [source](docs/cv/CV-SOURCE-CONTRACT.md) · [detector](docs/cv/CV-DETECTOR-CONTRACT.md) · [postprocess](docs/cv/CV-POSTPROCESS-CONTRACT.md) · [match](docs/cv/CV-MATCH-CONTRACT.md) · [fusion](docs/cv/CV-FUSION-CONTRACT.md) · [licence admission](docs/cv/CV-LICENCE-ADMISSION-CONTRACT.md)
  - [annotation specification](docs/cv/CV-ANNOTATION-SPEC.md) · [evaluation protocol](docs/cv/CV-EVALUATION-PROTOCOL.md)

---

Imagery attribution: contains modified Copernicus Sentinel data. NAIP imagery: USDA Farm Production and Conservation Business Center, Geospatial Enterprise Operations (accessed via Microsoft Planetary Computer). Basemap: OpenFreeMap © OpenMapTiles, data from OpenStreetMap.
