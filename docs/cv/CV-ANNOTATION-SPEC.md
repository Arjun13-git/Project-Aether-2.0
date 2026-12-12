# Building annotation specification (`cv.annotation.v1`)

**Status:** Draft 2026-12-11, **owner approval pending** · **Implements:** `cv.eval.v2` §4 (frozen, unchanged from `cv.eval.v1` §4; it wins on any conflict) · **Code:** `aether/cv/annotation.py`

Rules marked † are not in `cv.eval.v2` §4. They were needed to make labelling unambiguous and are what approval covers.

## 1. What is labelled

The only class is `building`: a permanent roofed structure. Draw one axis-aligned box around the visible roof outline.

| Case | Rule |
|---|---|
| Attached buildings under one continuous roof | One box |
| Building whose boxes overlap a neighbour's | One box each; overlap is allowed |
| Shorter side under 4 m | Draw it. The code marks it `ignore` (neither hit nor miss) from the box size |
| Building cut by the window edge † | Box only the visible part |
| Partly hidden by trees or shadow † | Box the visible roof. Do not guess hidden extent |
| Cannot tell whether it is a building † | Each person decides alone. A disagreement goes to adjudication with a written reason |

**Not buildings:** vegetation, roads, parking surfaces, bare ground, shadows, greenhouses, tents, shipping containers, carports without walls, ground solar arrays, storage tanks, vehicles.

## 2. Confusers (hard negatives)

The reviewer marks regions likely to cause false detections: `agricultural_structure`, `carport`, `container_yard`, `greenhouse`, `parking_lot`, `rock_outcrop`, `solar_farm`, `storage_tank`, `tent`.

- Mark the **area**, such as the parking lot. Never mark individual vehicles or people †.
- Confusers only break down false positives in the evaluation. They are never exported for training.

## 3. Geometry

- Coordinates are window pixels. The origin is the upper-left corner of the upper-left pixel; x points right, y down.
- Edges are continuous: the full window is `[0, W] × [0, H]`. Values are stored as whole hundredths of a pixel (`box_q`).
- A box must have positive area and lie inside the window. Two boxes by one person with IoU ≥ 0.9 count as a duplicate †.

## 4. Who and how

1. Person 1 draws all boxes from the pixels (`first_pass`).
2. Person 2, a **different** person, labels the same window (`review`) without seeing the first pass †.
3. Boxes are paired at IoU ≥ 0.5. Every unpaired box is decided `keep` or `drop`, with a written reason.
4. Final boxes are the reviewer's box for each pair, plus the kept ones. They are derived, not stored.

- IDs are pseudonymous (`ann-01`). Keep the list of real names outside the dataset.
- `method` must be `manual`. Model-generated or imported labels (Microsoft footprints, OpenStreetMap, other datasets) are not allowed.
- Agreement is the pooled box F1 at IoU 0.5 between the two passes. It is recorded in the manifest. No minimum is set.

## 5. Any annotation tool works

`scripts/cv_dataset.py export-png` writes lossless tiles. `import-coco` reads each person's COCO export, with categories `building` and `confuser:<category>`. It leaves disagreements as `UNDECIDED`, which the checks refuse until a person decides.

## 6. Audit notes for approval (2026-12-12; documentation only, no rule changed)

Checked against the code (`annotation.py`, `dataset.py`):

| Requirement | Status |
|---|---|
| Only `building` active; confusers are evaluation-only regions | Enforced (`CLASS`, `CONFUSER_CATEGORIES`; confusers never exported for training) |
| No Microsoft footprints, OSM or other external labels; no model-generated labels | Enforced by `method = "manual"`; there is no import path for footprint or vector datasets. Provenance of the drawing itself rests on the annotators' attestation |
| Two independent people, explicit adjudication with a written reason | Enforced (`reviewer_not_independent`, `adjudication_invalid`, `adjudication_incomplete`) |
| Annotator identity and date | Pseudonymous IDs for both passes; **date only (day precision)**, review not before first pass |
| Visible evidence only; tiny objects | Rule in §1; the < 4 m `ignore` rule is derived from box size in code |
| Deterministic format and hashing | Label hash = canonical-JSON sha256; manifest rows sorted by `window_sha256`; manifest records `label_sha256` and `window_sha256` for every tile, plus the S-L1 admission record and the imagery source |

**Open for the owner before approval** (each would be a new `cv.annotation` version, not a silent change):
1. **Adjudicator identity is not recorded.** The adjudication entry holds the decision and reason only.
2. **Times are not recorded**, only dates. Day precision is enough to order the two passes; add a time field only if the owner wants it.
