# Building annotation specification (`cv.annotation.v2`)

**Status:** **Frozen 2026-12-12** (owner decisions §0 and detail rules §7) · v1 drafted 2026-12-11, v2 2026-12-12 · **Implements:** `cv.eval.v2` §4 (frozen, unchanged from `cv.eval.v1` §4; it wins on any conflict) · **Code:** `aether/cv/annotation.py`

## 0. Owner decisions, frozen 2026-12-12

1. Only `building`.
2. Visible roof only, judged from this window's pixels; no other imagery, maps, footprints or model output.
3. Annotate the entire image window. A partial building gets its visible portion only; a hidden portion is never guessed.
4. Shorter side < 4 m: draw it; the code marks it ignored.
5. No hand-drawn ignore regions.
6. Model-generated and model-assisted labels are prohibited. Microsoft footprints, OSM and all other external labels are prohibited.
7. Confusers are evaluation-only and never training labels.
8. Two different annotators label independently. The adjudicator is a **third** person: `adjudicator ∉ {annotator_A, annotator_B}` (code: `adjudicator_not_independent`).
9. Provenance kept: annotator IDs, start and completion times, adjudicator ID, adjudication time, disagreement category, written reason, and both original passes. An original pass is never overwritten.

Rules marked † go beyond `cv.eval.v2` §4 to make labelling unambiguous. All of them are frozen by owner decision (§0, §7).

**v1 → v2 (2026-12-12).** v1 recorded neither who adjudicated nor when, and dated each pass to the day only. v2 records UTC start and completion times for each pass, the adjudicator, the decision time, and a category plus a reason for every decision. v1 files are refused (`annotation_version_retired`). No v1 label was ever produced. v2 also drops v1's rule that the review may not be dated before the first pass: the two passes are independent, so their order carries no meaning.

## 1. What is labelled

The only class is `building`: a permanent roofed structure (`cv.eval.v2` §4). Permanence is judged only from what the image shows: a roofed structure that looks building-like in this window counts, and nothing is inferred from context or other knowledge. Draw one axis-aligned box around the **visible roof outline**, judged from the pixels of the window alone. Do not use other imagery, maps, footprints or any model output.

| Case | Rule |
|---|---|
| Visible roof criterion † | Label only what is visibly the roof of a building-like structure in this window. Do not label from memory, context or other sources |
| Partial building at the window edge † | Box only the visible part, clipped to the window |
| Touching buildings, one continuous roof | One box |
| Touching buildings, visibly separate roofs (visually separable: different height, material or a roof line) | One box each |
| Overlapping boxes (L-shapes, courtyards, neighbours) | One box each; boxes may overlap |
| Occlusion by trees † | Box the visible roof only. Do not guess the hidden extent. A roof that is entirely hidden is not labelled |
| Vegetation on the roof (green roof, overgrown ruin) † | Label it if the roof outline is still recognisable as a structure; otherwise do not |
| Shadows † | Shadows are never part of the box. A shadow on a roof does not shrink the box |
| Sheds and outbuildings | Roofed shed-like structures that are visibly building-like in the image are annotated as buildings. Permanence is never inferred from context. A shorter side under 4 m is drawn anyway and ignored automatically (below) |
| Under construction † | Label it if a roof exists; a bare slab or frame without a roof is not a building |
| Ambiguous structure † | Each person decides alone. Any disagreement goes to adjudication (§4) with a category and a written reason |
| **Minimum size** | Draw everything. A box whose shorter side is **under 4 m** is marked `ignore` by the code from its size: neither a hit nor a miss (`cv.eval.v2` §4) |
| AOI edge | Windows include a margin beyond the AOI. Label every building in the **whole window** (owner decision 3). Which labels are scored is decided by code from the postprocess step-6 rule, never by the annotator (CV-EVALUATION-PROTOCOL §5.2) |
| Ignored regions | There are no free-drawn ignore regions (owner decision 5). "Ignored" means only the < 4 m rule and the AOI-edge rule above, both derived by code, so nobody can exclude an area by hand |

**Not buildings:** vegetation, roads, parking surfaces, bare ground, shadows, greenhouses, tents, shipping containers, carports without walls, ground solar arrays, storage tanks, vehicles.

## 2. Confusers (hard negatives)

The second annotator (`review`) marks regions likely to cause false detections: `agricultural_structure`, `carport`, `container_yard`, `greenhouse`, `parking_lot`, `rock_outcrop`, `solar_farm`, `storage_tank`, `tent`.

- Mark the **area**, such as the parking lot. Never mark individual vehicles or people †.
- Confusers only break down false positives in the evaluation. They are never exported for training.

## 3. Geometry

- Coordinates are window pixels. The origin is the upper-left corner of the upper-left pixel; x points right, y down.
- Edges are continuous: the full window is `[0, W] × [0, H]`. Values are stored as whole hundredths of a pixel (`box_q`).
- A box must have positive area and lie inside the window. Two boxes by one person with IoU ≥ 0.9 count as a duplicate † and refuse the file.

## 4. Who, how and when

1. **Two independent passes.** Person A draws every box (`first_pass`). Person B, a **different** person, labels the same window without seeing A's boxes † (`review`). Each pass records `annotator`, `started_at` and `completed_at` as ISO 8601 times with a UTC offset; a time without an offset is refused.
2. **Disagreements.** Boxes are paired one to one at IoU ≥ 0.5. Every unpaired box, from either pass, is a disagreement.
3. **Adjudication.** If there is at least one disagreement, `adjudication` names the `adjudicator`, gives `decided_at` (not before both passes were completed), and lists one decision per disagreement:
   - `decision`: `keep` or `drop`;
   - `category`: one of `missed_by_one_annotator`, `not_a_building`, `below_visibility`, `occluded_or_shadowed`, `ambiguous_structure`, `merge_or_split`, `box_extent`, `other`;
   - `reason`: a written sentence, never empty.

   With no disagreement, `adjudication` is `null`.
4. **Nothing is overwritten.** Both passes stay in the file as drawn. Final boxes are derived: the reviewer's box for each agreed pair, plus every kept box. They are never stored.

- IDs are pseudonymous (`ann-01`). Keep the key to real names outside the dataset. The adjudicator is a third person, never either annotator (owner decision 8); the manifest records who it was.
- `method` must be `manual`. Model-generated, model-assisted or imported labels (Microsoft footprints, OpenStreetMap, other datasets) are not allowed. Allowing model-assisted labelling would need a contract change.
- Agreement is the pooled box F1 at IoU 0.5 between the two passes, recorded in the manifest. No minimum is set.

## 5. Any annotation tool works

`scripts/cv_dataset.py export-png` writes lossless tiles. `import-coco` reads each person's COCO export (categories `building` and `confuser:<category>`), with `--{first,review}-{by,started,completed}`. It writes disagreements with adjudicator `UNASSIGNED` and decisions `UNDECIDED`, which the checks refuse until a person fills them in.

## 6. Provenance recorded in the dataset manifest (`cv.dataset_manifest.v2`)

For every window:
- source, item ID, acquisition date, CRS, transform, GSD, window bounds and window sha256;
- annotation version, label sha256 (canonical JSON), both annotators and their completion times;
- adjudicator, decision time, the number of disagreements and every decision with its category;
- hard-negative region count, split and 2 km block.

Once per dataset: the S-L1 admission record and its sha256. `scripts/cv_dataset.py audit` prints the E3 data-quality report (`cv.dataset_audit.v1`).

## 7. Detail rules, frozen 2026-12-12 (owner decision)

1. Only `building` is annotated. People, vehicles, aircraft, ships, military or tactical objects, weapons and any other class are excluded; no class is added.
2. Visible roof only.
3. Annotation uses only the current image window.
4. No other imagery, maps, footprints or model output.
5. A partial building gets its visible portion.
6. Hidden structures are never guessed.
7. A structure under construction counts only when a roof is visibly present.
8. Shadows are never included in a box.
9. A vegetated roof counts only when the building outline remains recognisable.
10. Touching buildings with visually separable roofs get separate boxes; one continuous roof is one box.
11. A box with shorter side < 4 m is drawn, and code marks it ignored for evaluation.
12. No hand-drawn ignore regions.
13. Roofed shed-like structures that are visibly building-like in the image are buildings; permanence is not inferred.
14. Two independent annotators.
15. A third-person adjudicator (`adjudicator_not_independent`).
16. Two boxes by the same annotator with IoU ≥ 0.9, computed in the §3 coordinate convention, are a duplicate, and the file is refused (`annotation_duplicate`).
17. Confusers are recorded only as evaluation confuser *areas* (§2) by the second annotator, never as individual people or vehicles, and never become training labels.

**Agreement:** pooled box F1 at IoU 0.5 between the two passes, reported as measured. There is no minimum.
