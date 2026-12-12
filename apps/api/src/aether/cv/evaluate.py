"""CV-E4 measurement (cv.eval.v2 §5): threshold selection on ``val``, frozen test metrics, registration rates.

cv.eval.v2 §5.0 separates four thresholds (CV-EVALUATION-PROTOCOL.md):

- A. ``EVAL_CANDIDATE_FLOOR_Q`` (0.05): the evaluation score domain. Candidates are the output of the production
  postprocess steps 0–7 (``surviving_candidates``) with this floor in place of ``τ_floor``. The val F1 curve and the
  test PR curve / AP@0.5 are built from these, so AP is not truncated at the production floor.
- B. ``τ_det``, selected on ``val`` only, from the grid {0.05, …, 0.95}.
- C. Test evaluation: precision, recall and hard-negative false positives at the frozen ``τ_det`` from the exact
  production postprocess (steps 0–9). The test split is read once, only against a matching freeze record.
- D. The production operating threshold: the ``τ_det`` / ``τ_floor`` of the implemented ``cv.postprocess`` version.
  The test split stays closed unless D equals the frozen B (§6).

Every test tile is checked so that the production detections equal the evaluation candidates whose score is at least
the production ``τ_floor`` (same boxes and scores); a difference refuses the evaluation (``score_domain_inconsistent``).

This module computes numbers; it accepts nothing. A result becomes a CV-E4 record only when the owner reviews it
(§5 step 6). Results from a synthetic detector or synthetic imagery are stamped ``engineering_only``.

The test split is guarded: it is evaluated only against a freeze record that pins the dataset, the model, the threshold
and the postprocess version, and only when the implemented postprocess already carries that threshold (§6).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Final

import numpy as np

from aether.cv import versions as V
from aether.cv.annotation import BoxQ, DatasetError, iou, is_ignored
from aether.cv.canonical import canonical_sha256, sha256_hex
from aether.cv.dataset import Dataset, Tile
from aether.cv.detector import Detector, run_detector
from aether.cv.match import Registration, register_pair
from aether.cv.postprocess import postprocess, surviving_candidates
from aether.cv.source import SourceImage, pixel_area_m2

FREEZE_VERSION: Final = "cv.eval_freeze.v2"
RESULT_VERSION: Final = "cv.eval_result.v2"
IOU_THR: Final = Fraction(1, 2)
TAU_GRID_Q: Final = tuple(range(500, 9501, 500))  # 0.05, 0.10, …, 0.95
# cv.eval.v2 §5.0 A: the evaluation score domain. Equal to the lowest selectable τ_det and to the lowest τ_floor §6
# allows, so no selectable operating point lies outside it. An untuned, versioned evaluation parameter.
EVAL_CANDIDATE_FLOOR_Q: Final = TAU_GRID_Q[0]
SELECTION_FLOOR_Q: Final = EVAL_CANDIDATE_FLOOR_Q  # kept name for the val selection path
BOOTSTRAP_RESAMPLES: Final = 1000
BOOTSTRAP_SEED: Final = 0

ScoredBox = tuple[int, BoxQ]  # (score_q, box)


@dataclass(frozen=True)
class TileOutcome:
    """Matched predictions of one tile: (score_q, is_true_positive), ignored ones removed."""

    block: str
    year: int
    scored: tuple[tuple[int, bool], ...]
    n_gt: int
    false_positives: tuple[ScoredBox, ...]


def match_tile(preds: Sequence[ScoredBox], gts: Sequence[BoxQ], ignored: Sequence[BoxQ]) -> list[tuple[ScoredBox, bool | None]]:
    """Greedy by score: the best still-unmatched building with IoU ≥ 0.5 is a TP. None = excluded (ignore box)."""
    free = list(range(len(gts)))
    out: list[tuple[ScoredBox, bool | None]] = []
    for p in sorted(preds, key=lambda p: (-p[0], p[1])):
        best = max(((iou(p[1], gts[g]), -g) for g in free), default=(Fraction(0), 0))
        if best[0] >= IOU_THR:
            free.remove(-best[1])
            out.append((p, True))
        elif any(iou(p[1], b) >= IOU_THR for b in ignored):
            out.append((p, None))
        else:
            out.append((p, False))
    return out


def centre_pixel(box: BoxQ, width: int, height: int) -> tuple[int, int]:
    """(row, col) of a box's centre pixel, exactly as ``cv.postprocess.v1`` step 6 computes it:
    ``(floor(cx_q / 100), floor(cy_q / 100))`` clamped to ``[0, W−1] × [0, H−1]``."""
    col = min(max((box[0] + box[2]) // (2 * V.COORD_Q), 0), width - 1)
    row = min(max((box[1] + box[3]) // (2 * V.COORD_Q), 0), height - 1)
    return row, col


def _truth(t: Tile, inspected: np.ndarray) -> tuple[list[BoxQ], list[BoxQ]]:
    """(scored buildings, ignore boxes) — CV-EVALUATION-PROTOCOL §5.2 (AOI edge).

    A labelled building is in scope exactly when the production postprocess could report a detection at its centre:
    its box-centre pixel (step 6 formula) is in the step-6 mask, ``inspected`` = inspectable (valid ∧ centre inside
    the AOI, ``cv.source.v1`` §5) ∧ inside a tile that ran (detector §5 skip rule). Otherwise it is treated like an
    ``ignore`` box: a detection matching it is neither a hit nor a false positive. Boxes are never clipped to the AOI.
    """
    gts: list[BoxQ] = []
    ign: list[BoxQ] = []
    h, w = inspected.shape
    for b in t.label.final:
        r, c = centre_pixel(b, w, h)
        out_of_scope = is_ignored(b, t.image.gsd_x, t.image.gsd_y) or not inspected[r, c]
        (ign if out_of_scope else gts).append(b)
    return gts, ign


def _outcome(t: Tile, preds: Sequence[ScoredBox], inspected: np.ndarray) -> TileOutcome:
    gts, ign = _truth(t, inspected)
    m = match_tile(preds, gts, ign)
    return TileOutcome(
        block=t.block.id,
        year=t.year,
        scored=tuple((p[0], tp) for p, tp in m if tp is not None),
        n_gt=len(gts),
        false_positives=tuple(p for p, tp in m if tp is False),
    )


# --- metrics ------------------------------------------------------------------------------------------------


def counts_at(tiles: Sequence[TileOutcome], tau_q: int) -> tuple[int, int, int]:
    """(TP, FP, FN) at ``score_q ≥ tau_q``. Greedy matching is prefix-stable, so filtering after matching is exact."""
    tp = sum(1 for t in tiles for s, ok in t.scored if s >= tau_q and ok)
    fp = sum(1 for t in tiles for s, ok in t.scored if s >= tau_q and not ok)
    return tp, fp, sum(t.n_gt for t in tiles) - tp


def precision(tiles: Sequence[TileOutcome], tau_q: int) -> float | None:
    tp, fp, _ = counts_at(tiles, tau_q)
    return None if tp + fp == 0 else tp / (tp + fp)


def recall(tiles: Sequence[TileOutcome], tau_q: int) -> float | None:
    tp, _, fn = counts_at(tiles, tau_q)
    return None if tp + fn == 0 else tp / (tp + fn)


def average_precision(tiles: Sequence[TileOutcome]) -> float | None:
    """AP@0.5, 101-point interpolated. Equal scores enter together, so the value has no ordering dependence.

    The curve covers exactly the scores present in ``tiles``. CV-E4 passes evaluation-domain outcomes (§5.0 A)."""
    n_gt = sum(t.n_gt for t in tiles)
    if n_gt == 0:
        return None
    by_score: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for t in tiles:
        for s, ok in t.scored:
            by_score[s][0 if ok else 1] += 1
    tp = fp = 0
    points: list[tuple[int, float]] = []
    for s in sorted(by_score, reverse=True):
        tp += by_score[s][0]
        fp += by_score[s][1]
        points.append((tp, tp / (tp + fp)))
    for i in range(len(points) - 2, -1, -1):
        points[i] = (points[i][0], max(points[i][1], points[i + 1][1]))
    total, k = 0.0, 0
    for i in range(101):
        while k < len(points) and points[k][0] * 100 < i * n_gt:
            k += 1
        total += points[k][1] if k < len(points) else 0.0
    return total / 101


def bootstrap(tiles: Sequence[TileOutcome], metric: Callable[[Sequence[TileOutcome]], float | None]) -> dict[str, Any]:
    """Point value and 95 % percentile interval over resampled 2 km blocks (1,000 resamples, seed 0)."""
    blocks: dict[str, list[TileOutcome]] = defaultdict(list)
    for t in tiles:
        blocks[t.block].append(t)
    ids = sorted(blocks)
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    values: list[float] = []
    for _ in range(BOOTSTRAP_RESAMPLES if ids else 0):
        v = metric([t for i in rng.integers(0, len(ids), len(ids)) for t in blocks[ids[int(i)]]])
        if v is not None:
            values.append(v)
    ci = [float(v) for v in np.percentile(values, [2.5, 97.5])] if values else None
    return {
        "value": metric(tiles),
        "ci95": ci,
        "blocks": len(ids),
        "resamples_defined": len(values),
        "resamples": BOOTSTRAP_RESAMPLES,
        "seed": BOOTSTRAP_SEED,
    }


def _metrics(operating: Sequence[TileOutcome], curve: Sequence[TileOutcome], tau_q: int) -> dict[str, Any]:
    """P/R at ``tau_q`` from the production outcomes (§5.0 C); AP@0.5 from the evaluation-domain outcomes (§5.0 A).

    Both lists hold the same tiles in the same order, so a block resample selects the same tiles for both."""
    if [(t.block, t.year, t.n_gt) for t in operating] != [(t.block, t.year, t.n_gt) for t in curve]:
        raise DatasetError("score_domain_inconsistent", "operating and curve outcomes describe different tiles")
    tp, fp, fn = counts_at(operating, tau_q)
    return {
        "tiles": len(operating),
        "buildings": sum(t.n_gt for t in operating),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": bootstrap(operating, lambda ts: precision(ts, tau_q)),
        "recall": bootstrap(operating, lambda ts: recall(ts, tau_q)),
        "ap_0.5": bootstrap(curve, average_precision),
    }


# --- §5 step 1: selection on val, then freeze ----------------------------------------------------------------


def select_threshold(detector: Detector, ds: Dataset) -> dict[str, Any]:
    """τ_det maximising F1 on ``val``; ties go to the higher value. Never reads ``test``."""
    tiles = []
    for t in ds.of("val"):
        inf = run_detector(detector, t.image.rgb, t.image.inspectable)
        kept, _, mask = surviving_candidates(t.image, inf, EVAL_CANDIDATE_FLOOR_Q)
        tiles.append(_outcome(t, [(c.score_q, c.box) for c in kept], mask))
    curve = []
    for tau in TAU_GRID_Q:
        tp, fp, fn = counts_at(tiles, tau)
        curve.append((Fraction(2 * tp, 2 * tp + fp + fn) if 2 * tp + fp + fn else Fraction(0), tau, tp, fp, fn))
    best = max(curve)
    if best[0] == 0:
        raise DatasetError("threshold_undefined", "no candidate threshold has a true positive on val")
    return {
        "split": "val",
        "rule": "max F1 at IoU 0.5 over {0.05, …, 0.95}; ties to the higher value",
        "tau_det_q": best[1],
        "tau_floor_q": max(EVAL_CANDIDATE_FLOOR_Q, best[1] - 2500),
        "eval_candidate_floor_q": EVAL_CANDIDATE_FLOOR_Q,
        "curve": [{"tau_q": t, "tp": tp, "fp": fp, "fn": fn, "f1": float(f)} for f, t, tp, fp, fn in curve],
    }


def freeze(detector: Detector, ds: Dataset, selection: Mapping[str, Any]) -> dict[str, Any]:
    """Pin everything the test evaluation may depend on (§5 step 1), before ``test`` is touched."""
    return {
        "freeze_version": FREEZE_VERSION,
        "eval_version": V.EVAL_VERSION,
        "dataset_version": ds.version,
        "model_sha256": detector.identity.model_sha256,
        "detector_identity_sha256": canonical_sha256(detector.identity.as_dict()),
        **_reproducibility(detector),
        "versions": dict(V.VERSIONS),
        "eval_candidate_floor_q": EVAL_CANDIDATE_FLOOR_Q,
        "postprocess_parameters": V.postprocess_parameters(),
        "tau_det_q": selection["tau_det_q"],
        "tau_floor_q": selection["tau_floor_q"],
        "selection_sha256": canonical_sha256(dict(selection)),
    }


def _reproducibility(detector: Detector) -> dict[str, Any]:
    """The identifiers a CV-E4 number depends on, stated explicitly (they are also inside the detector identity)."""
    ident = detector.identity
    m = dict(ident.manifest)
    return {
        "runtime": dict(ident.runtime),
        "preprocessing_version": m.get("preprocessing_version", V.PREPROCESS_ID),
        "decoder_version": m.get("decoder_version", "none (scripted detector, no decoding)"),  # ONNX manifests always state it
        "detector_contract": ident.detector_contract,
    }


def _check_freeze(detector: Detector, ds: Dataset, fr: Mapping[str, Any]) -> None:
    expected = freeze(detector, ds, {"tau_det_q": fr.get("tau_det_q"), "tau_floor_q": fr.get("tau_floor_q")})
    for k in expected:
        if k != "selection_sha256" and fr.get(k) != expected[k]:
            raise DatasetError("freeze_mismatch", f"{k} differs from the freeze record; the test split stays closed")
    if (fr["tau_det_q"], fr["tau_floor_q"]) != (V.TAU_DET_Q, V.TAU_FLOOR_Q):
        msg = "the selected thresholds need a new cv.postprocess version before the test split is evaluated (cv.eval.v2 §6)"
        raise DatasetError("threshold_not_implemented", msg)


# --- §5 step 2: test ----------------------------------------------------------------------------------------


def _hard_negative(tiles: Sequence[tuple[Tile, TileOutcome, float]], tau_q: int) -> dict[str, Any]:
    by_cat: dict[str, int] = defaultdict(int)
    area = sum(a for _, _, a in tiles)
    for t, o, _ in tiles:
        for score, b in o.false_positives:
            if score < tau_q:
                continue
            cx2, cy2 = b[0] + b[2], b[1] + b[3]
            cats = {c for c, r in t.label.confusers if 2 * r[0] <= cx2 <= 2 * r[2] and 2 * r[1] <= cy2 <= 2 * r[3]}
            by_cat["+".join(sorted(cats)) or "uncategorised"] += 1
    n = sum(by_cat.values())
    return {
        "tiles": len(tiles),
        "inspected_km2": area / 1e6,
        "false_positives": n,
        "false_positives_per_km2": n / (area / 1e6) if area else None,
        "by_confuser": dict(sorted(by_cat.items())),
    }


def evaluate_test(detector: Detector, ds: Dataset, frozen: Mapping[str, Any]) -> dict[str, Any]:
    """Test metrics with the exact production postprocess at the frozen threshold."""
    _check_freeze(detector, ds, frozen)
    outcomes: dict[str, list[tuple[Tile, TileOutcome, float]]] = {}
    curves: dict[str, list[TileOutcome]] = {}
    detections: list[str] = []
    for split in ("test", "test_hard_negative"):
        rows, curve = [], []
        for t in ds.of(split):
            inf = run_detector(detector, t.image.rgb, t.image.inspectable)
            run = postprocess(t.image, inf)
            cands, _, mask = surviving_candidates(t.image, inf, EVAL_CANDIDATE_FLOOR_Q)
            if not np.array_equal(mask, run.inspected):
                raise DatasetError("score_domain_inconsistent", "evaluation and production inspected masks differ")
            detections.append(run.detections_sha256)
            preds = [(d.score_q, (d.xmin_q, d.ymin_q, d.xmax_q, d.ymax_q)) for d in run.detections]
            check_score_domain(preds, [(c.score_q, c.box) for c in cands])
            rows.append((t, _outcome(t, preds, run.inspected), float(run.inspected.sum()) * pixel_area_m2(t.image)))
            curve.append(_outcome(t, [(c.score_q, c.box) for c in cands], run.inspected))
        outcomes[split], curves[split] = rows, curve
    test = [o for _, o, _ in outcomes["test"]]
    held_idx = [i for i, o in enumerate(test) if o.year in ds.held_out_years]
    held = ds.held_out_years
    synthetic = detector.identity.synthetic or ds.synthetic
    return {
        "result_version": RESULT_VERSION,
        "status": "engineering_only" if synthetic else "cv_e4_measurement_pending_owner_review",
        "class": "building",
        "iou": str(IOU_THR),
        "tau_det_q": frozen["tau_det_q"],
        "score_domain": {
            "precision_recall": "production postprocess (steps 0-9) at the frozen tau_det",
            "ap_0.5": "postprocess steps 0-7 with the evaluation candidate floor in place of tau_floor",
            "eval_candidate_floor_q": EVAL_CANDIDATE_FLOOR_Q,
            "production_tau_floor_q": V.TAU_FLOOR_Q,
        },
        "freeze_sha256": canonical_sha256(dict(frozen)),
        "dataset_version": ds.version,
        "split_counts": dict(ds.manifest["split_counts"]),
        "annotator_agreement": dict(ds.manifest["annotator_agreement"]),
        "detector": detector.identity.as_dict(),
        **_reproducibility(detector),
        "eval_version": V.EVAL_VERSION,
        "versions": dict(V.VERSIONS),
        "detections_sha256": sha256_hex("".join(detections).encode("ascii")),
        "test": _metrics(test, curves["test"], V.TAU_DET_Q),
        "test_held_out_years": {
            "years": list(held),
            **_metrics([test[i] for i in held_idx], [curves["test"][i] for i in held_idx], V.TAU_DET_Q),
        },
        "test_hard_negative": _hard_negative(outcomes["test_hard_negative"], V.TAU_DET_Q),
    }


def check_score_domain(production: Sequence[ScoredBox], candidates: Sequence[ScoredBox]) -> None:
    """§5.0: the production detections must be exactly the evaluation candidates scoring at least the production
    ``τ_floor``. Suppression is greedy by descending score and the cap refuses rather than truncates, so this holds by
    construction; checking it on every tile makes a violation loud instead of a silently different curve."""
    above = sorted(c for c in candidates if c[0] >= V.TAU_FLOOR_Q)
    if sorted(production) != above:
        raise DatasetError("score_domain_inconsistent", "production detections differ from the evaluation candidates")


# --- §5 step 3: registration gate ----------------------------------------------------------------------------


@dataclass(frozen=True)
class RegistrationCase:
    pair_id: str
    imposed_m: float
    truth_m: tuple[float, float]  # true displacement of B content relative to A, map metres (x east, y north)
    strata: tuple[tuple[str, str], ...]
    registration: Registration

    @property
    def error_m(self) -> float | None:
        d = self.registration.displacement_m
        return None if d is None else math.hypot(d[0] - self.truth_m[0], d[1] - self.truth_m[1])


def impose_offset(b: SourceImage, rows: int, cols: int) -> tuple[SourceImage, tuple[float, float]]:
    """B with its content moved by whole pixels under an unchanged georeference, and the displacement added (m)."""
    if rows < 0 or cols < 0:
        raise ValueError("offsets are non-negative pixels")
    rgb = np.ascontiguousarray(b.rgb[:, rows:, cols:])
    moved = replace(b, rgb=rgb, inspectable=b.inspectable[rows:, cols:], window_sha256=sha256_hex(rgb.tobytes(order="C")))
    return moved, (-cols * b.gsd_x, rows * b.gsd_y)


def registration_cases(
    pair_id: str,
    a: SourceImage,
    b: SourceImage,
    truth_m: tuple[float, float],
    strata: Mapping[str, str],
    offsets_m: Sequence[float] = (0, 1, 2, 4, 8),
) -> list[RegistrationCase]:
    """One aligned pair with surveyed or digitised truth, evaluated as is and with known imposed offsets (east-west)."""
    out = []
    for off in offsets_m:
        moved, (dx, dy) = impose_offset(b, 0, round(off / b.gsd_x))
        truth = (truth_m[0] + dx, truth_m[1] + dy)
        out.append(RegistrationCase(pair_id, float(off), truth, tuple(sorted(strata.items())), register_pair(a, moved)))
    return out


def residual_mm2(case: RegistrationCase) -> int | None:
    """Squared distance between D_est and D_true in integer mm² (None without an estimate).

    Both vectors are quantised to whole millimetres with ``round`` exactly as cv.match.v2 quantises the registered
    translation (``-round(D_m · 1000)``), so the tolerance test below is the integer test cv.match.v2 §4 uses for
    centroid distance (``d² ≤ d_registered_mm²``). No float distance enters a decision."""
    d = case.registration.displacement_m
    if d is None:
        return None
    ex = round(d[0] * 1000) - round(case.truth_m[0] * 1000)
    ey = round(d[1] * 1000) - round(case.truth_m[1] * 1000)
    return ex * ex + ey * ey


def _rate(n: int, d: int) -> float | None:
    return None if d == 0 else n / d


def registration_summary(cases: Sequence[RegistrationCase]) -> dict[str, Any]:
    """CV-E4 registration-gate evaluation (CV-EVALUATION-PROTOCOL §5.3, frozen 2026-12-12). ``cv.register.v2`` and
    ``cv.match.v2`` are never changed here; ``e`` is ``residual_mm2`` and ``d`` is ``d_registered_m`` in mm.

    - False pass: status ``registered`` and ``e ≥ d²``. Rate = false passes / ``registered`` cases.
    - Correctly aligned: an estimate exists and ``e ≤ d²`` (the cv.match.v2 tolerance, boundary included).
    - False abort: correctly aligned and status ``failed`` or ``unassessable``. Rate = false aborts / correctly
      aligned cases.
    - A rate with a zero denominator is ``None``, never 0. Counts are always reported. Cases without an estimate
      (early ``unassessable``) are counted in ``no_estimate_n`` and fall in neither denominator.
    """
    lim2 = V.D_REGISTERED_MM * V.D_REGISTERED_MM

    def one(cs: Sequence[RegistrationCase]) -> dict[str, Any]:
        e = [residual_mm2(c) for c in cs]
        registered = [i for i, c in enumerate(cs) if c.registration.status == "registered"]
        if any(e[i] is None for i in registered):
            raise DatasetError("registration_malformed", "a registered result has no displacement estimate")
        false_pass = [i for i in registered if e[i] >= lim2]  # type: ignore[operator]
        aligned = [i for i, v in enumerate(e) if v is not None and v <= lim2]
        false_abort = [i for i in aligned if cs[i].registration.status in ("failed", "unassessable")]
        reasons: dict[str, int] = defaultdict(int)
        for c in cs:
            reasons[c.registration.reason or "registered"] += 1
        return {
            "cases": len(cs),
            "registered_n": len(registered),
            "no_estimate_n": sum(v is None for v in e),
            "false_pass_n": len(false_pass),
            "false_pass_denominator_n": len(registered),
            "false_pass_rate": _rate(len(false_pass), len(registered)),
            "false_abort_n": len(false_abort),
            "false_abort_denominator_n": len(aligned),
            "false_abort_rate": _rate(len(false_abort), len(aligned)),
            "reasons": dict(sorted(reasons.items())),
        }

    agreement: dict[str, list[float]] = defaultdict(list)
    strata: dict[str, list[RegistrationCase]] = defaultdict(list)
    for c in cases:
        if c.registration.agreement is not None and c.registration.agreement.r is not None:
            agreement[f"{c.imposed_m:g}"].append(c.registration.agreement.r)
        for k, v in c.strata:
            strata[f"{k}={v}"].append(c)
    return {
        "contract": V.REGISTER_VERSION,
        "definitions": {
            "false_pass": "registered and |D_est - D_true| >= d_registered_m; rate over registered cases",
            "false_abort": "failed or unassessable and |D_est - D_true| <= d_registered_m; rate over those within it",
            "distance": "integer mm, round() per component as cv.match.v2",
            "d_registered_mm": V.D_REGISTERED_MM,
        },
        "all": one(cases),
        "by_stratum": {k: one(v) for k, v in sorted(strata.items())},
        "agreement_r_by_imposed_offset_m": {k: sorted(v) for k, v in sorted(agreement.items(), key=lambda kv: float(kv[0]))},
    }
