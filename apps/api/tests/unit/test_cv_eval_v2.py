"""``cv.eval.v2`` §5.0–§5.1: score domains A–D and the COCO baseline (synthetic data and a scripted test double only).

Nothing here is a CV-E4 result. Every number is arithmetic on hand-built synthetic tiles.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from aether.cv import dataset as D
from aether.cv import evaluate as E
from aether.cv import versions as V
from aether.cv.annotation import DatasetError
from tests import cv_stage_e_fixture as F

FAR = [20000, 20000, 23000, 23000]
HIT = [(0.9, F.BOXES[0]), (0.8, F.BOXES[1]), (0.7, F.SMALL)]


def _world(tmp: Path, test_b: list[tuple[float, Any]]) -> tuple[D.Dataset, F.ScriptedDetector]:
    """PLAN order: train, train, val, test (2022), test (2020), test_hard_negative."""
    ims = F.build_root(tmp)
    val = [(0.9, F.BOXES[0]), (0.52, F.BOXES[1]), (0.48, FAR)]
    hn = [(0.9, [4000, 4000, 7000, 7000]), (0.8, FAR)]
    scripts: list[Any] = [HIT, HIT, val, HIT, test_b, hn]
    return D.build_manifest(tmp), F.ScriptedDetector(list(zip(ims, scripts, strict=True)))


def _run(tmp: Path, test_b: list[tuple[float, Any]]) -> dict[str, Any]:
    ds, det = _world(tmp, test_b)
    return E.evaluate_test(det, ds, E.freeze(det, ds, E.select_threshold(det, ds)))


def test_the_eval_contract_is_v2() -> None:
    assert V.EVAL_VERSION == "cv.eval.v2" and V.VERSIONS["eval"] == "cv.eval.v2"
    assert (E.FREEZE_VERSION, E.RESULT_VERSION) == ("cv.eval_freeze.v2", "cv.eval_result.v2")


def test_the_four_thresholds_are_distinct_and_ordered() -> None:
    # A ≤ lowest selectable B, and A ≤ any production τ_floor that §6 allows (max(0.05, τ_det − 0.25))
    assert E.EVAL_CANDIDATE_FLOOR_Q == min(E.TAU_GRID_Q) == 500
    assert all(max(500, t - 2500) >= E.EVAL_CANDIDATE_FLOOR_Q for t in E.TAU_GRID_Q)
    assert E.EVAL_CANDIDATE_FLOOR_Q < V.TAU_FLOOR_Q < V.TAU_DET_Q  # D (implemented, untuned) is not A


def test_ap_uses_candidates_below_the_production_floor_but_p_r_do_not(tmp_path: Path) -> None:
    # Test tile 2 holds building B1 found only at score 0.10: above τ_eval (0.05), below the production τ_floor (0.25).
    base = [(0.9, F.BOXES[0]), (0.6, FAR)]
    without = _run(tmp_path / "a", base)
    low = _run(tmp_path / "b", [*base, (0.10, F.BOXES[1])])
    for r in (without, low):  # production P/R at the frozen τ_det are identical
        t = r["test"]
        assert (t["true_positives"], t["false_positives"], t["false_negatives"]) == (3, 1, 1)
        assert t["precision"]["value"] == 0.75 and t["recall"]["value"] == 0.75
    # AP@0.5 over the evaluation domain sees the low-score hit. By hand, 4 buildings:
    # without: TP TP TP FP → precision 1 up to recall 0.75 (76 of 101 points)
    # with:    TP TP TP FP TP → interpolated precision 0.8 for recall 0.76–1.00 (25 points)
    assert without["test"]["ap_0.5"]["value"] == pytest.approx(76 / 101)
    assert low["test"]["ap_0.5"]["value"] == pytest.approx((76 + 25 * 0.8) / 101)


def test_scores_below_the_evaluation_floor_are_outside_every_curve(tmp_path: Path) -> None:
    base = [(0.9, F.BOXES[0]), (0.6, FAR)]
    r = _run(tmp_path, [*base, (0.04, F.BOXES[1])])
    assert r["test"]["ap_0.5"]["value"] == pytest.approx(76 / 101)


def test_the_result_states_its_score_domain_and_reproducibility_inputs(tmp_path: Path) -> None:
    ds, det = _world(tmp_path, [(0.9, F.BOXES[0]), (0.6, FAR)])
    fr = E.freeze(det, ds, E.select_threshold(det, ds))
    r = E.evaluate_test(det, ds, fr)
    assert r == E.evaluate_test(det, ds, fr) and json.loads(json.dumps(r)) == r
    assert r["status"] == "engineering_only" and r["result_version"] == "cv.eval_result.v2"
    assert r["score_domain"]["eval_candidate_floor_q"] == 500 and r["score_domain"]["production_tau_floor_q"] == V.TAU_FLOOR_Q
    assert "tau_det" in r["score_domain"]["precision_recall"] and "steps 0-7" in r["score_domain"]["ap_0.5"]
    for k in ("dataset_version", "detector", "runtime", "preprocessing_version", "decoder_version", "detector_contract"):
        assert k in r, k
    assert r["eval_version"] == "cv.eval.v2" and r["versions"]["detector"] == "cv.detector.v2"
    assert fr["eval_version"] == "cv.eval.v2" and fr["eval_candidate_floor_q"] == 500
    assert fr["preprocessing_version"] == V.PREPROCESS_ID and fr["detector_contract"] == "cv.detector.v2"


def test_a_freeze_from_a_different_eval_floor_keeps_the_test_split_closed(tmp_path: Path, monkeypatch: Any) -> None:
    ds, det = _world(tmp_path, [(0.9, F.BOXES[0]), (0.6, FAR)])
    fr = E.freeze(det, ds, E.select_threshold(det, ds))
    monkeypatch.setattr(E, "run_detector", lambda *a: pytest.fail("inference ran on a closed split"))
    for k, v in (("eval_candidate_floor_q", 2500), ("eval_version", "cv.eval.v1"), ("decoder_version", "x")):
        with pytest.raises(DatasetError) as e:
            E.evaluate_test(det, ds, fr | {k: v})
        assert e.value.code == "freeze_mismatch", k


def test_selection_reads_val_only(tmp_path: Path, monkeypatch: Any) -> None:
    ds, det = _world(tmp_path, [(0.9, F.BOXES[0])])
    real = D.Dataset.of
    monkeypatch.setattr(D.Dataset, "of", lambda s, k: real(s, k) if k == "val" else pytest.fail(f"read split {k}"))
    sel = E.select_threshold(det, ds)
    assert sel["split"] == "val" and sel["eval_candidate_floor_q"] == 500


def test_score_domain_identity_is_checked() -> None:
    prod = [(5000, (0, 0, 10, 10)), (2600, (20, 20, 30, 30))]
    E.check_score_domain(prod, [*prod, (600, (40, 40, 50, 50))])  # extra candidates below τ_floor are fine
    for cands in ([prod[0]], [*prod, (2500, (40, 40, 50, 50))], [(5000, (0, 0, 10, 11)), prod[1]]):
        with pytest.raises(DatasetError) as e:
            E.check_score_domain(prod, cands)
        assert e.value.code == "score_domain_inconsistent"


def test_the_coco_baseline_is_not_applicable_and_has_no_number() -> None:
    doc = (Path(__file__).resolve().parents[4] / "docs/cv/CV-EVALUATION-PROTOCOL.md").read_text()
    row = next(line for line in doc.splitlines() if line.startswith("| COCO-pretrained RF-DETR Small, zero-shot"))
    assert "**NOT APPLICABLE**" in row and "no `building` class" in row
    assert not any(ch.isdigit() for ch in row.split("|")[2])  # the status cell carries no score


# --- §5.2 AOI edge: ground truth is scoped by exactly the postprocess step-6 rule -----------------------------


def test_ground_truth_scope_equals_the_postprocess_reportable_set() -> None:
    """A grid of 10 px boxes over the whole world window, many crossing the AOI boundary or the window margin.

    Every box the production postprocess keeps (steps 0–7) is exactly a box whose step-6 centre pixel lies in the
    step-6 mask; ground-truth scoping uses the same formula and mask, so a labelled building counts iff production
    could have reported it. Boxes are not clipped to the AOI either way."""
    from types import SimpleNamespace

    from aether.cv.detector import FakeDetector, run_detector
    from aether.cv.postprocess import surviving_candidates
    from aether.cv.source import admit_source
    from tests import cv_world as W

    aoi = W.aoi_record(half=110.0)  # AOI smaller than the image, so the window has a margin outside it
    im = admit_source(W.candidate("a"), aoi["geometry"])
    boxes = [(x, y, x + 10, y + 10) for y in range(0, im.height - 10, 13) for x in range(0, im.width - 10, 13)]
    det = FakeDetector(((W.ITEM_A, tuple(W.sb(*b, 0.9) for b in boxes)),), W.CLASS_MAP).for_item(W.ITEM_A)
    kept, drops, mask = surviving_candidates(im, run_detector(det, im.rgb, im.inspectable), E.EVAL_CANDIDATE_FLOOR_Q)
    q = [tuple(v * V.COORD_Q for v in b) for b in boxes]
    reportable = {b for b in q if mask[E.centre_pixel(b, im.width, im.height)]}
    assert drops["not_inspectable"] > 0 and reportable and len(reportable) < len(q)  # the edge is exercised
    assert {c.box for c in kept} == reportable
    tile = SimpleNamespace(label=SimpleNamespace(final=tuple(q)), image=SimpleNamespace(gsd_x=im.gsd_x, gsd_y=im.gsd_y))
    gts, ign = E._truth(tile, mask)  # type: ignore[arg-type]
    assert set(gts) == reportable and set(ign) == set(q) - reportable
    # some in-scope boxes straddle the AOI boundary (a corner pixel outside it): they stay whole and in scope
    straddling = [
        b for b in reportable if not all(im.inspectable[y // 100, x // 100] for x in (b[0], b[2] - 1) for y in (b[1], b[3] - 1))
    ]
    assert straddling
    # pixels the step-6 mask excludes (e.g. a skipped tile) take the building out of scope even if inspectable
    hole = mask.copy()
    r, c = E.centre_pixel(next(iter(reportable)), im.width, im.height)
    hole[r, c] = False
    assert im.inspectable[r, c] and next(iter(reportable)) in E._truth(tile, hole)[1]  # type: ignore[arg-type]
