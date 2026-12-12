"""Stage E: annotation files, dataset admission and leakage, CV-E4 arithmetic, offline training inputs (synthetic only)."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from aether.cv import dataset as D
from aether.cv import evaluate as E
from aether.cv import versions as V
from aether.cv.annotation import DatasetError, agreement, parse_label
from aether.cv.detector import FakeDetector, run_detector
from aether.cv.postprocess import postprocess, surviving_candidates
from aether.cv.source import admit_source
from tests import cv_stage_e_fixture as F
from tests import cv_world as W

REPO = Path(__file__).resolve().parents[4]


def _code(fn: Any, *a: Any, **kw: Any) -> str:
    with pytest.raises(DatasetError) as e:
        fn(*a, **kw)
    return e.value.code


def _load(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem + "_under_test", path)
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# --- annotation ---------------------------------------------------------------------------------------------

IM = F.image(0, 0, 2020, seed=1)


def _parse(d: dict[str, Any]) -> Any:
    return parse_label(
        json.dumps(d).encode(), width=IM.width, height=IM.height, window_sha256=IM.window_sha256, item_id=IM.item_id
    )


def test_final_boxes_are_the_reviewers_plus_adjudicated_keeps() -> None:
    d = F.label(IM)
    moved = [8100, 8000, 12100, 11000]
    extra, missed = [20000, 20000, 22000, 22000], [1000, 1000, 3000, 3000]
    d["first_pass"]["objects"] = [F.obj(F.BOXES[0]), F.obj(extra)]
    d["review"]["objects"] = [F.obj(moved), F.obj(missed)]
    d["adjudication"] = _adj(
        {"pass": "first_pass", "index": 1, "decision": "drop", "category": "occluded_or_shadowed", "reason": "shadow"},
        {"pass": "review", "index": 1, "decision": "keep", "category": "missed_by_one_annotator", "reason": "roof visible"},
    )
    lab = _parse(d)
    assert lab.final == (tuple(missed), tuple(moved)) and lab.agreed == 1
    # both original passes are preserved untouched; the adjudication is recorded with who, when and why
    assert lab.first == (tuple(F.BOXES[0]), tuple(extra)) and lab.review == (tuple(moved), tuple(missed))
    assert (lab.adjudicator, lab.adjudicated_at) == ("ann-03", "2026-01-03T10:00:00Z")
    assert lab.decisions == (
        ("first_pass", 1, "drop", "occluded_or_shadowed"),
        ("review", 1, "keep", "missed_by_one_annotator"),
    )
    assert (lab.first_completed_at, lab.review_completed_at) == ("2026-01-01T09:40:00Z", "2026-01-02T13:30:00Z")
    assert agreement([lab])["f1"] == pytest.approx(2 / 4)
    assert agreement([])["f1"] is None  # undefined, never 0 or 1


def _adj(*decisions: dict[str, Any], by: str = "ann-03", at: str = "2026-01-03T10:00:00Z") -> dict[str, Any]:
    return {"adjudicator": by, "decided_at": at, "decisions": list(decisions)}


def _set(path: str, value: Any) -> Any:
    def f(d: dict[str, Any]) -> None:
        *head, last = path.split(".")
        for k in head:
            d = d[k]
        d[last] = value

    return f


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (_set("method", "model_assisted"), "label_not_manual"),
        (_set("annotation_version", "cv.annotation.v0"), "label_malformed"),
        (_set("annotation_version", "cv.annotation.v1"), "annotation_version_retired"),
        (_set("item_id", "synthetic:other"), "label_image_mismatch"),
        (_set("review.annotator", "ann-01"), "reviewer_not_independent"),
        (_set("review.annotator", "Jane Doe"), "annotator_invalid"),
        (_set("review.completed_at", "2026-01-02T13:59:00+01:00"), "annotation_time_invalid"),  # before it started
        (_set("review.started_at", "soon"), "annotation_time_invalid"),
        (_set("review.started_at", "2026-01-02T14:00:00"), "annotation_time_invalid"),  # no UTC offset
        (_set("first_pass.date", "2026-01-01"), "label_malformed"),  # the v1 field is not accepted
        (_set("review.objects", []), "adjudication_incomplete"),
        (_set("review.objects", [F.obj([0, 0, float("nan"), 10])]), "box_malformed"),
        (_set("review.objects", [F.obj([5, 5, 5, 10])]), "box_degenerate"),
        (_set("review.objects", [F.obj([-1, 0, 500, 500])]), "box_out_of_bounds"),
        (_set("review.objects", [F.obj(F.BOXES[0]), F.obj(F.BOXES[0])]), "annotation_duplicate"),
        (_set("review.objects", [{"class": "vehicle", "box_q": [0, 0, 9, 9]}]), "class_invalid"),
        (_set("review.objects", [{"class": "solar_array", "box_q": [0, 0, 9, 9]}]), "class_invalid"),
        (_set("review.objects", [{"class": "confuser", "category": "truck", "box_q": [0, 0, 9, 9]}]), "class_invalid"),
        (_set("review.objects", [F.obj([i, i, i + 1, i + 1]) for i in range(5001)]), "annotation_count_invalid"),
        (
            _set("adjudication", _adj({"pass": "review", "index": 0, "decision": "keep", "category": "other", "reason": "x"})),
            "adjudication_invalid",
        ),
        (_set("adjudication", []), "label_malformed"),
    ],
)
def test_bad_labels_are_refused_not_repaired(change: Any, code: str) -> None:
    d = F.label(IM)
    change(d)
    assert _code(_parse, d) == code


def test_undecided_adjudication_is_refused() -> None:
    d = F.label(IM)
    d["review"]["objects"].pop()
    ok = {"pass": "first_pass", "index": 2, "decision": "keep", "category": "box_extent", "reason": "small shed, visible roof"}
    assert _parse(d | {"adjudication": _adj(ok)}).adjudicator == "ann-03"
    for bad in (
        _adj(ok | {"decision": "UNDECIDED"}),
        _adj(ok | {"category": "UNDECIDED"}),
        _adj(ok | {"category": "looks_fine"}),
        _adj(ok | {"reason": " "}),
        _adj(ok, by="UNASSIGNED"),
        _adj(ok, at="UNDECIDED"),
        {"adjudicator": "ann-03", "decided_at": "2026-01-03T10:00:00Z", "decisions": []},
    ):
        assert _code(_parse, d | {"adjudication": bad}) in {
            "adjudication_invalid",
            "annotator_invalid",
            "annotation_time_invalid",
        }
    assert _code(_parse, d | {"adjudication": None}) == "adjudication_incomplete"
    # decided before both passes were complete
    assert _code(_parse, d | {"adjudication": _adj(ok, at="2026-01-02T13:00:00Z")}) == "annotation_time_invalid"


@pytest.mark.parametrize("who", ["ann-01", "ann-02"])
def test_the_adjudicator_must_be_a_third_person(who: str) -> None:
    d = F.label(IM)
    d["review"]["objects"].pop()
    ok = {"pass": "first_pass", "index": 2, "decision": "keep", "category": "box_extent", "reason": "visible roof"}
    assert _code(_parse, d | {"adjudication": _adj(ok, by=who)}) == "adjudicator_not_independent"


# --- dataset ------------------------------------------------------------------------------------------------


@pytest.fixture
def root(tmp_path: Path) -> Path:
    F.build_root(tmp_path)
    return tmp_path


def _errors(root: Path) -> set[str]:
    return {e["code"] for e in D.inspect(root)[1]["errors"]}


def test_manifest_is_reproducible_and_independent_of_listing_order(root: Path) -> None:
    ds = D.build_manifest(root)
    tiles = json.loads((root / "tiles.json").read_bytes())
    (root / "tiles.json").write_text(json.dumps(tiles[::-1]))
    assert D.build_manifest(root).version == ds.version
    m = ds.manifest
    assert m["class_vocabulary"] == ["building"] and m["licence_admission"] is None and ds.synthetic
    assert m["split_counts"] == {"train": 2, "val": 1, "test": 2, "test_hard_negative": 1}
    assert {r["buildings_ignored"] for r in m["tiles"]} == {1} and ds.held_out_years == (2022,)
    assert all(len(r["label_sha256"]) == 64 and r["annotator"] != r["reviewer"] for r in m["tiles"])


def test_manifest_rows_carry_geometry_and_annotation_provenance(root: Path) -> None:
    m = D.build_manifest(root).manifest
    assert m["manifest_version"] == "cv.dataset_manifest.v2" and m["licence_admission_sha256"] is None  # synthetic
    for r in m["tiles"]:
        assert r["annotation_version"] == "cv.annotation.v2" and len(r["gsd_m"]) == 2
        minx, miny, maxx, maxy = r["window_bounds"]
        assert maxx - minx == pytest.approx(r["width"] * r["gsd_m"][0]) and maxy - miny == pytest.approx(
            r["height"] * r["gsd_m"][1]
        )
        assert r["first_pass_completed_at"].endswith("Z") and r["review_completed_at"].endswith("Z")
        for k in ("source", "item_id", "acquisition", "crs_epsg", "transform", "window_sha256", "label_sha256"):
            assert r[k], k
        assert (r["adjudicator"], r["disagreements"]) == (None, 0)  # the fixture passes agree


def test_audit_describes_the_dataset_without_changing_it(root: Path) -> None:
    ds = D.build_manifest(root)
    a = D.dataset_audit(ds)
    assert a == D.dataset_audit(D.build_manifest(root)) and json.loads(json.dumps(a)) == a
    assert a["dataset_version"] == ds.version and a["synthetic"] is True
    assert a["total"]["windows"] == 6 and {s: v["windows"] for s, v in a["by_split"].items()} == {
        "train": 2,
        "val": 1,
        "test": 2,
        "test_hard_negative": 1,
    }
    assert a["total"]["buildings"] == 18 and a["total"]["buildings_ignored_lt_4m"] == 6
    assert a["confusers_by_category"] == {"parking_lot": 1} and a["held_out_years"] == [2022]
    assert a["annotators"] == ["ann-01", "ann-02"] and a["adjudicators"] == []
    assert a["cv_e4_structural"] == {"ready": True, "reasons": []}
    assert "owner" in a["size_adequacy"]


def test_audit_reports_structural_gaps(tmp_path: Path) -> None:
    ims = F.build_root(tmp_path)
    val = ims[[p[0] for p in F.PLAN].index("val")]
    F.write_label(tmp_path, F.label(val, boxes=()))  # a val split without any building: recall is undefined
    reasons = D.dataset_audit(D.build_manifest(tmp_path))["cv_e4_structural"]
    assert reasons == {"ready": False, "reasons": ["split val has no building, so recall is undefined"]}


def test_changing_a_label_changes_the_dataset_version(root: Path) -> None:
    before = D.build_manifest(root).version
    p = next((root / "labels").glob("*.json"))
    d = json.loads(p.read_text())
    d["review"]["objects"][0]["box_q"][0] += 1
    p.write_text(json.dumps(d))
    assert D.build_manifest(root).version != before


def _edit_tiles(root: Path, fn: Any) -> None:
    t = json.loads((root / "tiles.json").read_bytes())
    fn(t)
    (root / "tiles.json").write_text(json.dumps(t))


def _first(root: Path, kind: str, ext: str) -> Path:
    return root / kind / f"{json.loads((root / 'tiles.json').read_bytes())[0]['window_sha256']}.{ext}"


def test_every_dataset_defect_is_reported_and_blocks_the_manifest(root: Path) -> None:
    assert _errors(root) == set()
    img, lab = _first(root, "images", "npy"), _first(root, "labels", "json")
    raw, text = img.read_bytes(), lab.read_text()

    img.unlink()
    assert "image_missing" in _errors(root)
    assert _code(D.build_manifest, root) == "dataset_rejected"
    img.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    assert "image_corrupt" in _errors(root)
    img.write_bytes(raw[:200])
    assert "image_corrupt" in _errors(root)
    img.write_bytes(raw)
    lab.unlink()
    assert "label_missing" in _errors(root)
    lab.write_text("{")
    assert "label_malformed" in _errors(root)
    lab.write_text(text)
    (root / "labels" / ("0" * 64 + ".json")).write_text(text)
    assert _errors(root) == {"image_missing"}


def test_duplicate_overlapping_and_unsafe_records_are_refused(root: Path) -> None:
    im = F.image(0, 0, 2020, seed=100)
    assert _code(D.store_tile, root, im, F.aoi(0, 0), "train") == "window_duplicate"
    _edit_tiles(root, lambda t: t.append(copy.deepcopy(t[0])))
    assert "window_duplicate" in _errors(root)
    _edit_tiles(root, lambda t: t[-1].update(window_sha256="../../etc/passwd"))
    assert _code(D.inspect, root) == "tiles_malformed"


@pytest.mark.parametrize(
    ("plan", "code"),
    [
        ([("train", 0, 0, 2020), ("val", 0, 0, 2020)], "split_leakage"),
        ([("train", 0, 0, 2020), ("test", 1, 1, 2022)], "geographic_leakage"),
        ([("val", 0, 0, 2020), ("test_hard_negative", 1, 0, 2022)], "geographic_leakage"),
        ([("train", 0, 0, 2020), ("test", 3, 0, 2020)], "temporal_leakage"),
        ([("train", 0, 0, 2020)], "split_empty"),
    ],
)
def test_leakage_is_detected(plan: list[Any], code: str) -> None:
    rows = [(str(i), s, D.Block(32610, e, n), y) for i, (s, e, n, y) in enumerate(plan)]
    assert code in {c for c, _ in D.split_errors(rows)}


def test_separation_across_utm_zones_uses_ground_distance() -> None:
    from pyproj import Transformer

    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32610", always_xy=True).transform(-120.0, 38.0)
    u, v = Transformer.from_crs("EPSG:4326", "EPSG:32611", always_xy=True).transform(-120.0, 38.0)
    a = D.Block(32610, int(x // 2000), int(y // 2000))
    assert not D.separated(a, D.Block(32611, int(u // 2000), int(v // 2000)))
    assert D.separated(a, D.Block(32611, int(u // 2000) + 5, int(v // 2000)))


def test_a_tile_must_lie_inside_one_block() -> None:
    im = F.image(2, 3, 2020, seed=1)
    assert D.block_of(im) == D.Block(F.EPSG, F.E0 + 2, F.N0 + 3)
    # the cv_world AOI is centred exactly on the block corner (609 000, 4 266 000) ± 150 m northward
    assert _code(D.block_of, admit_source(W.candidate("a"), W.aoi_record()["geometry"])) == "tile_straddles_blocks"


def test_split_proposal_is_deterministic_and_separated() -> None:
    blocks = [D.Block(32610, e, n) for e in range(12) for n in range(12)]
    p = D.propose_splits(blocks, salt="s", test_fraction=0.05, val_fraction=0.2)
    assert p == D.propose_splits(blocks[::-1], salt="s", test_fraction=0.05, val_fraction=0.2)
    assert p != D.propose_splits(blocks, salt="t", test_fraction=0.05, val_fraction=0.2)
    by = {b.id: b for b in blocks}
    test = [by[k] for k, s in p.items() if s == "test"]
    seen = [by[k] for k, s in p.items() if s in ("train", "val")]
    assert test and seen and all(D.separated(a, b) for a in test for b in seen)


def test_the_dataset_cannot_live_inside_a_repository() -> None:
    assert _code(D.require_outside_git, REPO / "apps") == "dataset_inside_repository"


# --- S-L1 ---------------------------------------------------------------------------------------------------

ADMISSION = {
    "condition": "S-L1",
    "decision": "accepted",
    "accepted_by": "test owner",
    "date": "2026-01-01",
    "statement": "test only",
    "host_terms_reviewed": "test only",
    "evidence": [{"url": "https://example.invalid", "quote": "test only"}],
}


@pytest.mark.parametrize("over", [None, {"decision": "pending"}, {"accepted_by": " "}, {"evidence": []}, {"date": "x"}])
def test_naip_is_refused_without_a_complete_owner_decision(root: Path, over: dict[str, Any] | None, monkeypatch: Any) -> None:
    _edit_tiles(root, lambda t: [r.update(source="usda_naip", item_id="ca_m_test") for r in t])
    if over is not None:
        (root / "licence_admission.json").write_text(json.dumps(ADMISSION | over))
    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("a pixel file was opened before S-L1"))
    assert _errors(root) == {"licence_not_admitted"}


def test_a_complete_owner_decision_is_accepted_and_recorded(tmp_path: Path) -> None:
    (tmp_path / "licence_admission.json").write_text(json.dumps(ADMISSION))
    assert D.require_licence_admission(tmp_path) == ADMISSION


# --- metrics ------------------------------------------------------------------------------------------------


def _o(scored: list[tuple[int, bool]], n_gt: int, block: str = "b", year: int = 2022) -> E.TileOutcome:
    return E.TileOutcome(block, year, tuple(scored), n_gt, ())


def test_matching_is_greedy_one_to_one_and_excludes_ignored() -> None:
    gt, ign = (0, 0, 1000, 1000), (5000, 5000, 5300, 5300)
    preds = [(6000, gt), (9000, (0, 0, 1000, 900)), (8000, ign), (7000, (8000, 8000, 9000, 9000))]
    got = [(p[0], tp) for p, tp in E.match_tile(preds, [gt], [ign])]
    assert got == [(9000, True), (8000, None), (7000, False), (6000, False)]
    # exactly IoU 0.5 matches; just below does not
    assert E.match_tile([(1, (0, 0, 1000, 500))], [gt], [])[0][1] is True
    assert E.match_tile([(1, (0, 0, 1000, 499))], [gt], [])[0][1] is False


def test_average_precision_by_hand() -> None:
    assert E.average_precision([_o([(9000, True), (8000, True)], 2)]) == pytest.approx(1.0)
    # TP, FP, TP over 2 buildings: precision 1 for recall ≤ 0.5 (51 points), 2/3 above (50 points)
    assert E.average_precision([_o([(9000, True), (8000, False), (7000, True)], 2)]) == pytest.approx((51 + 50 * 2 / 3) / 101)
    assert E.average_precision([_o([(9000, True)], 4)]) == pytest.approx(26 / 101)
    assert E.average_precision([_o([], 3)]) == 0.0
    assert E.average_precision([_o([(9000, False)], 0)]) is None


def test_undefined_metrics_are_none_not_zero() -> None:
    assert E.precision([_o([], 3)], 5000) is None and E.recall([_o([(9000, False)], 0)], 5000) is None


def test_bootstrap_is_deterministic_and_resamples_blocks() -> None:
    tiles = [_o([(9000, i % 3 > 0)], 1, block=f"b{i}") for i in range(9)]
    b = E.bootstrap(tiles, lambda t: E.precision(t, 5000))
    assert b == E.bootstrap(tiles[::-1], lambda t: E.precision(t, 5000))
    assert b["value"] == pytest.approx(6 / 9) and b["ci95"][0] < b["value"] < b["ci95"][1] and b["blocks"] == 9
    one = E.bootstrap([_o([(9000, True)], 1)], lambda t: E.precision(t, 5000))
    assert one["ci95"] == [1.0, 1.0] and one["blocks"] == 1  # a single block carries no interval information


def test_lowering_the_floor_never_changes_the_frozen_result() -> None:
    im = admit_source(W.candidate("a"), W.aoi_record()["geometry"])
    det: FakeDetector = W.fake().for_item(W.ITEM_A)
    inf = run_detector(det, im.rgb, im.inspectable)
    run = postprocess(im, inf)
    low, _, _ = surviving_candidates(im, inf, 500)
    want = sorted((d.score_q, d.xmin_q, d.ymin_q, d.xmax_q, d.ymax_q) for d in run.detections)
    assert sorted((c.score_q, *c.box) for c in low if c.score_q >= V.TAU_FLOOR_Q) == want


# --- selection, freeze, test guard --------------------------------------------------------------------------


def _world(tmp: Path, val_scores: tuple[float, float, float]) -> tuple[D.Dataset, F.ScriptedDetector]:
    ims = F.build_root(tmp)
    far = [20000, 20000, 23000, 23000]
    hit = [(0.9, F.BOXES[0]), (0.8, F.BOXES[1]), (0.7, F.SMALL)]
    val = list(zip(val_scores, [F.BOXES[0], F.BOXES[1], far], strict=True))
    scripts: list[Any] = [hit, hit, val, hit, [(0.9, F.BOXES[0]), (0.6, far)], [(0.9, [4000, 4000, 7000, 7000]), (0.8, far)]]
    return D.build_manifest(tmp), F.ScriptedDetector(list(zip(ims, scripts, strict=True)))


def test_threshold_selection_uses_val_only_with_ties_to_the_higher_value(tmp_path: Path, monkeypatch: Any) -> None:
    ds, det = _world(tmp_path, (0.9, 0.52, 0.48))
    real = D.Dataset.of
    monkeypatch.setattr(D.Dataset, "of", lambda s, k: real(s, k) if k == "val" else pytest.fail(f"read split {k}"))
    sel = E.select_threshold(det, ds)
    assert (sel["tau_det_q"], sel["tau_floor_q"]) == (5000, 2500) and sel["split"] == "val"
    assert len(sel["curve"]) == 19


def test_selection_can_choose_a_threshold_below_the_frozen_floor(tmp_path: Path) -> None:
    ds, det = _world(tmp_path, (0.9, 0.12, 0.07))
    sel = E.select_threshold(det, ds)
    assert (sel["tau_det_q"], sel["tau_floor_q"]) == (1000, 500)
    # …and the test split stays closed until a postprocess version implements it
    assert _code(E.evaluate_test, det, ds, E.freeze(det, ds, sel)) == "threshold_not_implemented"


def test_test_split_stays_closed_on_any_freeze_mismatch(tmp_path: Path, monkeypatch: Any) -> None:
    ds, det = _world(tmp_path, (0.9, 0.52, 0.48))
    fr = E.freeze(det, ds, E.select_threshold(det, ds))
    monkeypatch.setattr(E, "run_detector", lambda *a: pytest.fail("inference ran on a closed split"))
    for k in ("dataset_version", "model_sha256", "detector_identity_sha256", "versions", "postprocess_parameters"):
        assert _code(E.evaluate_test, det, ds, fr | {k: "other"}) == "freeze_mismatch"
    assert _code(E.evaluate_test, det, ds, {}) == "freeze_mismatch"


def test_evaluation_arithmetic_on_the_synthetic_set_is_marked_engineering_only(tmp_path: Path) -> None:
    ds, det = _world(tmp_path, (0.9, 0.52, 0.48))
    fr = E.freeze(det, ds, E.select_threshold(det, ds))
    r = E.evaluate_test(det, ds, fr)
    assert r == E.evaluate_test(det, ds, fr) and json.loads(json.dumps(r)) == r
    assert r["status"] == "engineering_only"
    t = r["test"]  # tile 1: two hits (the < 4 m box is ignored); tile 2: one hit, one miss, one false positive
    assert (t["true_positives"], t["false_positives"], t["false_negatives"]) == (3, 1, 1)
    assert t["precision"]["value"] == 0.75 and t["recall"]["value"] == 0.75
    assert r["test_held_out_years"]["years"] == [2022] and r["test_held_out_years"]["false_positives"] == 0
    hn = r["test_hard_negative"]
    assert hn["by_confuser"] == {"parking_lot": 1, "uncategorised": 1}
    assert hn["false_positives_per_km2"] == pytest.approx(2 / hn["inspected_km2"])
    assert hn["inspected_km2"] == pytest.approx(0.0144, rel=0.02)


# --- registration rates -------------------------------------------------------------------------------------


def test_registration_rates_measure_the_unchanged_gate() -> None:
    geom = W.aoi_record()["geometry"]
    a, b = admit_source(W.candidate("a"), geom), admit_source(W.candidate("b"), geom)
    true = (W.SHIFT_COLS * W.GSD, -W.SHIFT_ROWS * W.GSD)
    good = E.registration_cases("p1", a, b, true, {"texture": "same"})
    assert [c.registration.status for c in good] == ["registered"] * 5
    assert all(c.error_m is not None and c.error_m < 0.1 for c in good)
    s = E.registration_summary(good)
    assert "PROVISIONAL" not in json.dumps(s)
    t = s["all"]
    assert (t["false_pass_n"], t["false_pass_denominator_n"], t["false_pass_rate"]) == (0, 5, 0.0)
    assert (t["false_abort_n"], t["false_abort_denominator_n"], t["false_abort_rate"]) == (0, 5, 0.0)
    # a wrong truth makes the same registrations false passes, and none of them is correctly aligned
    w = E.registration_summary(E.registration_cases("p3", a, b, (true[0] + 5, true[1]), {}))["all"]
    assert (w["false_pass_n"], w["false_pass_denominator_n"], w["false_pass_rate"]) == (5, 5, 1.0)
    assert (w["false_abort_denominator_n"], w["false_abort_rate"]) == (0, None)


def _case(status: str, est: tuple[float, float] | None, truth: tuple[float, float] = (0.0, 0.0)) -> E.RegistrationCase:
    from aether.cv.match import Registration

    reg = Registration(status, None if status == "registered" else "x", None, None, est, (0, 0), None, None, None)
    return E.RegistrationCase("p", 0.0, truth, (), reg)


def test_registration_rate_definitions_and_exact_boundaries() -> None:
    d = V.D_REGISTERED_MM / 1000  # 3.0 m
    cases = [
        _case("registered", (d, 0.0)),  # residual exactly d: false pass (≥) and correctly aligned (≤, cv.match.v2)
        _case("registered", (d - 0.001, 0.0)),  # 1 mm inside: correct pass
        _case("registered", (d + 0.001, 0.0)),  # 1 mm outside: false pass, not aligned
        _case("failed", (d, 0.0)),  # aligned at the boundary yet rejected: false abort
        _case("unassessable", (0.5, 0.5)),  # aligned yet unassessable: false abort
        _case("failed", (20.0, 0.0)),  # not aligned: neither
        _case("unassessable", None),  # no estimate: in no denominator
    ]
    t = E.registration_summary(cases)["all"]
    assert (t["false_pass_n"], t["false_pass_denominator_n"]) == (2, 3) and t["false_pass_rate"] == 2 / 3
    assert (t["false_abort_n"], t["false_abort_denominator_n"]) == (2, 4) and t["false_abort_rate"] == 2 / 4
    assert (t["cases"], t["registered_n"], t["no_estimate_n"]) == (7, 3, 1)
    # integer-mm semantics: the residual (1.8 m, 2.4 m) is exactly 3000 mm, so it is inside the tolerance
    assert E.residual_mm2(_case("failed", (1.8, 2.4))) == 3000**2


def test_registration_rates_are_null_not_zero_without_a_denominator() -> None:
    t = E.registration_summary([_case("failed", (20.0, 0.0)), _case("unassessable", None)])["all"]
    assert (t["false_pass_n"], t["false_pass_denominator_n"], t["false_pass_rate"]) == (0, 0, None)
    assert (t["false_abort_n"], t["false_abort_denominator_n"], t["false_abort_rate"]) == (0, 0, None)
    assert E.registration_summary([])["all"]["false_pass_rate"] is None


# --- command line and offline training inputs -----------------------------------------------------------------


def _cli(*a: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(REPO / "scripts/cv_dataset.py"), *a], capture_output=True, text=True, check=False)


def test_cli_acquire_is_refused_before_any_network_access(tmp_path: Path) -> None:
    (tmp_path / "aoi.json").write_text(json.dumps(F.aoi(0, 0)))
    r = _cli("acquire", "--root", str(tmp_path), "--aoi", str(tmp_path / "aoi.json"), "--year", "2022", "--split", "train")
    assert r.returncode == 1 and "licence_not_admitted" in r.stderr
    assert not (tmp_path / "images").exists()


def test_cli_import_leaves_disagreements_for_people(tmp_path: Path) -> None:
    ims = F.build_root(tmp_path)
    for p in (tmp_path / "labels").glob("*"):
        p.unlink()

    def coco(boxes: list[list[int]]) -> dict[str, Any]:
        return {
            "images": [{"id": i, "file_name": f"{im.window_sha256}.png"} for i, im in enumerate(ims)],
            "categories": [{"id": 7, "name": "building"}],
            "annotations": [
                {"image_id": i, "category_id": 7, "bbox": [b[0] / 100, b[1] / 100, (b[2] - b[0]) / 100, (b[3] - b[1]) / 100]}
                for i in range(len(ims))
                for b in boxes
            ],
        }

    (tmp_path / "a.json").write_text(json.dumps(coco(F.BOXES)))
    (tmp_path / "b.json").write_text(json.dumps(coco(F.BOXES[:1])))
    files = ["--first", str(tmp_path / "a.json"), "--review", str(tmp_path / "b.json")]
    who = ["--first-by", "ann-01", "--first-started", "2026-01-01T09:00:00Z", "--first-completed", "2026-01-01T10:00:00Z"]
    who += ["--review-by", "ann-02", "--review-started", "2026-01-02T09:00:00Z", "--review-completed", "2026-01-02T10:00:00Z"]
    r = _cli("import-coco", "--root", str(tmp_path), *files, *who)
    assert r.returncode == 0, r.stderr
    assert _errors(tmp_path) & {"annotator_invalid", "adjudication_invalid"}  # UNASSIGNED / UNDECIDED never accepted
    for p in (tmp_path / "labels").glob("*.json"):
        d = json.loads(p.read_text())
        assert [e["decision"] for e in d["adjudication"]["decisions"]] == ["UNDECIDED"]
        assert d["adjudication"]["adjudicator"] == "UNASSIGNED"
        d["adjudication"] = _adj(d["adjudication"]["decisions"][0] | {"decision": "keep", "category": "other", "reason": "test"})
        p.write_text(json.dumps(d))
    assert _cli("build", "--root", str(tmp_path)).returncode == 0
    assert (tmp_path / "cv_dataset_manifest.json").is_file()


def test_training_inputs_never_contain_test_windows_or_confusers(root: Path, tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    T = _load(REPO / "ml/cv_train/train.py")
    ds = D.build_manifest(root)
    counts = T.write_chips(ds, tmp_path / "chips")
    assert sorted(p.name for p in (tmp_path / "chips").iterdir()) == ["train", "valid"]
    assert counts["train"] == {"chips": 2, "boxes": 6, "ignored": 2}
    names = {p.name.split("_")[0] for p in (tmp_path / "chips").rglob("*.png")}
    assert names == {t.image.window_sha256[:16] for t in ds.tiles if t.split in ("train", "val")}
    coco = json.loads((tmp_path / "chips/train/_annotations.coco.json").read_text())
    assert [c["name"] for c in coco["categories"]] == ["building"]


def test_training_refuses_wrong_weights_and_incomplete_configuration(tmp_path: Path) -> None:
    T = _load(REPO / "ml/cv_train/train.py")
    w = tmp_path / "rf-detr-small.pth"
    for prepare in (lambda: None, lambda: w.write_bytes(b"not the checkpoint")):
        prepare()
        with pytest.raises(T.TrainingRefused):
            T.verify_base_weights(w)
    (tmp_path / "c.json").write_text(json.dumps({"config_version": T.CONFIG_VERSION, "seed": 0}))
    with pytest.raises(T.TrainingRefused):
        T.load_config(tmp_path / "c.json")
    # boxes are cut to the chip and kept only when enough of them is visible
    assert T.chip_boxes([(50000, 0, 52000, 2000)], 0, 0, (0.6, 0.6)) == [([500.0, 0.0, 12.0, 20.0], 0)]
    assert T.chip_boxes([(51000, 0, 60000, 2000)], 0, 0, (0.6, 0.6)) == []
