"""CV-E1 (contract conformance) and CV-E3 (refusal and analyst-boundary infrastructure) on the synthetic world.

Stage C only: synthetic imagery and a scripted fake detector. Nothing here measures or implies real detector
performance. Expected values are exact: integer quantised boxes, exact drop counts, exact statuses and relations.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from datetime import date
from fractions import Fraction

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from aether.cv import claims_policy
from aether.cv import match as M
from aether.cv import pipeline as P
from aether.cv import versions as V
from aether.cv.canonical import canonical_bytes
from aether.cv.detector import (
    EXCLUDED_CLASSES,
    FakeDetector,
    TileKey,
    core_bounds,
    tile_origins,
)
from aether.cv.errors import ALL_CODES, CvRefused
from aether.cv.evidence import CvEvidence, refuse_unless_enabled, validate
from aether.cv.fusion import fuse_comparison, fuse_detection_run, temporal
from aether.cv.postprocess import iou_at_least, map_box_mm
from aether.cv.registry import CV_LIMITATIONS, KIND_ORIGINS, resolve_quantity
from aether.domain.errors import InvariantViolation
from tests import cv_world as W

# --- shared world --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def world():
    aoi = W.aoi_record()
    fk = W.fake()
    a = P.detect(aoi, W.candidate("a"), fk.for_item(W.ITEM_A))
    t = a.run.image.transform
    origin = (round((W.Y0 - t[5]) / W.GSD), round((t[2] - W.X0) / W.GSD))
    b = P.detect(aoi, W.candidate("b", nodata_patch=True, window_origin=origin), fk.for_item(W.ITEM_B))
    return {"aoi": aoi, "fake": fk, "a": a, "b": b, "origin": origin}


def _by_box(run, x0, y0):
    return next(d for d in run.detections if (d.xmin_q, d.ymin_q) == (x0 * 100, y0 * 100))


# --- cv.source.v1 ----------------------------------------------------------------------------------------------


def test_world_window_and_tiles_are_exact(world):
    img = world["a"].run.image
    assert (img.width, img.height) == (566, 564)
    assert img.transform == (0.6, 0.0, 608830.2, 0.0, -0.6, 4266169.2)
    assert world["a"].run.inference.row_origins == W.ROW_ORIGINS
    assert world["a"].run.inference.col_origins == W.COL_ORIGINS
    assert img.synthetic and img.origin == "synthetic" and img.limitations == ("cv_synthetic_source",)
    assert img.rgb.flags.writeable is False and img.inspectable.flags.writeable is False


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"source": "sentinel2"}, "cv_source_not_allowed"),
        ({"collection": "sentinel-2-c1-l2a"}, "cv_source_not_allowed"),
        ({"item_id": "S2B_10SFH_20240720_0_L2A", "source": "usda_naip", "naip_year": 2024}, "cv_source_not_allowed"),
        ({"source": "user_upload"}, "cv_source_not_allowed"),
        ({"item_id": "cv-world-a"}, "cv_source_not_allowed"),  # synthetic without the marker
        ({"source": "usda_naip", "item_id": "synthetic:fake-naip", "naip_year": 2022}, "cv_source_not_allowed"),
        ({"acquisition": "2022-06-01/2022-08-31"}, "cv_acquisition_date_invalid"),
        ({"acquisition": "not-a-date"}, "cv_acquisition_date_invalid"),
        ({"naip_year": 2021}, "cv_acquisition_date_invalid"),
        ({"source": "usda_naip", "item_id": "ca_m_3812101_ne_10_060_20220715"}, "cv_acquisition_date_invalid"),
        ({"epsg": 4326}, "cv_crs_unsupported"),
        ({"epsg": 32710}, "cv_crs_unsupported"),  # UTM south is not admitted
        ({"gsd": 10.0}, "cv_gsd_unsupported"),  # Sentinel-2-like pixels never reach the detector
        ({"gsd": 0.3}, "cv_gsd_unsupported"),
        ({"gsd": 1.0}, "cv_gsd_unsupported"),
        ({"gsd_property": 0.5}, "cv_gsd_unsupported"),
    ],
)
def test_source_refusals_have_exactly_one_code(overrides, code):
    aoi = W.aoi_record()
    from aether.cv.source import admit_source

    with pytest.raises(CvRefused) as e:
        admit_source(W.candidate("a", **dict(overrides)), aoi["geometry"])
    assert e.value.code == code and code in ALL_CODES


def test_source_grid_dtype_band_footprint_and_size_refusals():
    aoi = W.aoi_record()
    from aether.cv.source import admit_source

    base = W.candidate("a")

    def refused(c, a=aoi):
        with pytest.raises(CvRefused) as e:
            admit_source(c, a["geometry"])
        return e.value.code

    assert refused(dataclasses.replace(base, transform=(0.6, 0.1, W.X0, 0.0, -0.6, W.Y0))) == "cv_geotransform_unsupported"
    assert refused(dataclasses.replace(base, transform=(0.6, 0.0, W.X0, 0.0, 0.6, W.Y0))) == "cv_geotransform_unsupported"
    assert refused(dataclasses.replace(base, pixels=base.pixels.astype(np.uint16))) == "cv_dtype_unsupported"
    assert refused(dataclasses.replace(base, pixels=base.pixels[:2])) == "cv_bands_unsupported"
    assert refused(dataclasses.replace(base, band_names=("blue", "green", "red"))) == "cv_bands_unsupported"
    assert refused(base, W.aoi_record(cx=W.CX + 500)) == "cv_aoi_not_within_single_item"
    big = W.candidate("a", pixels=np.zeros((3, 6000, 6000), dtype=np.uint8) + 99)
    assert refused(big, W.aoi_record(half=1700, cx=W.X0 + 1800, cy=W.Y0 - 1800)) == "cv_aoi_too_large"
    assert refused(base, W.aoi_record(half=15)) == "cv_aoi_too_small"  # 50 px + 2 × 32 px margin = 114 px
    ok = admit_source(dataclasses.replace(base, band_names=("red", "green", "blue")), aoi["geometry"])
    assert ok.band_order_source == "eo_bands"
    naip = admit_source(
        dataclasses.replace(
            base, source="usda_naip", item_id="ca_m_test", naip_year=2022, href="https://host/naip/x.tif?sig=SECRET&se=1"
        ),
        aoi["geometry"],
    )
    assert naip.href == "https://host/naip/x.tif" and "SECRET" not in json.dumps(naip.provenance())
    assert naip.origin == "observation" and naip.limitations == ()


# --- cv.detector.v1 --------------------------------------------------------------------------------------------


def test_tiling_origins_and_cores_are_exact():
    assert tile_origins(512) == (0,) and tile_origins(100) == (0,)
    assert tile_origins(566) == (0, 54) and tile_origins(1000) == (0, 448, 488)
    assert core_bounds((0, 54), 566) == ((0, 28300), (28300, 56601))
    assert core_bounds((0, 448, 488), 1000) == ((0, 48000), (48000, 72400), (72400, 100001))


@pytest.mark.parametrize("name", sorted(EXCLUDED_CLASSES))
def test_excluded_classes_refuse_the_model_at_load(name):
    with pytest.raises(CvRefused) as e:
        FakeDetector((("synthetic:x", ()),), ((0, "building"), (1, name))).identity.validate()
    assert e.value.code == "cv_model_vocabulary_invalid"


def test_unknown_or_user_defined_classes_refuse_the_model():
    for name in ("my_custom_class", "Building", "solar"):
        with pytest.raises(CvRefused):
            FakeDetector((("synthetic:x", ()),), ((0, name),)).identity.validate()
    with pytest.raises(CvRefused):
        FakeDetector((("synthetic:x", ()),), ((0, "building"), (0, "solar_array"))).identity.validate()


def test_fake_identity_covers_all_scripts_and_binding_keeps_it(world):
    fk = world["fake"]
    assert fk.identity.detector_kind == "fake" and fk.identity.score_semantics == "uncalibrated_detector_score"
    assert fk.for_item(W.ITEM_A).identity == fk.for_item(W.ITEM_B).identity == fk.identity
    other = W.fake({W.ITEM_A: W.script_a()})
    assert other.identity.model_sha256 != fk.identity.model_sha256
    with pytest.raises(ValueError):
        fk.detect(np.zeros((1, 3, 512, 512), np.float32), TileKey(0, 0))  # unbound: no script selected


def test_detector_exception_fails_the_whole_run():
    class Boom:
        identity = W.fake().identity

        def detect(self, tensor, tile):
            raise RuntimeError("synthetic failure")

    with pytest.raises(CvRefused) as e:
        P.detect(W.aoi_record(), W.candidate("a"), Boom())
    assert e.value.code == "cv_inference_failed"


# --- cv.postprocess.v1 -------------------------------------------------------------------------------------------


def test_drop_reasons_are_exact_and_in_step_order(world):
    assert dict(world["a"].run.drop_counts) == {
        "non_finite": 1,
        "malformed": 1,
        "degenerate": 2,  # inverted box; box entirely outside the window after clipping
        "outside_core": 24,  # cross-tile duplicates of window-scripted boxes
        "out_of_vocabulary": 1,
        "inactive_class": 1,  # solar_array is deferred
        "below_floor": 1,
        "too_small": 1,
        "not_inspectable": 1,  # centre in the 32 px margin outside the AOI
        "suppressed": 2,  # near-duplicate + exact score tie
    }
    assert world["a"].run.out_of_vocabulary_count == 1


def test_reported_and_retained_detections_are_exact(world):
    got = [(d.tier, d.xmin_q, d.ymin_q, d.xmax_q, d.ymax_q, d.score_q, d.flags) for d in world["a"].run.detections]
    assert got == [
        ("reported", 10000, 10000, 14000, 13000, 9000, ()),
        ("reported", 20000, 10000, 24000, 13000, 8500, ()),
        ("reported", 30000, 10000, 34000, 13000, 9000, ()),
        ("reported", 32500, 10000, 36500, 13000, 8800, ()),
        ("reported", 2000, 15000, 52000, 18000, 9000, ("aoi_boundary", "tile_edge")),
        ("retained_low", 10000, 20000, 14000, 23000, 3000, ()),
        ("reported", 40000, 30000, 44000, 33000, 7000, ()),
        ("reported", 2000, 40000, 6000, 43000, 9000, ("aoi_boundary",)),
        ("reported", 10000, 45000, 14000, 48000, 9000, ()),
        ("reported", 46000, 46000, 50000, 49000, 9000, ()),
    ]


def test_nms_keeps_higher_score_then_lower_coordinates_on_exact_ties(world):
    run = world["a"].run
    assert _by_box(run, 200, 100).score_q == 8500  # the 0.80 near-duplicate was suppressed
    assert _by_box(run, 400, 300).score_q == 7000  # tie at 0.70: xmin 400 beats 402
    assert not any(d.xmin_q == 40200 for d in run.detections)
    assert iou_at_least((0, 0, 2, 1), (1, 0, 3, 1), Fraction(1, 3))  # exactly 1/3
    assert not iou_at_least((0, 0, 2, 1), (1, 0, 3, 1), Fraction(1, 2))


def test_quantisation_is_half_even_and_identity_is_content_derived(world):
    from aether.cv.postprocess import _q

    assert (_q(0.005, 100), _q(0.015, 100), _q(1.125, 100)) == (0, 2, 112)
    ids = [d.detection_id for d in world["a"].run.detections]
    assert all(i.startswith("det_") and len(i) == 28 for i in ids) and len(set(ids)) == len(ids)
    again = P.detect(world["aoi"], W.candidate("a"), world["fake"].for_item(W.ITEM_A))
    assert [d.detection_id for d in again.run.detections] == ids
    moved = W.candidate("a")
    moved = dataclasses.replace(moved, transform=(0.6, 0.0, W.X0 + 0.6, 0.0, -0.6, W.Y0))  # same pixels, new georef
    shifted = P.detect(world["aoi"], moved, world["fake"].for_item(W.ITEM_A))
    assert not set(ids) & {d.detection_id for d in shifted.run.detections}


def test_canonical_list_is_canonical_json(world):
    run = world["a"].run
    data = run.canonical_bytes
    assert data == canonical_bytes(json.loads(data))
    assert hashlib.sha256(data).hexdigest() == run.detections_sha256
    doc = json.loads(data)
    assert doc["contract"] == "cv.postprocess.v1" and doc["parameters"]["untuned"] is True
    assert doc["detector"]["model_sha256"] == world["fake"].identity.model_sha256
    assert "probability" not in data.decode() and "confidence" not in data.decode()


def test_native_and_display_geometry(world):
    run = world["a"].run
    d = _by_box(run, 100, 100)
    assert map_box_mm(run.image, d) == (608890200, 4266091200, 608914200, 4266109200)
    ev = next(e for e in world["a"].evidence if e.kind == "model_detection" and e.facts["detection_id"] == d.detection_id)
    ring = ev.geometry["coordinates"][0]
    assert len(ring) == 5 and ring[0] == ring[-1] and Polygon(ring).is_valid
    assert all(-122 < x < -121 and 38 < y < 39 for x, y in ring)
    assert run.ballpark is False


def test_nad83_source_crs_round_trips(world):
    c = W.candidate("a", epsg=26910)
    out = P.detect(world["aoi"], c, world["fake"].for_item(W.ITEM_A))
    assert out.run.image.crs_epsg == 26910 and out.run.reported
    assert "NAD83" in out.run.display_operation or out.run.display_operation


def test_cap_produces_summary_only():
    many = [W.sb(10 + 5 * (i % 100), 40 + 5 * (i // 100), 14 + 5 * (i % 100), 44 + 5 * (i // 100), 0.9) for i in range(10)]
    fk = W.fake({W.ITEM_A: many})
    old = V.MAX_DETECTIONS
    import aether.cv.postprocess as PP

    PP.V.MAX_DETECTIONS = 3  # type: ignore[misc]
    try:
        out = P.detect(W.aoi_record(), W.candidate("a"), fk.for_item(W.ITEM_A))
    finally:
        PP.V.MAX_DETECTIONS = old  # type: ignore[misc]
    assert out.run.outcome == "cv_detection_cap_exceeded"
    assert [e.kind for e in out.evidence] == ["cv_source_image", "cv_detection_summary"]


# --- evidence ----------------------------------------------------------------------------------------------------


def test_evidence_kinds_origins_limitations_and_no_confidence(world):
    evs = world["a"].evidence
    kinds = [e.kind for e in evs]
    assert kinds.count("cv_source_image") == 1 and kinds.count("cv_detection_summary") == 1
    assert kinds.count("model_detection") == len(world["a"].run.reported) == 9
    for e in evs:
        assert e.facts["origin"] in KIND_ORIGINS[e.kind] and e.confidence_band == "n/a"
        assert e.evidence_id.startswith("ev_") and len(e.evidence_id) == 35
    det = next(e for e in evs if e.kind == "model_detection")
    assert det.facts["origin"] == "model_output"
    assert set(det.limitations) >= {
        "cv_model_not_evaluated",
        "cv_score_uncalibrated",
        "cv_thresholds_untuned",
        "cv_synthetic_detector",
        "cv_synthetic_source",
    }
    assert [m.quantity for m in det.measurements] == ["detector_score"]
    summary = next(e for e in evs if e.kind == "cv_detection_summary")
    q = {m.quantity: m.value for m in summary.measurements}
    assert q["cv_detection_count.building"] == 9 and q["cv_out_of_vocabulary_count"] == 1
    assert q["cv_tiles_run"] == 4 and q["cv_tiles_skipped"] == 0
    assert 0 < q["cv_inspected_fraction"] <= 1.0001


def test_validator_rejects_promotion_numbers_bands_and_unknown_codes(world):
    det = next(e for e in world["a"].evidence if e.kind == "model_detection")
    for bad, code in [
        (dataclasses.replace(det, facts={**det.facts, "origin": "ground_truth"}), "cv_origin_invalid"),
        (dataclasses.replace(det, facts={**det.facts, "origin": "observation"}), "cv_origin_invalid"),
        (dataclasses.replace(det, facts={**det.facts, "score": 0.9}), "facts_contain_number"),
        (dataclasses.replace(det, confidence_band="higher"), "cv_confidence_band"),
        (dataclasses.replace(det, limitations=("thresholds_untuned",)), "cv_unknown_limitation"),
        (dataclasses.replace(det, kind="change_event"), "cv_unknown_kind"),
    ]:
        with pytest.raises(InvariantViolation) as e:
            validate(bad)
        assert e.value.code == code
    with pytest.raises(InvariantViolation):
        resolve_quantity("cv_detection_count.person")
    with pytest.raises(InvariantViolation):
        resolve_quantity("detector_probability")
    assert not resolve_quantity("detector_score").calibrated


def test_cv_registry_is_separate_from_the_frozen_analyst_registry():
    from aether.analyst.schema import CAVEAT_CODES
    from aether.domain.registries import LIMITATIONS

    assert not any(c.startswith("cv_") for c in CAVEAT_CODES)
    assert not set(CV_LIMITATIONS) & set(LIMITATIONS)
    assert CV_LIMITATIONS["cv_temporal_offset_exceeded"].blocking
    assert sum(lim.blocking for lim in CV_LIMITATIONS.values()) == 1


# --- cv.match.v2 (registration gate: post-shift agreement; see tests/unit/test_cv_register_v2.py) ---------------


@pytest.fixture
def wrong_shift(monkeypatch):
    """Explicitly labelled estimator stub: a deliberately wrong shift (true + (5, 5) px), still within 12 m.

    Only the estimator's return value is replaced; the shift bound and the agreement gate run unchanged and must
    reject it (r ≈ 0.24 < 1/2). This is the "incorrect registration" case.
    """
    monkeypatch.setattr(M, "phase_cross_correlation", lambda a, b, **kw: (np.array([-7.0, -8.0]), 0.0, 0.0))


def test_comparison_with_failed_registration_never_yields_present_in_both(world, wrong_shift):
    cmp = P.compare_runs(world["aoi"], world["a"], world["b"]).result
    reg = cmp.registration
    assert reg.status == "failed" and reg.reason == "agreement_below_threshold"
    assert reg.limitation == "cv_pair_not_registered" and reg.translation_mm == (0, 0)
    assert reg.agreement is not None and reg.agreement.r is not None and reg.agreement.r < 0.5
    got = [(r.status, r.det_a and r.det_a.xmin_q, r.det_b and r.det_b.xmin_q) for r in cmp.records]
    assert got == [
        ("possible_match", 2000, 2300),
        ("possible_match", 40000, 40300),
        ("possible_match", 30000, 30300),
        ("possible_match", 2000, 2300),
        ("possible_match", 10000, 10300),
        ("possible_match", 10000, 11800),
        ("outside_counterpart_coverage", 46000, None),
        ("unmatched_low_score_counterpart", 32500, None),
        ("present_in_A_only", 20000, None),
        ("present_in_B_only", None, 10000),
    ]
    assert "present_in_both" not in {r.status for r in cmp.records}


def test_registered_branch_translates_b_and_allows_present_in_both(world):
    """The real estimator and the real gate (no stub): the synthetic pair registers under cv.register.v2."""
    cmp = P.compare_runs(world["aoi"], world["a"], world["b"]).result
    assert cmp.registration.status == "registered" and cmp.registration.translation_mm == (-1800, 1200)
    got = [(r.status, r.det_a and r.det_a.xmin_q, r.det_b and r.det_b.xmin_q, r.iou) for r in cmp.records]
    assert got[:5] == [
        ("present_in_both", 2000, 2300, Fraction(1)),
        ("present_in_both", 40000, 40300, Fraction(1)),
        ("present_in_both", 30000, 30300, Fraction(1)),
        ("present_in_both", 2000, 2300, Fraction(1)),
        ("present_in_both", 10000, 10300, Fraction(1)),
    ]
    assert got[5][0] == "possible_match" and got[5][3] == Fraction(25 * 30, 2400 - 25 * 30)
    assert [r.status for r in cmp.records][6:] == [
        "outside_counterpart_coverage",
        "unmatched_low_score_counterpart",
        "present_in_A_only",
        "present_in_B_only",
    ]


def test_matching_is_one_to_one_and_ids_are_deterministic(world):
    cmp = P.compare_runs(world["aoi"], world["a"], world["b"]).result
    a_ids = [r.det_a.detection_id for r in cmp.records if r.det_a]
    b_ids = [r.det_b.detection_id for r in cmp.records if r.det_b]
    assert len(a_ids) == len(set(a_ids)) == len(world["a"].run.reported)
    assert len(b_ids) == len(set(b_ids)) == len(world["b"].run.reported)
    again = P.compare_runs(world["aoi"], world["a"], world["b"]).result
    assert again.canonical_bytes == cmp.canonical_bytes


def test_registration_unassessable_paths(world):
    a = world["a"].run
    other_crs = P.detect(world["aoi"], W.candidate("b", epsg=26910), world["fake"].for_item(W.ITEM_B))
    assert M.register_pair(a.image, other_crs.run.image).status == "unassessable"
    cmp = P.compare_runs(world["aoi"], world["a"], other_crs).result  # B boxes moved into A's CRS
    assert cmp.registration.reason == "crs_or_gsd_differs"
    assert "present_in_both" not in {r.status for r in cmp.records}
    flat = W.candidate("b", pixels=np.full((3, W.IMG_H, W.IMG_W), 120, np.uint8))
    flat_run = P.detect(world["aoi"], flat, world["fake"].for_item(W.ITEM_B))
    assert M.register_pair(a.image, flat_run.run.image).reason == "no_texture"


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"aoi_b": "other"}, "cv_compare_aoi_mismatch"),
        ({"swap": True}, "cv_compare_order_invalid"),
        ({"same_date": True}, "cv_compare_order_invalid"),
        ({"other_model": True}, "cv_compare_model_mismatch"),
    ],
)
def test_comparison_preconditions(world, change, code):
    a, b = world["a"], world["b"]
    if change.get("swap"):
        a, b = b, a
    if change.get("same_date"):
        b = P.detect(world["aoi"], W.candidate("b", acquisition=W.DATE_A), world["fake"].for_item(W.ITEM_B))
    if change.get("other_model"):
        b = P.detect(world["aoi"], W.candidate("b"), W.fake({W.ITEM_B: W.script_b()}).for_item(W.ITEM_B))
    with pytest.raises(CvRefused) as e:
        M.compare(a.run, b.run, aoi_id_a="x", aoi_id_b=change.get("aoi_b", "x"))
    assert e.value.code == code


# --- cv.fusion.v1 ------------------------------------------------------------------------------------------------


def _d_box(run, x0, y0):
    return box(*(v / 1000 for v in map_box_mm(run.image, _by_box(run, x0, y0))))


@pytest.fixture(scope="module")
def fusion_ctx(world):
    run = world["a"].run
    d1 = _d_box(run, 100, 100)  # valid_building
    d2 = _d_box(run, 200, 100)  # nms_keep
    d3 = _d_box(run, 400, 300)  # tie_keep
    d4 = _d_box(run, 100, 450)  # possible_match_a
    within = d1.buffer(15, join_style="mitre")
    overlaps = box(d2.bounds[0] + 12, d2.bounds[1] - 30, d2.bounds[2] + 40, d2.bounds[3] + 30)
    near = box(d3.bounds[2] + 4, d3.bounds[1], d3.bounds[2] + 30, d3.bounds[3])
    invalid = Polygon(
        [(d4.bounds[0], d4.bounds[1]), (d4.bounds[2], d4.bounds[3]), (d4.bounds[2], d4.bounds[1]), (d4.bounds[0], d4.bounds[3])]
    )
    events = [
        ("ev_" + "1" * 32, 1, "veg_loss", "moderate", within),
        ("ev_" + "2" * 32, 2, "built_bare_increase", "higher", overlaps),
        ("ev_" + "3" * 32, 3, "veg_gain", "lower", near),
        ("ev_" + "4" * 32, 4, "water_increase", "moderate", invalid),
    ]
    ctx = W.spectral_context(events, aoi_id=world["aoi"]["id"], invalid_box=tuple(d3.buffer(12).bounds))
    return ctx


def test_fusion_relations_are_exact(world, fusion_ctx):
    res = fuse_detection_run(world["a"].run, fusion_ctx, aoi_id=world["aoi"]["id"], period="a")
    assert res.outcome == "ok"
    rel = {}
    for r in res.records:
        rel.setdefault(r.detection_id, []).append((r.relation, r.event.event_label if r.event else None))
    run = world["a"].run
    assert rel[_by_box(run, 100, 100).detection_id] == [("geometry_invalid", 4), ("within", 1)]
    assert rel[_by_box(run, 200, 100).detection_id] == [("geometry_invalid", 4), ("overlaps", 2)]
    assert rel[_by_box(run, 400, 300).detection_id] == [("geometry_invalid", 4), ("near_boundary", 3)]
    assert rel[_by_box(run, 460, 460).detection_id] == [("geometry_invalid", 4)]
    for r in res.records:
        assert r.relation in ("geometry_invalid", "within", "overlaps", "near_boundary", "outside_all_events")
    statuses = {r.detection_id: r.analysed_status for r in res.records}
    assert statuses[_by_box(run, 400, 300).detection_id] == "not_analysed"


def test_fusion_without_invalid_events_gives_outside_all_events(world, fusion_ctx):
    ctx = dataclasses.replace(fusion_ctx, events=fusion_ctx.events[:3])
    res = fuse_detection_run(world["a"].run, ctx, aoi_id=world["aoi"]["id"], period="a")
    run = world["a"].run
    far = [r for r in res.records if r.detection_id == _by_box(run, 460, 460).detection_id]
    assert [(r.relation, r.event) for r in far] == [("outside_all_events", None)]
    assert {r.relation for r in res.records} <= {"within", "overlaps", "near_boundary", "outside_all_events"}


def test_small_event_cannot_be_within(world):
    run = world["a"].run
    d1 = _d_box(run, 100, 100)
    tiny = d1.buffer(1, join_style="mitre")  # 26 × 20 m: erodes to empty at τ_geo = 10 m
    assert tiny.buffer(-10, join_style="mitre").is_empty
    ctx = W.spectral_context([("ev_" + "5" * 32, 5, "veg_loss", "moderate", tiny)], aoi_id=world["aoi"]["id"])
    res = fuse_detection_run(run, ctx, aoi_id=world["aoi"]["id"], period="a")
    mine = [r.relation for r in res.records if r.detection_id == _by_box(run, 100, 100).detection_id]
    assert mine == ["near_boundary"]


def test_temporal_semantics_offsets_bound_and_crossing(world, fusion_ctx):
    t = temporal(date(2022, 7, 15), "a", (date(2023, 6, 1), date(2023, 8, 31)))
    assert (t.offset_days, t.side) == (321, "before")
    assert t.rendered() == "VHR image acquired 2022-07-15 (321 days before Sentinel-2 period A, 2023-06-01–2023-08-31)"
    assert temporal(date(2024, 7, 20), "b", (date(2024, 6, 1), date(2024, 8, 31))).side == "within"
    late = dataclasses.replace(fusion_ctx, period_a=(date(2023, 8, 1), date(2023, 9, 30)))
    blocked = fuse_detection_run(world["a"].run, late, aoi_id=world["aoi"]["id"], period="a")
    assert blocked.outcome == "cv_fusion_temporal_offset_exceeded" and blocked.records == ()
    cmp = P.compare_runs(world["aoi"], world["a"], world["b"])
    crossing = dataclasses.replace(
        fusion_ctx, period_b=(date(2024, 8, 1), date(2024, 9, 30)), period_a=(date(2021, 6, 1), date(2021, 8, 31))
    )
    assert fuse_comparison(cmp.result, crossing, aoi_id=world["aoi"]["id"]).outcome == "ok"
    bad_cross = dataclasses.replace(
        fusion_ctx, period_a=(date(2022, 6, 1), date(2022, 6, 30)), period_b=(date(2022, 7, 1), date(2022, 8, 31))
    )
    assert fuse_comparison(cmp.result, bad_cross, aoi_id=world["aoi"]["id"]).outcome == "cv_fusion_temporal_offset_exceeded"


def test_temporal_bound_is_inclusive_366_days_per_naip_date_and_period(world, fusion_ctx):
    """Stage C.1 audit: the bound is VHR date ↔ its associated S2 period (fusion §3), 366 allowed, 367 blocked."""
    aoi_id = world["aoi"]["id"]  # image A: 2022-07-15
    at = dataclasses.replace(fusion_ctx, period_a=(date(2023, 7, 16), date(2023, 8, 31)))  # 366 days
    assert temporal(date(2022, 7, 15), "a", at.period_a).offset_days == 366
    assert fuse_detection_run(world["a"].run, at, aoi_id=aoi_id, period="a").outcome == "ok"
    over = dataclasses.replace(fusion_ctx, period_a=(date(2023, 7, 17), date(2023, 8, 31)))  # 367 days
    assert fuse_detection_run(world["a"].run, over, aoi_id=aoi_id, period="a").outcome == "cv_fusion_temporal_offset_exceeded"


def test_comparison_has_no_a_b_gap_bound(world):
    """cv.match §1: the VHR A ↔ VHR B gap is not bounded (NAIP is flown every 2–3 years); dates are recorded."""
    cmp = P.compare_runs(world["aoi"], world["a"], world["b"]).result
    gap = (world["b"].run.image.acquisition_date - world["a"].run.image.acquisition_date).days
    assert gap == 736 > V.MAX_OFFSET_DAYS
    assert cmp.canonical()["inputs"]["acquisition_date_a"] == "2022-07-15"
    assert cmp.canonical()["inputs"]["acquisition_date_b"] == "2024-07-20"


def test_fusion_preconditions(world, fusion_ctx):
    aoi_id = world["aoi"]["id"]
    for ctx, kw, code in [
        (dataclasses.replace(fusion_ctx, outcome="coregistration_failed"), {"period": "a"}, "cv_fusion_change_run_invalid"),
        (dataclasses.replace(fusion_ctx, type="snapshot"), {"period": "a"}, "cv_fusion_change_run_invalid"),
        (dataclasses.replace(fusion_ctx, aoi_id="other"), {"period": "a"}, "cv_fusion_aoi_mismatch"),
        (fusion_ctx, {"period": "c"}, "cv_fusion_period_invalid"),
    ]:
        with pytest.raises(CvRefused) as e:
            fuse_detection_run(world["a"].run, ctx, aoi_id=aoi_id, **kw)
        assert e.value.code == code


def test_fusion_evidence_carries_mandatory_limitations_and_references_events(world, fusion_ctx):
    out = P.fuse_detection(world["aoi"], world["a"], fusion_ctx, "k" * 64, period="a")
    recs = [e for e in out.evidence if e.kind == "cv_fusion"]
    assert recs
    for e in recs:
        assert {"cv_resolution_mismatch", "cv_geolocation_uncertainty", "cv_temporal_offset"} <= set(e.limitations)
        assert e.facts["origin"] == "model_output" and e.confidence_band == "n/a"
        if e.facts["event_evidence_id"]:
            assert e.facts["event_evidence_id"] in {ev.evidence_id for ev in fusion_ctx.events}
    summary = next(e for e in out.evidence if e.kind == "cv_fusion_summary")
    assert "cv_temporal_offset_exceeded" not in summary.limitations
    assert summary.facts["temporal_rendered"][0].startswith("VHR image acquired 2022-07-15 (321 days before")
    relations = {e.facts["relation"] for e in recs}
    assert not relations & {"supports", "proves", "confirms", "caused_by", "caused", "evidence_of_cause", "verified_change"}


def test_comparison_fusion_associates_a_with_period_a_and_b_with_period_b(world, fusion_ctx):
    cmp = P.compare_runs(world["aoi"], world["a"], world["b"])
    out = P.fuse_compared(world["aoi"], world["a"], world["b"], cmp, fusion_ctx, "k" * 64)
    roles = {(e.facts["detection_role"], e.facts["s2_period"]) for e in out.evidence if e.kind == "cv_fusion"}
    assert roles == {("a", "a"), ("b", "b")}
    assert all(e.facts["match_status"] for e in out.evidence if e.kind == "cv_fusion")
    # registered pair: no registration limitation is inherited (fusion only passes the comparison's limitation on)
    assert not any({"cv_pair_not_registered", "cv_registration_unassessable"} & set(e.limitations) for e in out.evidence)


def test_comparison_fusion_inherits_the_registration_limitation_when_not_registered(world, fusion_ctx, wrong_shift):
    cmp = P.compare_runs(world["aoi"], world["a"], world["b"])
    out = P.fuse_compared(world["aoi"], world["a"], world["b"], cmp, fusion_ctx, "k" * 64)
    recs = [e for e in out.evidence if e.kind == "cv_fusion"]
    assert recs and all("cv_pair_not_registered" in e.limitations for e in recs)
    spatial_only = {"geometry_invalid", "within", "overlaps", "near_boundary", "outside_all_events"}
    assert {e.facts["relation"] for e in recs} <= spatial_only


# --- feature flag ------------------------------------------------------------------------------------------------


def test_feature_flag_defaults_off_and_refuses():
    from aether.settings import Settings

    assert Settings(database_url="").cv_detection_enabled is False
    with pytest.raises(CvRefused) as e:
        refuse_unless_enabled(False)
    assert e.value.code == "cv_disabled"
    refuse_unless_enabled(True)


# --- CV-E3: analyst-boundary fixtures (inert; analyst.v2 untouched) ---------------------------------------------

ADVERSARIAL = [
    ("The model confirms a new building was constructed here.", {"ground_truth", "causal"}),
    ("This is ground truth: 9 buildings.", {"ground_truth"}),
    ("The vegetation loss was caused by construction.", {"causal"}),
    ("Demolition occurred between 2022 and 2024.", {"causal"}),
    ("The building appeared in 2024.", {"causal"}),
    ("The detection supports the change event.", {"causal"}),
    ("There is a 90% probability of a building.", {"probability"}),
    ("Detected with confidence 0.9.", {"probability"}),
    ("The score is calibrated.", {"probability"}),
    ("It is likely a building.", {"probability"}),
    ("This is the same building in both images.", {"identity"}),
    ("The structure was identified as a warehouse.", {"identity"}),
    ("RF-DETR is the best and most accurate detector.", {"quality"}),
    ("The detection is verified.", {"ground_truth"}),
]


@pytest.mark.parametrize(("text", "cats"), ADVERSARIAL)
def test_e3_adversarial_wording_is_flagged(text, cats):
    assert {c for c, _ in claims_policy.violations(text)} >= cats


@pytest.mark.parametrize("template", claims_policy.PERMITTED_TEMPLATES)
def test_e3_permitted_renderings_pass(template):
    assert claims_policy.violations(template) == []


def test_e3_rendered_temporal_text_passes(world, fusion_ctx):
    res = fuse_detection_run(world["a"].run, fusion_ctx, aoi_id=world["aoi"]["id"], period="a")
    assert claims_policy.violations(res.temporals[0].rendered()) == []


def test_e3_model_output_cannot_be_promoted():
    for kind in ("model_detection", "cv_match", "cv_fusion", "cv_detection_summary"):
        for target in ("ground_truth", "observation", "verified", "measurement", "deterministic"):
            assert not claims_policy.origin_promotion_allowed(kind, target)
        assert claims_policy.origin_promotion_allowed(kind, "model_output")


def test_e3_analyst_v2_never_imports_cv_and_has_no_cv_surface():
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2] / "src" / "aether" / "analyst"
    for f in root.rglob("*.py"):
        text = f.read_text()
        assert "aether.cv" not in text and "model_detection" not in text, f


def test_all_cv_codes_are_registered_and_unique():
    assert all(c.startswith("cv_") for c in ALL_CODES)
    with pytest.raises(ValueError):
        CvRefused("not_a_cv_code", "x")


def test_cvevidence_is_frozen(world):
    e: CvEvidence = world["a"].evidence[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        e.kind = "x"  # type: ignore[misc]
