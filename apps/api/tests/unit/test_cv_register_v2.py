"""cv.register.v2 (Stage C.1): the registration gate is post-shift agreement, not the raw phase-correlation error.

The defect in v1 is pinned first: scikit-image 0.26's ``error`` (``normalization="phase"``) is 1.0 for identical,
correctly shifted and unrelated images alike, so ``error ≤ 0.30`` could never pass and carried no information.
v2 records that value as a diagnostic only. It gates on the exact integer Pearson r of the green band over jointly
valid pixels after applying the estimated whole-pixel shift. The threshold 1/2 is an untuned engineering default.
Synthetic evidence separates gross misregistration from correct registration; it does not calibrate the threshold.
CV-E4 is still required.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from skimage.registration import phase_cross_correlation

from aether.cv import match as M
from aether.cv import versions as V
from aether.cv.canonical import canonical_bytes
from aether.cv.source import admit_source
from tests import cv_world as W

N = 256  # REG_AGREEMENT_MIN_OVERLAP_PX: the smallest assessable square


@pytest.fixture(scope="module")
def aoi():
    return W.aoi_record()


@pytest.fixture(scope="module")
def img_a(aoi):
    return admit_source(W.candidate("a"), aoi["geometry"])


@pytest.fixture(scope="module")
def img_b(aoi):
    return admit_source(W.candidate("b"), aoi["geometry"])


def _b_pixels(px: np.ndarray, aoi) -> object:
    return admit_source(W.candidate("b", pixels=px), aoi["geometry"])


def _mix(weight: float) -> np.ndarray:
    """B = weight × (A content shifted by the true synthetic shift) + (1 − weight) × an unrelated texture."""
    base = W._image(7, W.SHIFT_ROWS, W.SHIFT_COLS).astype(np.float64)
    other = W._image(99, 0, 0).astype(np.float64)
    return np.clip(np.rint(weight * base + (1 - weight) * other), 0, 255).astype(np.uint8)


def _stub(monkeypatch, shift: tuple[float, float], error: float = 0.0) -> None:
    """Explicitly labelled estimator stub: replaces only skimage's return value; every gate runs unchanged."""
    monkeypatch.setattr(M, "phase_cross_correlation", lambda a, b, **kw: (np.array(shift), error, 0.0))


# --- 1. the v1 defect (diagnostic evidence) ----------------------------------------------------------------------


def test_raw_pcc_error_is_one_for_identical_shifted_and_unrelated_inputs(img_a, img_b):
    """Why v1's ``error ≤ 0.30`` was unusable: the value does not discriminate at all."""
    a = np.asarray(img_a.rgb[1], dtype=np.float64)
    b = np.asarray(img_b.rgb[1], dtype=np.float64)
    unrelated = np.asarray(W._image(99, 0, 0)[1, : a.shape[0], : a.shape[1]], dtype=np.float64)
    for other in (a, b, unrelated):
        _, error, _ = phase_cross_correlation(a, other, upsample_factor=V.REG_UPSAMPLE_FACTOR)
        assert error == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("error", [0.0, 0.3, 1.0, 1e6, float("nan")])
def test_raw_error_never_gates_and_is_recorded_as_diagnostic(monkeypatch, img_a, img_b, error):
    _stub(monkeypatch, (-2.0, -3.0), error)
    reg = M.register_pair(img_a, img_b)
    assert reg.status == "registered"
    assert reg.error == (None if math.isnan(error) else error)  # non-finite → null, never a refusal
    c = reg.canonical()
    assert c["error_role"] == "diagnostic_only" and c["contract"] == "cv.register.v2"


def test_v1_error_parameter_is_gone_and_versions_are_bumped():
    params = V.match_parameters()
    assert "reg_max_error" not in params and not hasattr(V, "REG_MAX_ERROR")
    assert params["reg_min_agreement"] == "1/2" and params["reg_agreement_min_support"] == "4/5"
    assert params["reg_agreement_min_overlap_px"] == N and params["untuned"] is True
    assert (V.MATCH_VERSION, V.REGISTER_VERSION) == ("cv.match.v2", "cv.register.v2")


# --- 2. positive cases ---------------------------------------------------------------------------------------------


def test_known_synthetic_shift_is_recovered_and_post_shift_agreement_passes(img_a, img_b):
    reg = M.register_pair(img_a, img_b)
    assert reg.status == "registered" and reg.reason is None
    assert reg.displacement_m == pytest.approx((1.8, -1.2), abs=1e-9)  # true (+3 cols, +2 rows) at 0.6 m
    assert reg.translation_mm == (-1800, 1200)
    agr = reg.agreement
    assert agr is not None and agr.status == "pass"
    assert agr.integer_shift_px == (2, 3) and agr.r == 1.0
    assert agr.overlap_px == (562, 563) and agr.support_px == 562 * 563


def test_correctly_aligned_pair_passes_with_zero_shift(aoi, img_a):
    same = admit_source(W.candidate("a", acquisition=W.DATE_B, item_id="synthetic:cv-world-a2"), aoi["geometry"])
    reg = M.register_pair(img_a, same)
    assert reg.status == "registered" and reg.shift_m == 0.0 and reg.translation_mm == (0, 0)
    assert reg.agreement is not None and reg.agreement.r == 1.0 and reg.agreement.integer_shift_px == (0, 0)


def test_nodata_is_excluded_from_support_not_filled(aoi, img_a):
    b = admit_source(W.candidate("b", nodata_patch=True), aoi["geometry"])
    reg = M.register_pair(img_a, b)
    assert reg.status == "registered" and reg.agreement is not None
    assert reg.agreement.support_px == 562 * 563 - 70 * 70 and reg.agreement.r == 1.0


# --- 3. negative cases ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("shift", "r_max"), [((-7.0, -8.0), 0.25), ((2.0, 3.0), 0.24), ((-12.0, -13.0), 0.0)])
def test_deliberately_incorrect_shift_within_bound_fails_agreement(monkeypatch, img_a, img_b, shift, r_max):
    _stub(monkeypatch, shift)
    reg = M.register_pair(img_a, img_b)
    assert reg.shift_m is not None and reg.shift_m <= V.REG_MAX_SHIFT_M
    assert reg.status == "failed" and reg.reason == "agreement_below_threshold"
    assert reg.translation_mm == (0, 0) and reg.limitation == "cv_pair_not_registered"
    assert reg.agreement is not None and reg.agreement.r is not None and reg.agreement.r < r_max


def test_shift_beyond_bound_fails_before_agreement(monkeypatch, img_a, img_b):
    _stub(monkeypatch, (-20.0, -3.0))  # 12.1 m > 12 m
    reg = M.register_pair(img_a, img_b)
    assert reg.status == "failed" and reg.reason == "shift_exceeds_bound" and reg.agreement is None


@pytest.mark.parametrize("seed", [8, 13, 42, 99, 123, 2024])
def test_unrelated_images_never_register(aoi, img_a, seed):
    reg = M.register_pair(img_a, admit_source(W.candidate("b", seed=seed), aoi["geometry"]))
    assert reg.status != "registered" and reg.translation_mm == (0, 0)


@pytest.mark.parametrize(("weight", "status"), [(0.4, "registered"), (0.3, "failed"), (0.2, "failed")])
def test_poorly_matching_pair_fails_on_agreement_although_the_shift_is_found(aoi, img_a, weight, status):
    """Real estimator: the shift is still recovered, but agreement falls with the unrelated share (gate ≠ shift)."""
    reg = M.register_pair(img_a, _b_pixels(_mix(weight), aoi))
    assert reg.agreement is not None and reg.agreement.integer_shift_px == (2, 3)
    assert reg.status == status
    if status == "failed":
        assert reg.reason == "agreement_below_threshold"


def test_registration_reasons_are_from_the_closed_set(monkeypatch, aoi, img_a, img_b):
    seen = {M.register_pair(img_a, admit_source(W.candidate("b", seed=8), aoi["geometry"])).reason}
    _stub(monkeypatch, (-7.0, -8.0))
    seen.add(M.register_pair(img_a, img_b).reason)
    assert seen <= set(M.REGISTRATION_REASONS)
    assert set(M.FAILED_REASONS).isdisjoint(M.UNASSESSABLE_REASONS)


# --- 4. support, degeneracy, non-finite (pure gate) ------------------------------------------------------------------


def _texture(n: int = N, seed: int = 3) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=(n, n), dtype=np.int64).astype(np.uint8)


def _ones(shape: tuple[int, int]) -> np.ndarray:
    return np.ones(shape, dtype=bool)


def test_overlap_smaller_than_minimum_is_insufficient_support():
    a = _texture(N + 10)
    agr = M.assess_agreement(a, _ones(a.shape), a, _ones(a.shape), (11, 0))  # overlap 255 rows
    assert (agr.status, agr.reason, agr.overlap_px) == ("unassessable", "agreement_support_insufficient", (N - 1, N + 10))


def test_support_fraction_boundary_is_exact():
    a = _texture()
    valid = _ones(a.shape)
    flat = valid.reshape(-1)
    k = N * N // 5  # invalidating exactly 20 % leaves exactly 4/5 → assessable
    flat[:k] = False
    assert M.assess_agreement(a, valid, a, _ones(a.shape), (0, 0)).status == "pass"
    flat[k] = False  # one more pixel → below 4/5
    agr = M.assess_agreement(a, valid, a, _ones(a.shape), (0, 0))
    assert (agr.status, agr.reason, agr.support_px) == ("unassessable", "agreement_support_insufficient", N * N - k - 1)


def test_constant_image_is_unassessable_never_a_pass():
    a = _texture()
    c = np.full_like(a, 120)
    for x, y in ((a, c), (c, a), (c, c)):
        agr = M.assess_agreement(x, _ones(x.shape), y, _ones(y.shape), (0, 0))
        assert (agr.status, agr.reason, agr.r) == ("unassessable", "agreement_no_texture", None)


def test_near_constant_images_with_independent_noise_fail():
    rng = np.random.default_rng(5)
    a = (120 + rng.integers(-1, 2, size=(N, N))).astype(np.uint8)
    b = (120 + rng.integers(-1, 2, size=(N, N))).astype(np.uint8)
    agr = M.assess_agreement(a, _ones(a.shape), b, _ones(b.shape), (0, 0))
    assert agr.status == "fail" and agr.r is not None and abs(agr.r) < 0.05


def test_non_finite_pixels_are_excluded_from_support_deterministically():
    a = _texture().astype(np.float64)
    b = a.copy()
    b[:10, :] = np.nan
    b[10, :5] = np.inf
    agr = M.assess_agreement(a, _ones(a.shape), b, _ones(b.shape), (0, 0))
    assert agr.status == "pass" and agr.r == 1.0 and agr.support_px == N * N - 10 * N - 5
    b[: N // 4, :] = np.nan  # > 20 % non-finite → insufficient support, not an error and not a pass
    agr = M.assess_agreement(a, _ones(a.shape), b, _ones(b.shape), (0, 0))
    assert (agr.status, agr.reason) == ("unassessable", "agreement_support_insufficient")


@pytest.mark.parametrize("bad", [0.5, -1.0, 70000.0])
def test_non_integer_or_out_of_range_values_are_refused(bad):
    a = _texture().astype(np.float64)
    b = a.copy()
    b[0, 0] = bad
    agr = M.assess_agreement(a, _ones(a.shape), b, _ones(b.shape), (0, 0))
    assert (agr.status, agr.reason) == ("unassessable", "agreement_input_invalid")


# --- 5. threshold exactness ------------------------------------------------------------------------------------------

_X = np.array([1, 1, 1, 1, -1, -1, -1, -1])  # zero mean, |x|² = 8


def _pair(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """a = 100 + x, b = 100 + x + y with y ⊥ x, zero mean: r = |x| / sqrt(|x|² + |y|²) exactly."""
    assert int(y.sum()) == 0 and int(y @ _X) == 0
    a = np.tile(100 + _X, (N, N // 8)).astype(np.uint8)
    b = np.tile(100 + _X + y, (N, N // 8)).astype(np.uint8)
    return a, b


@pytest.mark.parametrize(
    ("y", "status", "r"),
    [
        (np.array([2, -2, 2, -2, 2, -2, 0, 0]), "pass", 0.5),  # |y|² = 24 → r = sqrt(8/32) = 1/2 exactly
        (np.array([2, -2, 2, -2, 1, -1, 1, -1]), "pass", round(math.sqrt(8 / 28), 6)),  # just above
        (np.array([2, -2, 2, -2, 2, -2, 2, -2]), "fail", round(math.sqrt(8 / 40), 6)),  # just below
    ],
)
def test_metric_at_just_above_and_just_below_threshold(y, status, r):
    a, b = _pair(y)
    agr = M.assess_agreement(a, _ones(a.shape), b, _ones(b.shape), (0, 0))
    assert agr.status == status and agr.r == r


def test_exact_integer_decision_at_the_boundary():
    # num / sqrt(den_a · den_b) vs 1/2  ⇔  4 · num² vs den_a · den_b
    assert M.meets_threshold(5, 10, 10)  # 100 ≥ 100: exactly 1/2 passes
    assert not M.meets_threshold(5, 10, 11)  # 100 < 110
    assert M.meets_threshold(5, 9, 11)  # 100 ≥ 99
    assert not M.meets_threshold(-5, 10, 10)  # negative correlation never passes
    big = 10**20  # Python ints: no overflow, no float rounding in the decision
    assert M.meets_threshold(big, 4 * big, big) and not M.meets_threshold(big, 4 * big + 1, big)


# --- 6. reproducibility --------------------------------------------------------------------------------------------


def test_registration_output_is_byte_identical_across_repeats(aoi, img_a, img_b):
    outs = [canonical_bytes(M.register_pair(img_a, img_b).canonical()) for _ in range(3)]
    b2 = admit_source(W.candidate("b"), aoi["geometry"])  # freshly admitted inputs
    outs.append(canonical_bytes(M.register_pair(img_a, b2).canonical()))
    assert len(set(outs)) == 1
    doc = json.loads(outs[0])
    assert doc["agreement"] == {
        "metric": "pearson_r.green.int_shift.v1",
        "status": "pass",
        "reason": None,
        "r": 1.0,
        "threshold": "1/2",
        "integer_shift_px": [2, 3],
        "overlap_px": [562, 563],
        "support_px": 316406,
    }


def test_failure_output_is_byte_identical_across_repeats(monkeypatch, aoi, img_a):
    b = _b_pixels(_mix(0.3), aoi)
    outs = {canonical_bytes(M.register_pair(img_a, b).canonical()) for _ in range(3)}
    assert len(outs) == 1
    doc = json.loads(next(iter(outs)))
    assert (doc["status"], doc["reason"], doc["agreement"]["status"]) == ("failed", "agreement_below_threshold", "fail")
