"""A/B registration and deterministic one-to-one matching (``cv.match.v2`` incl. ``cv.register.v2``).

The output is detection bookkeeping only. "Only in A" means *not detected in B at the reporting threshold*; it
never means removed, demolished or absent, and no status asserts real-world change. A failed or unassessable
registration never yields ``present_in_both``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from typing import Any, Final

import numpy as np
from pyproj import Transformer
from shapely import STRtree
from shapely.geometry import box as shp_box
from skimage.registration import phase_cross_correlation

from aether.cv import versions as V
from aether.cv.canonical import canonical_bytes, content_id, sha256_hex
from aether.cv.errors import CvRefused
from aether.cv.postprocess import Detection, DetectionRun, map_box_mm
from aether.cv.registry import MATCH_STATUSES
from aether.cv.source import SourceImage

Box = tuple[int, int, int, int]  # minx, miny, maxx, maxy in integer millimetres


# Closed reason sets (cv.register.v2 §3.4). ``reason`` is None exactly when the pair is registered.
UNASSESSABLE_REASONS: Final = (
    "crs_or_gsd_differs",
    "window_too_small",
    "valid_fraction_too_low",
    "no_texture",
    "estimator_error",
    "estimator_non_finite",
    "agreement_support_insufficient",
    "agreement_input_invalid",
    "agreement_no_texture",
    "agreement_non_finite",
)
FAILED_REASONS: Final = ("shift_exceeds_bound", "agreement_below_threshold")
REGISTRATION_REASONS: Final = UNASSESSABLE_REASONS + FAILED_REASONS
_INT_MAX: Final = 1 << 16  # integer-valued inputs only (cv.source dtype is uint8); larger values are refused


@dataclass(frozen=True)
class Agreement:
    """Post-registration agreement (cv.register.v2 §3.3): Pearson r of the green band over jointly valid pixels.

    ``status`` is ``pass`` | ``fail`` | ``unassessable``. The pass/fail decision is exact integer arithmetic;
    ``r`` is the correctly rounded float of the same exact quantity, rounded to 6 decimals, and is only recorded.
    """

    status: str
    reason: str | None
    r: float | None
    integer_shift_px: tuple[int, int]  # registered B(p) = B(p + shift), window pixels (row, col)
    overlap_px: tuple[int, int]
    support_px: int

    def canonical(self) -> dict[str, Any]:
        return {
            "metric": V.REG_AGREEMENT_METRIC,
            "status": self.status,
            "reason": self.reason,
            "r": self.r,
            "threshold": str(V.REG_MIN_AGREEMENT),
            "integer_shift_px": list(self.integer_shift_px),
            "overlap_px": list(self.overlap_px),
            "support_px": self.support_px,
        }


def meets_threshold(num: int, den_a: int, den_b: int, tau: Fraction = V.REG_MIN_AGREEMENT) -> bool:
    """Exact test of ``num / sqrt(den_a · den_b) ≥ tau`` for tau ≥ 0 and positive denominators."""
    if num < 0:
        return False
    return tau.denominator**2 * num * num >= tau.numerator**2 * den_a * den_b


def assess_agreement(
    win_a: np.ndarray, valid_a: np.ndarray, win_b: np.ndarray, valid_b: np.ndarray, shift_px: tuple[int, int]
) -> Agreement:
    """Pearson r between A and B moved by a whole-pixel shift, over pixels valid in both (no resampling, no fill).

    - Non-finite pixels are treated as invalid (excluded from support), never as values.
    - Support: the post-shift overlap must be ≥ ``REG_AGREEMENT_MIN_OVERLAP_PX`` in each dimension and its jointly
      valid fraction ≥ ``REG_AGREEMENT_MIN_SUPPORT`` (exact rational test).
    - Remaining values must be integers in [0, 65536); otherwise ``agreement_input_invalid``.
    - A constant image over the support (zero variance) is ``agreement_no_texture``, never a pass.
    """
    sr, sc = shift_px
    h, w = win_a.shape
    r0, r1, c0, c1 = max(0, -sr), min(h, h - sr), max(0, -sc), min(w, w - sc)
    overlap = (max(0, r1 - r0), max(0, c1 - c0))
    if overlap[0] < V.REG_AGREEMENT_MIN_OVERLAP_PX or overlap[1] < V.REG_AGREEMENT_MIN_OVERLAP_PX:
        return Agreement("unassessable", "agreement_support_insufficient", None, shift_px, overlap, 0)
    a = win_a[r0:r1, c0:c1]
    b = win_b[r0 + sr : r1 + sr, c0 + sc : c1 + sc]
    joint = valid_a[r0:r1, c0:c1] & valid_b[r0 + sr : r1 + sr, c0 + sc : c1 + sc]
    if np.issubdtype(a.dtype, np.floating) or np.issubdtype(b.dtype, np.floating):
        with np.errstate(invalid="ignore"):
            joint = joint & np.isfinite(a) & np.isfinite(b)
    n = int(joint.sum())
    if V.REG_AGREEMENT_MIN_SUPPORT.denominator * n < V.REG_AGREEMENT_MIN_SUPPORT.numerator * overlap[0] * overlap[1]:
        return Agreement("unassessable", "agreement_support_insufficient", None, shift_px, overlap, n)
    va, vb = a[joint], b[joint]
    if not all(bool(np.all(v >= 0)) and bool(np.all(v < _INT_MAX)) and bool(np.all(np.floor(v) == v)) for v in (va, vb)):
        return Agreement("unassessable", "agreement_input_invalid", None, shift_px, overlap, n)
    ia, ib = va.astype(np.int64), vb.astype(np.int64)
    sa, sb = int(ia.sum()), int(ib.sum())
    saa, sbb, sab = int((ia * ia).sum()), int((ib * ib).sum()), int((ia * ib).sum())
    num = n * sab - sa * sb
    den_a, den_b = n * saa - sa * sa, n * sbb - sb * sb
    if den_a == 0 or den_b == 0:
        return Agreement("unassessable", "agreement_no_texture", None, shift_px, overlap, n)
    r = num / math.sqrt(den_a * den_b)
    if not math.isfinite(r):
        return Agreement("unassessable", "agreement_non_finite", None, shift_px, overlap, n)
    status = "pass" if meets_threshold(num, den_a, den_b) else "fail"
    return Agreement(status, None if status == "pass" else "agreement_below_threshold", round(r, 6), shift_px, overlap, n)


@dataclass(frozen=True)
class Registration:
    status: str  # registered | failed | unassessable
    reason: str | None  # one of REGISTRATION_REASONS, None when registered
    shift_m: float | None
    error: float | None  # raw phase-correlation error: recorded diagnostic only, never gates (v2)
    displacement_m: tuple[float, float] | None  # D_m (x, y): B content relative to A
    translation_mm: tuple[int, int]  # applied to B geometries (−D_m) when registered, else (0, 0)
    window_px: tuple[int, int] | None
    valid_fraction: float | None
    agreement: Agreement | None = None

    @property
    def limitation(self) -> str | None:
        return {"failed": "cv_pair_not_registered", "unassessable": "cv_registration_unassessable"}.get(self.status)

    def canonical(self) -> dict[str, Any]:
        return {
            "contract": V.REGISTER_VERSION,
            "status": self.status,
            "reason": self.reason,
            "shift_m": self.shift_m,
            "error": self.error,
            "error_role": "diagnostic_only",
            "displacement_m": list(self.displacement_m) if self.displacement_m else None,
            "translation_mm": list(self.translation_mm),
            "window_px": list(self.window_px) if self.window_px else None,
            "valid_fraction": self.valid_fraction,
            "agreement": self.agreement.canonical() if self.agreement else None,
        }


def _unassessable(reason: str, **kw: Any) -> Registration:
    return Registration(
        "unassessable",
        reason,
        kw.get("shift_m"),
        kw.get("error"),
        kw.get("dm"),
        (0, 0),
        kw.get("window"),
        kw.get("vf"),
        kw.get("agreement"),
    )


def _valid(img: SourceImage) -> np.ndarray:
    if img.nodata is None:
        return np.ones(img.rgb.shape[1:], dtype=bool)
    return ~np.all(img.rgb == img.nodata, axis=0)


def register_pair(a: SourceImage, b: SourceImage) -> Registration:
    """Translation-only phase correlation, then a post-shift agreement gate (cv.register.v2 §3)."""
    if a.crs_epsg != b.crs_epsg or abs(a.gsd_x - b.gsd_x) > 0.01 or abs(a.gsd_y - b.gsd_y) > 0.01:
        return _unassessable("crs_or_gsd_differs")
    ga, _, ca, _, ea, fa = a.transform
    _, _, cb, _, _, fb = b.transform
    off = ((fb - fa) / ea, (cb - ca) / ga)  # B origin in A pixels (row, col)
    k = (round(off[0]), round(off[1]))
    o_res = (off[0] - k[0], off[1] - k[1])
    r0, r1 = max(0, k[0]), min(a.height, k[0] + b.height)
    c0, c1 = max(0, k[1]), min(a.width, k[1] + b.width)
    window = (max(0, r1 - r0), max(0, c1 - c0))
    if window[0] < V.REG_MIN_WINDOW_PX or window[1] < V.REG_MIN_WINDOW_PX:
        return _unassessable("window_too_small", window=window)
    va = _valid(a)[r0:r1, c0:c1]
    vb = _valid(b)[r0 - k[0] : r1 - k[0], c0 - k[1] : c1 - k[1]]
    joint = va & vb
    vf = float(joint.mean())
    if vf < V.REG_MIN_VALID_FRACTION:
        return _unassessable("valid_fraction_too_low", window=window, vf=vf)
    raw_a = a.rgb[1, r0:r1, c0:c1]
    raw_b = b.rgb[1, r0 - k[0] : r1 - k[0], c0 - k[1] : c1 - k[1]]
    # The median-filled float copies exist only for the estimator (as Phase 2 C-01); the gate uses raw pixels.
    win_a = np.array(raw_a, dtype=np.float64)
    win_b = np.array(raw_b, dtype=np.float64)
    win_a[~joint] = float(np.median(win_a[joint]))
    win_b[~joint] = float(np.median(win_b[joint]))
    if float(win_a.std()) == 0.0 or float(win_b.std()) == 0.0:
        return _unassessable("no_texture", window=window, vf=vf)
    try:
        shift, error, _ = phase_cross_correlation(win_a, win_b, upsample_factor=V.REG_UPSAMPLE_FACTOR)
    except Exception:
        return _unassessable("estimator_error", window=window, vf=vf)
    delta_win = (-float(shift[0]), -float(shift[1]))  # B content displacement in window pixels
    d_row, d_col = delta_win[0] + o_res[0], delta_win[1] + o_res[1]
    dm = (d_col * a.gsd_x, -d_row * a.gsd_y)
    shift_m = math.hypot(*dm)
    err = float(error) if math.isfinite(float(error)) else None  # diagnostic: never gates, null if non-finite
    if not math.isfinite(shift_m):
        return _unassessable("estimator_non_finite", error=err, window=window, vf=vf)
    if shift_m > V.REG_MAX_SHIFT_M:
        return Registration("failed", "shift_exceeds_bound", shift_m, err, dm, (0, 0), window, vf, None)
    s_int = (round(delta_win[0]), round(delta_win[1]))  # half-to-even; whole pixels, no resampling
    agr = assess_agreement(raw_a, va, raw_b, vb, s_int)
    if agr.status == "unassessable":
        assert agr.reason is not None
        return _unassessable(agr.reason, shift_m=shift_m, error=err, dm=dm, window=window, vf=vf, agreement=agr)
    if agr.status == "fail":
        return Registration("failed", "agreement_below_threshold", shift_m, err, dm, (0, 0), window, vf, agr)
    return Registration("registered", None, shift_m, err, dm, (-round(dm[0] * 1000), -round(dm[1] * 1000)), window, vf, agr)


@dataclass(frozen=True)
class MatchRecord:
    match_id: str
    status: str
    cls: str
    det_a: Detection | None
    det_b: Detection | None
    iou: Fraction | None
    centroid_distance_m: float | None

    def canonical(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "status": self.status,
            "class": self.cls,
            "detection_id_a": self.det_a.detection_id if self.det_a else None,
            "detection_id_b": self.det_b.detection_id if self.det_b else None,
            "iou": None if self.iou is None else f"{self.iou.numerator}/{self.iou.denominator}",
            "centroid_distance_m": self.centroid_distance_m,
        }


@dataclass(frozen=True)
class ComparisonResult:
    run_a: DetectionRun
    run_b: DetectionRun
    registration: Registration
    records: tuple[MatchRecord, ...]

    def canonical(self) -> dict[str, Any]:
        return {
            "contract": V.MATCH_VERSION,
            "versions": dict(V.VERSIONS),
            "parameters": V.match_parameters(),
            "inputs": {
                "detections_sha256_a": self.run_a.detections_sha256,
                "detections_sha256_b": self.run_b.detections_sha256,
                "acquisition_date_a": self.run_a.image.acquisition_date.isoformat(),
                "acquisition_date_b": self.run_b.image.acquisition_date.isoformat(),
            },
            "registration": self.registration.canonical(),
            "outcome": "ok",
            "records": [r.canonical() for r in self.records],
        }

    @cached_property
    def canonical_bytes(self) -> bytes:
        return canonical_bytes(self.canonical())

    @property
    def matches_sha256(self) -> str:
        return sha256_hex(self.canonical_bytes)

    def status_counts(self) -> dict[tuple[str, str], int]:
        out: dict[tuple[str, str], int] = {}
        for r in self.records:
            out[(r.status, r.cls)] = out.get((r.status, r.cls), 0) + 1
        return out


def _shift(b: Box, t: tuple[int, int]) -> Box:
    return (b[0] + t[0], b[1] + t[1], b[2] + t[0], b[3] + t[1])


def _iou(a: Box, b: Box) -> Fraction:
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return Fraction(0)
    inter = ix * iy
    return Fraction(inter, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _dist4(a: Box, b: Box) -> int:
    """4 × squared centroid distance in mm² (doubled centres keep everything integral)."""
    return (a[0] + a[2] - b[0] - b[2]) ** 2 + (a[1] + a[3] - b[1] - b[3]) ** 2


def _criterion(a: Box, b: Box, d_mm: int) -> tuple[bool, Fraction, int]:
    iou, d4 = _iou(a, b), _dist4(a, b)
    return (iou >= V.TAU_POSSIBLE or d4 <= 4 * d_mm * d_mm), iou, d4


def _near(tree: STRtree | None, q: Box, d_mm: int) -> list[int]:
    """Indices of boxes whose envelope lies within ``d_mm`` of ``q`` (superset; exact tests follow)."""
    if tree is None:
        return []
    hits = tree.query(shp_box(q[0] - d_mm, q[1] - d_mm, q[2] + d_mm, q[3] + d_mm))
    return sorted(int(i) for i in hits)


def _to_frame(run_from: DetectionRun, run_to: DetectionRun) -> Transformer | None:
    if run_from.image.crs_epsg == run_to.image.crs_epsg:
        return None
    return Transformer.from_crs(f"EPSG:{run_from.image.crs_epsg}", f"EPSG:{run_to.image.crs_epsg}", always_xy=True)


def _box_in(t: Transformer | None, b: Box) -> Box:
    """A box moved into another CRS: transformed corners → envelope, rounded to mm (match §4 clarification)."""
    if t is None:
        return b
    xs, ys = t.transform(
        [b[0] / 1000, b[2] / 1000, b[2] / 1000, b[0] / 1000], [b[1] / 1000, b[1] / 1000, b[3] / 1000, b[3] / 1000]
    )
    return (round(min(xs) * 1000), round(min(ys) * 1000), round(max(xs) * 1000), round(max(ys) * 1000))


def _point_in(t: Transformer | None, x_mm: float, y_mm: float) -> tuple[float, float]:
    if t is None:
        return x_mm, y_mm
    x, y = t.transform(x_mm / 1000, y_mm / 1000)
    return x * 1000, y * 1000


def _inspected_at(run: DetectionRun, x_mm: float, y_mm: float) -> bool:
    a, _, c, _, e, f = run.image.transform
    col = math.floor((x_mm / 1000 - c) / a)
    row = math.floor((y_mm / 1000 - f) / e)
    if not (0 <= row < run.image.height and 0 <= col < run.image.width):
        return False
    return bool(run.inspected[row, col])


def check_comparable(run_a: DetectionRun, run_b: DetectionRun, aoi_id_a: str, aoi_id_b: str) -> None:
    """Match §1 preconditions. Each failure has exactly one code."""
    if aoi_id_a != aoi_id_b:
        raise CvRefused("cv_compare_aoi_mismatch", "both detection runs must reference the same AOI")
    if not run_a.image.acquisition_date < run_b.image.acquisition_date:
        raise CvRefused("cv_compare_order_invalid", "image A must be acquired strictly before image B")
    ia, ib = run_a.inference.identity.as_dict(), run_b.inference.identity.as_dict()
    if ia != ib or run_a.canonical()["parameters"] != run_b.canonical()["parameters"]:
        raise CvRefused("cv_compare_model_mismatch", "both runs must use the identical model, contracts and parameters")
    if run_a.outcome != "ok" or run_b.outcome != "ok":
        raise CvRefused("cv_compare_input_not_ok", "both detection runs must have outcome ok")


def compare(run_a: DetectionRun, run_b: DetectionRun, *, aoi_id_a: str, aoi_id_b: str) -> ComparisonResult:
    check_comparable(run_a, run_b, aoi_id_a, aoi_id_b)
    reg = register_pair(run_a.image, run_b.image)
    t = reg.translation_mm
    d_mm = V.D_REGISTERED_MM if reg.status == "registered" else V.D_UNREGISTERED_MM
    a_rep, b_rep = run_a.reported, run_b.reported
    t_ba, t_ab = _to_frame(run_b, run_a), _to_frame(run_a, run_b)
    a_box = [map_box_mm(run_a.image, d) for d in a_rep]
    b_box = [_shift(_box_in(t_ba, map_box_mm(run_b.image, d)), t) for d in b_rep]
    cands: list[tuple[Fraction, int, str, str, int, int]] = []
    tree = STRtree([shp_box(*b) for b in b_box]) if b_box else None
    for i, (da, ba) in enumerate(zip(a_rep, a_box, strict=True)):
        for j in _near(tree, ba, d_mm):
            db = b_rep[j]
            if db.cls != da.cls:
                continue
            ok, iou, d4 = _criterion(ba, b_box[j], d_mm)
            if ok:
                cands.append((iou, d4, da.detection_id, db.detection_id, i, j))
    cands.sort(key=lambda c: (-c[0], c[1], c[2], c[3]))
    used_a: set[int] = set()
    used_b: set[int] = set()
    sa, sb = run_a.detections_sha256, run_b.detections_sha256
    records: list[MatchRecord] = []

    def rec(
        status: str, cls: str, da: Detection | None, db: Detection | None, iou: Fraction | None, d4: int | None
    ) -> MatchRecord:
        mid = content_id(
            "mat", [V.MATCH_VERSION, sa, sb, status, da.detection_id if da else None, db.detection_id if db else None]
        )
        dist = None if d4 is None else round(math.sqrt(d4) / 2 / 1000, 3)
        return MatchRecord(mid, status, cls, da, db, iou, dist)

    for iou, d4, _, _, i, j in cands:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        status = "present_in_both" if reg.status == "registered" and iou >= V.TAU_MATCH else "possible_match"
        records.append(rec(status, a_rep[i].cls, a_rep[i], b_rep[j], iou, d4))
    # unmatched A: test against B coverage and B low-score detections (A geometry moved into B's frame: −t)
    b_low = run_b.retained_low
    b_low_box = [_shift(_box_in(t_ba, map_box_mm(run_b.image, d)), t) for d in b_low]
    for i, da in enumerate(a_rep):
        if i in used_a:
            continue
        ba = a_box[i]
        cx, cy = _point_in(t_ab, (ba[0] + ba[2]) / 2 - t[0], (ba[1] + ba[3]) / 2 - t[1])
        if not _inspected_at(run_b, cx, cy):
            records.append(rec("outside_counterpart_coverage", da.cls, da, None, None, None))
        elif any(dl.cls == da.cls and _criterion(ba, b_low_box[k], d_mm)[0] for k, dl in enumerate(b_low)):
            records.append(rec("unmatched_low_score_counterpart", da.cls, da, None, None, None))
        else:
            records.append(rec("present_in_A_only", da.cls, da, None, None, None))
    a_low = run_a.retained_low
    a_low_box = [map_box_mm(run_a.image, d) for d in a_low]
    for j, db in enumerate(b_rep):
        if j in used_b:
            continue
        bb = b_box[j]  # already in A's frame
        cx, cy = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
        if not _inspected_at(run_a, cx, cy):
            records.append(rec("outside_counterpart_coverage", db.cls, None, db, None, None))
        elif any(dl.cls == db.cls and _criterion(bb, a_low_box[k], d_mm)[0] for k, dl in enumerate(a_low)):
            records.append(rec("unmatched_low_score_counterpart", db.cls, None, db, None, None))
        else:
            records.append(rec("present_in_B_only", db.cls, None, db, None, None))
    order = {s: i for i, s in enumerate(MATCH_STATUSES)}
    records.sort(
        key=lambda r: (
            order[r.status],
            r.cls,
            r.det_a.detection_id if r.det_a else "~",
            r.det_b.detection_id if r.det_b else "~",
        )
    )
    return ComparisonResult(run_a, run_b, reg, tuple(records))


def provenance_steps(result: ComparisonResult) -> list[dict[str, Any]]:
    return [
        {"kind": "cv_registration", **result.registration.canonical()},
        {
            "kind": "cv_matching",
            "contract": V.MATCH_VERSION,
            "parameters": V.match_parameters(),
            "matches_sha256": result.matches_sha256,
            "record_count": len(result.records),
        },
    ]
