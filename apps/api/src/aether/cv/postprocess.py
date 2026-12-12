"""Deterministic postprocessing (``cv.postprocess.v1``): raw tile records → canonical detection list.

All comparisons after quantisation are on integers or exact rationals. Every dropped record is counted under the
first step that removed it. Output order and IDs are content-derived. No random UUIDs and no timestamps are used.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Final

import numpy as np
from pyproj import Transformer
from shapely.geometry import Polygon

from aether.cv import versions as V
from aether.cv.canonical import canonical_bytes, content_id, sha256_hex
from aether.cv.detector import ACTIVE_CLASSES, InferenceResult, RawDetection, TileKey, core_bounds
from aether.cv.errors import CvRefused
from aether.cv.source import SourceImage, pixel_area_m2

DROP_REASONS: Final = (
    "non_finite",
    "malformed",
    "degenerate",
    "outside_core",
    "out_of_vocabulary",
    "inactive_class",
    "below_floor",
    "too_small",
    "not_inspectable",
    "suppressed",
)
FLAG_NAMES: Final = ("aoi_boundary", "tile_edge", "window_edge")
TIERS: Final = ("reported", "retained_low")


@dataclass(frozen=True)
class Detection:
    detection_id: str
    cls: str
    xmin_q: int
    ymin_q: int
    xmax_q: int
    ymax_q: int
    score_q: int
    tier: str
    flags: tuple[str, ...]
    tile: TileKey
    query_index: int

    @property
    def score(self) -> float:
        return self.score_q / V.SCORE_Q

    def canonical(self) -> dict[str, Any]:
        return {
            "detection_id": self.detection_id,
            "class": self.cls,
            "xmin_q": self.xmin_q,
            "ymin_q": self.ymin_q,
            "xmax_q": self.xmax_q,
            "ymax_q": self.ymax_q,
            "score_q": self.score_q,
            "tier": self.tier,
            "flags": list(self.flags),
        }


def map_box_mm(image: SourceImage, d: Detection) -> tuple[int, int, int, int]:
    """Native-CRS box in integer millimetres: (minx, miny, maxx, maxy)."""
    a, _, c, _, e, f = image.transform
    x0 = c + a * (d.xmin_q / V.COORD_Q)
    x1 = c + a * (d.xmax_q / V.COORD_Q)
    y_top = f + e * (d.ymin_q / V.COORD_Q)
    y_bot = f + e * (d.ymax_q / V.COORD_Q)
    return round(x0 * 1000), round(y_bot * 1000), round(x1 * 1000), round(y_top * 1000)


def native_polygon(image: SourceImage, d: Detection) -> Polygon:
    """Axis-aligned box in the source CRS, counter-clockwise from (xmin, ymin), coordinates rounded to 1 mm."""
    x0, y0, x1, y1 = (v / 1000 for v in map_box_mm(image, d))
    return Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])


@dataclass(frozen=True)
class DisplayGeometry:
    geojson: dict[str, Any]
    operation: str
    ballpark: bool


def to_4326(image: SourceImage) -> Transformer:
    return Transformer.from_crs(f"EPSG:{image.crs_epsg}", "EPSG:4326", always_xy=True)


def display_geometry(image: SourceImage, poly: Polygon, t: Transformer | None = None) -> DisplayGeometry:
    t = t or to_4326(image)
    ring = [[round(x, 9), round(y, 9)] for x, y in (t.transform(px, py) for px, py in poly.exterior.coords)]
    desc = t.description or ""
    return DisplayGeometry({"type": "Polygon", "coordinates": [ring]}, desc, "ballpark" in desc.lower())


def _q(v: float, scale: int) -> int:
    return round(v * scale)  # Python round: half-to-even


def iou_at_least(a: tuple[int, int, int, int], b: tuple[int, int, int, int], thr: Any) -> bool:
    """Exact ``IoU(a, b) ≥ thr`` on integer boxes (thr a Fraction); cross-multiplied, no division."""
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return False
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter * thr.denominator >= thr.numerator * union


@dataclass(frozen=True)
class _Cand:
    cls: str
    box: tuple[int, int, int, int]  # xmin_q, ymin_q, xmax_q, ymax_q (window hundredths)
    score_q: int
    tile: TileKey
    query_index: int


@dataclass(frozen=True)
class DetectionRun:
    image: SourceImage
    inference: InferenceResult
    detections: tuple[Detection, ...]  # canonical order
    drop_counts: tuple[tuple[str, int], ...]
    inspected: np.ndarray  # inspectable ∧ inside a tile that ran
    inspected_area_m2: float
    outcome: str  # "ok" | "cv_detection_cap_exceeded"
    ballpark: bool
    display_operation: str

    @property
    def reported(self) -> tuple[Detection, ...]:
        return tuple(d for d in self.detections if d.tier == "reported")

    @property
    def retained_low(self) -> tuple[Detection, ...]:
        return tuple(d for d in self.detections if d.tier == "retained_low")

    @property
    def out_of_vocabulary_count(self) -> int:
        return dict(self.drop_counts)["out_of_vocabulary"]

    def canonical(self) -> dict[str, Any]:
        img = self.image
        return {
            "contract": V.POSTPROCESS_VERSION,
            "versions": dict(V.VERSIONS),
            "parameters": V.postprocess_parameters(),
            "source": {
                "window_identity": img.window_identity(),
                "acquisition_date": img.acquisition_date.isoformat(),
                "origin": img.origin,
            },
            "detector": self.inference.identity.as_dict(),
            "input_tensors_sha256": self.inference.input_tensors_sha256,
            "tiles": {
                "row_origins": list(self.inference.row_origins),
                "col_origins": list(self.inference.col_origins),
                "run": self.inference.tiles_run,
                "skipped": self.inference.tiles_skipped,
            },
            "drop_counts": dict(self.drop_counts),
            "outcome": self.outcome,
            "detections": [d.canonical() for d in self.detections],
        }

    @cached_property
    def canonical_bytes(self) -> bytes:
        return canonical_bytes(self.canonical())

    @property
    def detections_sha256(self) -> str:
        return sha256_hex(self.canonical_bytes)


def _inspected_mask(image: SourceImage, inference: InferenceResult) -> np.ndarray:
    covered = np.zeros(image.inspectable.shape, dtype=bool)
    s = V.TILE_SIZE
    for t in inference.tiles:
        if t.ran:
            covered[t.tile.row : t.tile.row + s, t.tile.col : t.tile.col + s] = True
    return covered & image.inspectable


def _valid_raw(r: RawDetection) -> str | None:
    vals = (r.score, r.xmin, r.ymin, r.xmax, r.ymax)
    if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) for v in vals):
        return "non_finite"
    for i in (r.class_index, r.query_index):
        if not isinstance(i, int) or isinstance(i, bool) or i < 0:
            return "malformed"
    if not 0.0 <= r.score <= 1.0:
        return "malformed"
    if r.xmax <= r.xmin or r.ymax <= r.ymin:
        return "degenerate"
    return None


def surviving_candidates(
    image: SourceImage, inference: InferenceResult, floor_q: int = V.TAU_FLOOR_Q
) -> tuple[list[_Cand], Counter[str], np.ndarray]:
    """§3 steps 0–7: (kept candidates, drop counts, inspected mask).

    ``floor_q`` differs from the frozen floor only for the cv.eval.v2 §5.0 A evaluation candidates (val selection and
    test AP), which must see scores below it. Suppression is greedy by descending score, so a lower floor never changes
    which candidates survive at or above any higher one.
    """
    ident = inference.identity
    ident.validate()
    w, h = image.width, image.height
    rows, cols = inference.row_origins, inference.col_origins
    row_core = dict(zip(rows, core_bounds(rows, h), strict=True))
    col_core = dict(zip(cols, core_bounds(cols, w), strict=True))
    inspected = _inspected_mask(image, inference)
    drops: Counter[str] = Counter({r: 0 for r in DROP_REASONS})
    cands: list[_Cand] = []
    for t in inference.tiles:
        for r in t.detections:
            reason = _valid_raw(r)
            if reason:
                drops[reason] += 1
                continue
            # step 1: tile → window, clip, quantise
            x0 = min(max(r.xmin + t.tile.col, 0.0), float(w))
            x1 = min(max(r.xmax + t.tile.col, 0.0), float(w))
            y0 = min(max(r.ymin + t.tile.row, 0.0), float(h))
            y1 = min(max(r.ymax + t.tile.row, 0.0), float(h))
            bq = (_q(x0, V.COORD_Q), _q(y0, V.COORD_Q), _q(x1, V.COORD_Q), _q(y1, V.COORD_Q))
            if bq[2] <= bq[0] or bq[3] <= bq[1]:
                drops["degenerate"] += 1
                continue
            # step 2: core assignment (centre ×2 to stay in integers)
            cx2, cy2 = bq[0] + bq[2], bq[1] + bq[3]
            clo, chi = col_core[t.tile.col]
            rlo, rhi = row_core[t.tile.row]
            if not (2 * clo <= cx2 < 2 * chi and 2 * rlo <= cy2 < 2 * rhi):
                drops["outside_core"] += 1
                continue
            # step 3: vocabulary
            cls = ident.class_of(r.class_index)
            if cls is None:
                drops["out_of_vocabulary"] += 1
                continue
            if cls not in ACTIVE_CLASSES:
                drops["inactive_class"] += 1
                continue
            # step 4: floor
            sq = _q(r.score, V.SCORE_Q)
            if sq < floor_q:
                drops["below_floor"] += 1
                continue
            # step 5: size
            side_m = min((bq[2] - bq[0]) / V.COORD_Q * image.gsd_x, (bq[3] - bq[1]) / V.COORD_Q * image.gsd_y)
            if side_m < V.MIN_BOX_SIDE_M:
                drops["too_small"] += 1
                continue
            # step 6: inspectability of the centre pixel
            pc = min(max(cx2 // (2 * V.COORD_Q), 0), w - 1)
            pr = min(max(cy2 // (2 * V.COORD_Q), 0), h - 1)
            if not inspected[pr, pc]:
                drops["not_inspectable"] += 1
                continue
            cands.append(_Cand(cls, bq, sq, t.tile, r.query_index))
    # step 7: class-wise suppression with a total order
    cands.sort(key=lambda c: (-c.score_q, c.box[1], c.box[0], c.box[3], c.box[2], c.tile.row, c.tile.col, c.query_index))
    kept: list[_Cand] = []
    for c in cands:
        if any(k.cls == c.cls and iou_at_least(k.box, c.box, V.NMS_IOU) for k in kept):
            drops["suppressed"] += 1
            continue
        kept.append(c)
    return kept, drops, inspected


def postprocess(image: SourceImage, inference: InferenceResult) -> DetectionRun:
    """Apply ``cv.postprocess.v1`` §3 steps 0–9 in order and build the canonical detection list."""
    kept, drops, inspected = surviving_candidates(image, inference)
    ident = inference.identity
    w, h = image.width, image.height
    wq, hq = w * V.COORD_Q, h * V.COORD_Q
    # steps 8–9: flags, tier, identity
    win_id = image.window_identity()
    out: list[Detection] = []
    t4326 = to_4326(image)
    operation = t4326.description or ""
    ballpark = "ballpark" in operation.lower()
    for c in kept:
        flags: set[str] = set()
        left = c.tile.col * V.COORD_Q if c.tile.col > 0 else None
        right = (c.tile.col + V.TILE_SIZE) * V.COORD_Q if c.tile.col + V.TILE_SIZE < w else None
        top = c.tile.row * V.COORD_Q if c.tile.row > 0 else None
        bottom = (c.tile.row + V.TILE_SIZE) * V.COORD_Q if c.tile.row + V.TILE_SIZE < h else None
        e = V.EDGE_PX * V.COORD_Q
        if (
            (left is not None and c.box[0] <= left + e)
            or (right is not None and c.box[2] >= right - e)
            or (top is not None and c.box[1] <= top + e)
            or (bottom is not None and c.box[3] >= bottom - e)
        ):
            flags.add("tile_edge")
        if c.box[0] <= 0 or c.box[1] <= 0 or c.box[2] >= wq or c.box[3] >= hq:
            flags.add("window_edge")
        tier = "reported" if c.score_q >= V.TAU_DET_Q else "retained_low"
        det_id = content_id("det", [win_id, ident.model_sha256, V.POSTPROCESS_VERSION, c.cls, *c.box, c.score_q])
        d = Detection(det_id, c.cls, *c.box, c.score_q, tier, (), c.tile, c.query_index)
        poly = native_polygon(image, d)
        if not image.aoi_item.covers(poly):
            flags.add("aoi_boundary")
        out.append(Detection(det_id, c.cls, *c.box, c.score_q, tier, tuple(sorted(flags)), c.tile, c.query_index))
    ids = [d.detection_id for d in out]
    if len(set(ids)) != len(ids):
        raise CvRefused("cv_identity_collision", "two detections produced the same detection_id")
    out.sort(key=lambda d: (d.cls, d.ymin_q, d.xmin_q, d.ymax_q, d.xmax_q, -d.score_q, d.detection_id))
    n_reported = sum(1 for d in out if d.tier == "reported")
    outcome = "cv_detection_cap_exceeded" if n_reported > V.MAX_DETECTIONS else "ok"
    return DetectionRun(
        image=image,
        inference=inference,
        detections=tuple(out),
        drop_counts=tuple((r, drops[r]) for r in DROP_REASONS),
        inspected=inspected,
        inspected_area_m2=float(inspected.sum()) * pixel_area_m2(image),
        outcome=outcome,
        ballpark=ballpark,
        display_operation=operation,
    )


def provenance_steps(run: DetectionRun) -> list[dict[str, Any]]:
    inf = run.inference
    return [
        run.image.provenance(),
        {
            "kind": "cv_inference",
            "detector": inf.identity.as_dict(),
            "tile_size": V.TILE_SIZE,
            "tile_stride": V.TILE_STRIDE,
            "tiles_run": inf.tiles_run,
            "tiles_skipped": inf.tiles_skipped,
            "input_tensors_sha256": inf.input_tensors_sha256,
        }
        | ({"platform": _platform_tag()} if inf.identity.detector_kind == "onnx" else {}),
        {
            "kind": "cv_postprocess",
            "contract": V.POSTPROCESS_VERSION,
            "parameters": V.postprocess_parameters(),
            "drop_counts": dict(run.drop_counts),
            "detections_sha256": run.detections_sha256,
        },
    ]


def _platform_tag() -> dict[str, str]:
    from aether.cv.onnx_detector import platform_tag  # imported lazily: only ONNX runs load onnxruntime

    return platform_tag()


def reported_boxes(detections: Sequence[Detection]) -> list[tuple[int, int, int, int]]:
    return [(d.xmin_q, d.ymin_q, d.xmax_q, d.ymax_q) for d in detections]
