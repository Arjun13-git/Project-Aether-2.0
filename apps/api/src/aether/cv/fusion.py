"""CV ↔ spectral fusion: spatial relation only (``cv.fusion.v1``).

Fusion relates CV detections to Phase 2 change events by geometry and dates. It references events by their
``evidence_id`` and copies their category and confidence band verbatim. It never alters, re-derives or
interprets Phase 2 results. There is no "supports", "confirms" or causal relation. A NAIP image is never
labelled as a Sentinel-2 period; the dates and offsets are recorded instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from functools import cached_property
from typing import Any

import numpy as np
import shapely
from pyproj import Transformer
from shapely import STRtree
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from aether.cv import versions as V
from aether.cv.canonical import canonical_bytes, content_id, sha256_hex
from aether.cv.errors import CvRefused
from aether.cv.match import ComparisonResult
from aether.cv.postprocess import Detection, DetectionRun, native_polygon
from aether.cv.registry import ANALYSED_STATUSES, FUSION_RELATIONS


@dataclass(frozen=True)
class SpectralEvent:
    """A Phase 2 change event, by reference (authoritative UTM geometry from ``change_events.gpkg``)."""

    evidence_id: str
    event_label: int
    category: str
    confidence_band: str
    geometry: BaseGeometry


@dataclass(frozen=True)
class JointValidGrid:
    epsg: int
    transform: tuple[float, float, float, float, float, float]
    mask: np.ndarray  # (H, W) bool, G10


@dataclass(frozen=True)
class SpectralContext:
    change_run_id: str
    aoi_id: str
    type: str
    status: str
    outcome: str | None
    epsg: int
    period_a: tuple[date, date]
    period_b: tuple[date, date]
    events: tuple[SpectralEvent, ...]
    joint_valid: JointValidGrid


@dataclass(frozen=True)
class Temporal:
    acquisition_date: date
    period: str  # "a" | "b"
    period_start: date
    period_end: date
    offset_days: int
    side: str  # before | within | after

    def canonical(self) -> dict[str, Any]:
        return {
            "acquisition_date": self.acquisition_date.isoformat(),
            "s2_period": self.period,
            "s2_period_start": self.period_start.isoformat(),
            "s2_period_end": self.period_end.isoformat(),
            "offset_days": self.offset_days,
            "side": self.side,
        }

    def rendered(self) -> str:
        """The only permitted rendering (fusion §3)."""
        rel = "within" if self.side == "within" else f"{self.offset_days} days {self.side}"
        return (
            f"VHR image acquired {self.acquisition_date.isoformat()} ({rel} Sentinel-2 period {self.period.upper()}, "
            f"{self.period_start.isoformat()}–{self.period_end.isoformat()})"
        )


def temporal(acquired: date, period: str, bounds: tuple[date, date]) -> Temporal:
    s, e = bounds
    if acquired < s:
        return Temporal(acquired, period, s, e, (s - acquired).days, "before")
    if acquired > e:
        return Temporal(acquired, period, s, e, (acquired - e).days, "after")
    return Temporal(acquired, period, s, e, 0, "within")


@dataclass(frozen=True)
class FusionRecord:
    fusion_id: str
    detection_id: str
    detection_role: str  # "single" | "a" | "b"
    relation: str
    event: SpectralEvent | None
    event_distance_m: float | None
    analysed_status: str
    temporal: Temporal
    match_id: str | None
    match_status: str | None

    def canonical(self) -> dict[str, Any]:
        return {
            "fusion_id": self.fusion_id,
            "detection_id": self.detection_id,
            "detection_role": self.detection_role,
            "relation": self.relation,
            "event_evidence_id": self.event.evidence_id if self.event else None,
            "event_category": self.event.category if self.event else None,
            "event_confidence_band": self.event.confidence_band if self.event else None,
            "event_distance_m": self.event_distance_m,
            "analysed_status": self.analysed_status,
            "temporal": self.temporal.canonical(),
            "match_id": self.match_id,
            "match_status": self.match_status,
        }


@dataclass(frozen=True)
class FusionResult:
    change_run_id: str
    cv_input_sha256: str
    cv_input_kind: str  # "detection" | "comparison"
    temporals: tuple[Temporal, ...]
    outcome: str  # ok | cv_fusion_temporal_offset_exceeded | cv_fusion_cap_exceeded
    records: tuple[FusionRecord, ...]
    counts: tuple[tuple[str, int], ...]  # "relation.analysed.category" → n (computed before any cap)
    ballpark: bool
    crs_operation: str
    registration_limitation: str | None

    @property
    def blocked(self) -> bool:
        return self.outcome == "cv_fusion_temporal_offset_exceeded"

    def canonical(self) -> dict[str, Any]:
        return {
            "contract": V.FUSION_VERSION,
            "versions": dict(V.VERSIONS),
            "parameters": V.fusion_parameters(),
            "inputs": {
                "change_run_id": self.change_run_id,
                "cv_input_kind": self.cv_input_kind,
                "cv_input_sha256": self.cv_input_sha256,
            },
            "temporal": [t.canonical() for t in self.temporals],
            "outcome": self.outcome,
            "crs_operation": self.crs_operation,
            "crs_transform_ballpark": self.ballpark,
            "counts": dict(self.counts),
            "records": [r.canonical() for r in self.records],
        }

    @cached_property
    def canonical_bytes(self) -> bytes:
        return canonical_bytes(self.canonical())

    @property
    def fusion_sha256(self) -> str:
        return sha256_hex(self.canonical_bytes)


def _check_context(ctx: SpectralContext, aoi_id: str) -> None:
    if ctx.type != "change" or ctx.status != "succeeded" or ctx.outcome != "completed":
        raise CvRefused("cv_fusion_change_run_invalid", "fusion needs a succeeded, completed Phase 2 change run")
    if ctx.aoi_id != aoi_id:
        raise CvRefused("cv_fusion_aoi_mismatch", "the CV input and the change run must share one AOI")


def _blocked(temps: list[Temporal]) -> bool:
    if any(t.offset_days > V.MAX_OFFSET_DAYS for t in temps):
        return True
    if len(temps) == 2:  # crossing rule (comparison only)
        ta, tb = temps
        return not (ta.acquisition_date <= tb.period_start and tb.acquisition_date >= ta.period_end)
    return False


def _round_mm(g: BaseGeometry) -> BaseGeometry:
    return shapely.transform(g, lambda xy: np.round(xy, 3))


def _working_geometry(poly: Polygon, src_epsg: int, dst_epsg: int, t: Transformer | None) -> BaseGeometry:
    if src_epsg == dst_epsg or t is None:
        return poly
    dense = shapely.segmentize(poly, V.DENSIFY_M)
    out = shapely.transform(dense, lambda xy: np.column_stack(t.transform(xy[:, 0], xy[:, 1])))
    return _round_mm(out)


def _analysed(d: BaseGeometry, grid: JointValidGrid) -> str:
    a, _, c, _, e, f = grid.transform
    h, w = grid.mask.shape
    buf = d.buffer(V.TAU_GEO_M, join_style="mitre")
    minx, miny, maxx, maxy = buf.bounds
    c0, c1 = math.floor((minx - c) / a), math.floor((maxx - c) / a)
    r0, r1 = math.floor((maxy - f) / e), math.floor((miny - f) / e)
    grid_r, grid_c = np.meshgrid(np.arange(r0, r1 + 1), np.arange(c0, c1 + 1), indexing="ij")
    rr, cc = grid_r.ravel(), grid_c.ravel()
    cells = shapely.box(c + a * cc, f + e * (rr + 1), c + a * (cc + 1), f + e * rr)
    touched = shapely.area(shapely.intersection(cells, buf)) > 0
    inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    valid = np.zeros(rr.shape, dtype=bool)
    valid[inside] = grid.mask[rr[inside], cc[inside]]
    sel = valid[touched]
    if sel.size and sel.all():
        return "analysed"
    if not sel.any():
        return "not_analysed"
    return "partially_analysed"


def _relation(d: BaseGeometry, ev: SpectralEvent, inner: BaseGeometry) -> tuple[str, float | None]:
    if not ev.geometry.is_valid or ev.geometry.is_empty:
        return "geometry_invalid", None
    dist = round(float(d.distance(ev.geometry)), 3)
    if not inner.is_empty and inner.covers(d):
        return "within", dist
    if not inner.is_empty and d.intersection(inner).area > 0:
        return "overlaps", dist
    if dist <= V.TAU_GEO_M:
        return "near_boundary", dist
    return "outside", dist


@dataclass(frozen=True)
class _Item:
    """One detection being fused; builds its records with content-derived IDs (fusion §6)."""

    change_run_id: str
    cv_input_sha256: str
    detection_id: str
    role: str
    temporal: Temporal
    match_id: str | None
    match_status: str | None

    def record(self, rel: str, ev: SpectralEvent | None, dist: float | None, status: str) -> FusionRecord:
        fid = content_id(
            "fus",
            [V.FUSION_VERSION, self.change_run_id, self.cv_input_sha256, self.detection_id, ev.evidence_id if ev else None, rel],
        )
        return FusionRecord(
            fid, self.detection_id, self.role, rel, ev, dist, status, self.temporal, self.match_id, self.match_status
        )


def _fuse(
    items: list[tuple[str, Detection, DetectionRun, Temporal, str | None, str | None]],
    ctx: SpectralContext,
    cv_input_sha256: str,
    cv_input_kind: str,
    temps: list[Temporal],
    reg_lim: str | None,
) -> FusionResult:
    ballpark, operation = False, ""
    if _blocked(temps):
        return FusionResult(
            ctx.change_run_id,
            cv_input_sha256,
            cv_input_kind,
            tuple(temps),
            "cv_fusion_temporal_offset_exceeded",
            (),
            (),
            False,
            "",
            reg_lim,
        )
    events = ctx.events
    inners = [
        ev.geometry.buffer(-V.TAU_GEO_M, quad_segs=8, join_style="mitre") if ev.geometry.is_valid else ev.geometry
        for ev in events
    ]
    valid_idx = [i for i, ev in enumerate(events) if ev.geometry.is_valid and not ev.geometry.is_empty]
    invalid_idx = [i for i, ev in enumerate(events) if i not in set(valid_idx)]
    tree = STRtree([events[i].geometry for i in valid_idx]) if valid_idx else None
    transformers: dict[int, Transformer] = {}
    order = {r: i for i, r in enumerate(FUSION_RELATIONS)}
    records: list[FusionRecord] = []
    for role, det, run, tmp, mid, mstatus in items:
        src = run.image.crs_epsg
        t = None
        if src != ctx.epsg:
            t = transformers.setdefault(src, Transformer.from_crs(f"EPSG:{src}", f"EPSG:{ctx.epsg}", always_xy=True))
            operation = t.description or ""
            ballpark = ballpark or "ballpark" in operation.lower()
        d = _working_geometry(native_polygon(run.image, det), src, ctx.epsg, t)

        item = _Item(ctx.change_run_id, cv_input_sha256, det.detection_id, role, tmp, mid, mstatus)
        make = item.record

        if not d.is_valid or d.is_empty:
            records.append(make("geometry_invalid", None, None, "not_analysed"))
            continue
        status = _analysed(d, ctx.joint_valid)
        mine: list[FusionRecord] = []
        near = [] if tree is None else sorted(int(k) for k in tree.query(d.buffer(V.TAU_GEO_M, join_style="mitre")))
        for k in near:
            i = valid_idx[k]
            rel, dist = _relation(d, events[i], inners[i])
            if rel != "outside":
                mine.append(make(rel, events[i], dist, status))
        for i in invalid_idx:
            mine.append(make("geometry_invalid", events[i], None, status))
        if not mine:
            mine.append(make("outside_all_events", None, None, status))
        records.extend(mine)
    records.sort(key=lambda r: (r.detection_id, order[r.relation], r.event.evidence_id if r.event else "~"))
    counts: dict[str, int] = {}
    for r in records:
        key = f"{r.relation}.{r.analysed_status}.{r.event.category if r.event else 'none'}"
        counts[key] = counts.get(key, 0) + 1
    outcome = "ok"
    if len(records) > V.MAX_FUSION_RECORDS:
        outcome, records = "cv_fusion_cap_exceeded", []
    assert all(s in ANALYSED_STATUSES for s in (r.analysed_status for r in records))
    return FusionResult(
        ctx.change_run_id,
        cv_input_sha256,
        cv_input_kind,
        tuple(temps),
        outcome,
        tuple(records),
        tuple(sorted(counts.items())),
        ballpark,
        operation,
        reg_lim,
    )


def fuse_detection_run(run: DetectionRun, ctx: SpectralContext, *, aoi_id: str, period: str) -> FusionResult:
    """Fuse one detection run whose image is associated with S2 period ``a`` or ``b`` (chosen by the request)."""
    _check_context(ctx, aoi_id)
    if period not in ("a", "b"):
        raise CvRefused("cv_fusion_period_invalid", "a detection-run fusion names period 'a' or 'b'")
    if run.outcome != "ok":
        raise CvRefused("cv_fusion_cv_run_invalid", "the detection run must have outcome ok")
    tmp = temporal(run.image.acquisition_date, period, ctx.period_a if period == "a" else ctx.period_b)
    items: list[tuple[str, Detection, DetectionRun, Temporal, str | None, str | None]] = [
        ("single", d, run, tmp, None, None) for d in run.reported
    ]
    return _fuse(items, ctx, run.detections_sha256, "detection", [tmp], None)


def fuse_comparison(cmp: ComparisonResult, ctx: SpectralContext, *, aoi_id: str) -> FusionResult:
    """Fuse both images of a comparison: image A ↔ period A, image B ↔ period B. No registration shift is applied."""
    _check_context(ctx, aoi_id)
    if cmp.run_a.outcome != "ok" or cmp.run_b.outcome != "ok":
        raise CvRefused("cv_fusion_cv_run_invalid", "both comparison inputs must have outcome ok")
    ta = temporal(cmp.run_a.image.acquisition_date, "a", ctx.period_a)
    tb = temporal(cmp.run_b.image.acquisition_date, "b", ctx.period_b)
    by_a = {r.det_a.detection_id: r for r in cmp.records if r.det_a}
    by_b = {r.det_b.detection_id: r for r in cmp.records if r.det_b}
    items: list[tuple[str, Detection, DetectionRun, Temporal, str | None, str | None]] = []
    for d in cmp.run_a.reported:
        m = by_a[d.detection_id]
        items.append(("a", d, cmp.run_a, ta, m.match_id, m.status))
    for d in cmp.run_b.reported:
        m = by_b[d.detection_id]
        items.append(("b", d, cmp.run_b, tb, m.match_id, m.status))
    return _fuse(items, ctx, cmp.matches_sha256, "comparison", [ta, tb], cmp.registration.limitation)


def provenance_steps(result: FusionResult) -> list[dict[str, Any]]:
    return [
        {"kind": "cv_crs_transform", "operation": result.crs_operation, "ballpark": result.ballpark},
        {
            "kind": "cv_fusion",
            "contract": V.FUSION_VERSION,
            "parameters": V.fusion_parameters(),
            "change_run_id": result.change_run_id,
            "cv_input_sha256": result.cv_input_sha256,
            "outcome": result.outcome,
            "record_count": len(result.records),
            "fusion_sha256": result.fusion_sha256,
        },
    ]


def as_multipolygon(g: BaseGeometry) -> MultiPolygon:
    return g if isinstance(g, MultiPolygon) else MultiPolygon([g])
