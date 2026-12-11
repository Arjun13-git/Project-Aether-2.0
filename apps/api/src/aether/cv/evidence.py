"""CV evidence drafts (ADR-025 Decision 8; postprocess §7, match §8, fusion §7, source §8).

CV evidence is additive and immutable, and is validated against the CV registries before it reaches the database.
- Facts hold no numbers (except the allow-listed ``crs_epsg`` and ``event_label`` identifiers).
- Every kind carries ``facts.origin`` from a closed per-kind set; model-derived kinds are always ``model_output``.
- ``confidence_band`` is always ``n/a`` (I-14).
- A detector score is a ``detector_score`` measurement (uncalibrated); it is never a confidence or probability.
- Evidence and measurement IDs are derived from the CV run's request key and the record identity. There are no
  random UUIDs, so an identical request yields identical evidence.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from shapely.geometry import shape

from aether import science
from aether.cv import versions as V
from aether.cv.canonical import canonical_sha256
from aether.cv.detector import ACTIVE_CLASSES
from aether.cv.errors import CvRefused
from aether.cv.fusion import FusionResult
from aether.cv.match import ComparisonResult
from aether.cv.postprocess import DetectionRun, display_geometry, native_polygon, to_4326
from aether.cv.registry import CV_KINDS, CV_LIMITATIONS, KIND_ORIGINS, MATCH_STATUSES, UNITS, resolve_quantity
from aether.domain.errors import InvariantViolation

NUMERIC_FACT_KEYS = frozenset({"crs_epsg", "event_label"})
METHOD = {  # "cv.<name>@v<n>", derived from the frozen version constants so the two can never drift
    name: version.rsplit(".", 1)[0] + "@" + version.rsplit(".", 1)[1]
    for name, version in (
        ("source", V.SOURCE_VERSION),
        ("postprocess", V.POSTPROCESS_VERSION),
        ("match", V.MATCH_VERSION),
        ("fusion", V.FUSION_VERSION),
    )
}


@dataclass(frozen=True)
class CvMeasurement:
    measurement_id: str
    quantity: str
    statistic: str
    value: float
    method: str
    region: str = "none"
    denominator: str | None = None

    @property
    def unit(self) -> str:
        return resolve_quantity(self.quantity).unit

    def canonical(self) -> dict[str, Any]:
        return {
            "measurement_id": self.measurement_id,
            "quantity": self.quantity,
            "statistic": self.statistic,
            "value": self.value,
            "unit": self.unit,
            "method": self.method,
            "region": self.region,
            "denominator": self.denominator,
        }


@dataclass(frozen=True)
class CvEvidence:
    evidence_id: str
    kind: str
    facts: dict[str, Any]
    measurements: tuple[CvMeasurement, ...]
    limitations: tuple[str, ...]
    geometry: dict[str, Any] | None = None
    geometry_artifact_key: str | None = None
    artifact_keys: tuple[str, ...] = field(default=())
    confidence_band: str = "n/a"

    def canonical(self) -> dict[str, Any]:
        """Persistence-independent form (no processing-run UUID). This is the CV-E2 evidence bundle element."""
        return {
            "evidence_id": self.evidence_id,
            "kind": self.kind,
            "facts": self.facts,
            "measurements": [m.canonical() for m in sorted(self.measurements, key=lambda m: m.measurement_id)],
            "limitations": [{"code": c, "blocking": CV_LIMITATIONS[c].blocking} for c in self.limitations],
            "geometry": self.geometry,
            "geometry_artifact_key": self.geometry_artifact_key,
            "artifact_keys": list(self.artifact_keys),
            "confidence_band": self.confidence_band,
            "schema_version": science.EVIDENCE_SCHEMA_VERSION,
        }

    def content_sha256(self, processing_run_id: str) -> str:
        return canonical_sha256({**self.canonical(), "processing_run_id": processing_run_id})


def evidence_id(request_key: str, kind: str, record_key: str) -> str:
    return "ev_" + canonical_sha256(["cv", request_key, kind, record_key])[:32]


def _m(ev_id: str, quantity: str, statistic: str, value: float, method: str, **kw: Any) -> CvMeasurement:
    mid = "ms_" + canonical_sha256([ev_id, quantity, statistic])[:32]
    return CvMeasurement(mid, quantity, statistic, value, method, **kw)


def _check_facts(obj: Any, path: str = "facts") -> None:
    if obj is None or isinstance(obj, (bool, str)):
        return
    if isinstance(obj, (int, float)):
        if path.rsplit(".", 1)[-1] not in NUMERIC_FACT_KEYS:
            raise InvariantViolation("facts_contain_number", f"numeric value in {path}; numbers must be Measurements")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_facts(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _check_facts(v, f"{path}[{i}]")
        return
    raise InvariantViolation("facts_type", f"unsupported facts value at {path}: {type(obj).__name__}")


def validate(ev: CvEvidence) -> None:
    """Contract checks before persistence. Each violation raises with a stable code."""
    if ev.kind not in CV_KINDS:
        raise InvariantViolation("cv_unknown_kind", f"{ev.kind!r} is not a CV evidence kind")
    if ev.facts.get("origin") not in KIND_ORIGINS[ev.kind]:
        raise InvariantViolation("cv_origin_invalid", f"{ev.kind} cannot carry origin {ev.facts.get('origin')!r}")
    _check_facts(ev.facts)
    if ev.confidence_band != "n/a":
        raise InvariantViolation("cv_confidence_band", "CV evidence never carries a confidence band (I-14)")
    for code in ev.limitations:
        if code not in CV_LIMITATIONS:
            raise InvariantViolation("cv_unknown_limitation", f"CV limitation {code!r} is not registered")
    if len(set(ev.limitations)) != len(ev.limitations):
        raise InvariantViolation("cv_duplicate_limitation", "limitation codes must be unique")
    by_q = {m.quantity for m in ev.measurements}
    for m in ev.measurements:
        q = resolve_quantity(m.quantity)
        if m.statistic not in q.statistics:
            raise InvariantViolation("statistic_not_allowed", f"{m.statistic} not allowed for {m.quantity}")
        if q.unit not in UNITS:
            raise InvariantViolation("cv_unit", f"unit {q.unit} not allowed")
        if isinstance(m.value, bool) or not isinstance(m.value, (int, float)) or not math.isfinite(m.value):
            raise InvariantViolation("measurement_not_finite", f"{m.quantity} value {m.value!r}")
        if m.statistic == "fraction" and (m.denominator != q.denominator or m.denominator not in by_q):
            raise InvariantViolation("fraction_denominator", f"{m.quantity} must use denominator {q.denominator}")
    if ev.geometry is not None and not shape(ev.geometry).is_valid:
        raise InvariantViolation("evidence_geometry_invalid", "evidence geometry is invalid")


def _model_lims(run: DetectionRun) -> list[str]:
    lims = ["cv_model_not_evaluated", "cv_score_uncalibrated", "cv_thresholds_untuned"]
    if run.inference.identity.synthetic:  # Stage C fake detector or a Stage D synthetic_test ONNX model
        lims.append("cv_synthetic_detector")
    lims.extend(run.image.limitations)
    return lims


def _ordered(codes: list[str]) -> tuple[str, ...]:
    return tuple(sorted(dict.fromkeys(codes)))


# --- detection run -----------------------------------------------------------------------------------------


def source_evidence(request_key: str, run: DetectionRun) -> CvEvidence:
    img = run.image
    ev_id = evidence_id(request_key, "cv_source_image", img.window_sha256)
    t = to_4326(img)
    a, _, c, _, e, f = img.transform
    x0, x1, y0, y1 = c, c + a * img.width, f + e * img.height, f
    ring = [
        [round(x, 9), round(y, 9)]
        for x, y in (t.transform(px, py) for px, py in [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])
    ]
    meth = METHOD["source"]
    ms = [
        _m(ev_id, "cv_gsd_x", "value", img.gsd_x, meth),
        _m(ev_id, "cv_gsd_y", "value", img.gsd_y, meth),
        _m(ev_id, "cv_window_width_px", "value", img.width, meth),
        _m(ev_id, "cv_window_height_px", "value", img.height, meth),
        _m(ev_id, "cv_inspectable_area", "value", img.inspectable_area_m2, meth, region="aoi"),
        _m(ev_id, "aoi_area", "value", img.aoi_area_m2, meth, region="aoi"),
    ]
    facts = {
        "origin": img.origin,
        "source": img.source,
        "source_contract": V.SOURCE_VERSION,
        "item_id": img.item_id,
        "acquisition_date": img.acquisition_date.isoformat(),
        "naip_state": img.naip_state,
        "crs_epsg": img.crs_epsg,
        "bands_present": img.bands_present,
        "band_order_source": img.band_order_source,
        "window_sha256": img.window_sha256,
        "href": img.href,
        "outcome": "ok",
        "attribution": img.attribution,
        "licence_status_ref": "LICENSE-REGISTER §F NAIP" if not img.synthetic else "synthetic (no licence)",
    }
    # source §8 catalogue facts for real sources (Stage D): stac_api, collection, candidate_item_ids and the licence
    # metadata exactly as the catalogue supplied it. Absent for synthetic sources, so Stage C evidence is unchanged.
    facts.update({k: list(v) if isinstance(v, tuple) else v for k, v in img.catalog})
    return CvEvidence(
        ev_id, "cv_source_image", facts, tuple(ms), _ordered(list(img.limitations)), {"type": "Polygon", "coordinates": [ring]}
    )


def detection_evidence_id(request_key: str, detection_id: str) -> str:
    return evidence_id(request_key, "model_detection", detection_id)


def detection_evidence(request_key: str, run: DetectionRun) -> list[CvEvidence]:
    """``cv_source_image``, one ``model_detection`` per reported detection (unless capped), and the summary."""
    src = source_evidence(request_key, run)
    out = [src]
    ident = run.inference.identity
    lims = list(_model_lims(run))
    if run.ballpark:
        lims.append("cv_crs_transform_ballpark")
    lims_t = _ordered(lims)
    t = to_4326(run.image)
    meth = METHOD["postprocess"]
    if run.outcome == "ok":
        for d in run.reported:
            ev_id = detection_evidence_id(request_key, d.detection_id)
            geom = display_geometry(run.image, native_polygon(run.image, d), t).geojson
            facts = {
                "origin": "model_output",
                "detection_id": d.detection_id,
                "class": d.cls,
                "model_id": ident.model_id,
                "model_version": ident.model_version,
                "detector_kind": ident.detector_kind,
                "score_semantics": ident.score_semantics,
                "flags": list(d.flags),
                "source_evidence_id": src.evidence_id,
                "acquisition_date": run.image.acquisition_date.isoformat(),
            }
            ms = (_m(ev_id, "detector_score", "value", d.score, meth),)
            out.append(CvEvidence(ev_id, "model_detection", facts, ms, lims_t, geom, "cv_detections_gpkg"))
    ev_id = evidence_id(request_key, "cv_detection_summary", run.detections_sha256)
    ms_l = [
        _m(ev_id, f"cv_detection_count.{c}", "count", sum(1 for d in run.reported if d.cls == c), meth, region="aoi")
        for c in ACTIVE_CLASSES
    ]
    ms_l += [
        _m(ev_id, "cv_out_of_vocabulary_count", "count", run.out_of_vocabulary_count, meth),
        _m(ev_id, "cv_inspected_area", "value", run.inspected_area_m2, meth, region="aoi"),
        _m(ev_id, "aoi_area", "value", run.image.aoi_area_m2, meth, region="aoi"),
        _m(
            ev_id,
            "cv_inspected_fraction",
            "fraction",
            run.inspected_area_m2 / run.image.aoi_area_m2,
            meth,
            region="aoi",
            denominator="aoi_area",
        ),
        _m(ev_id, "cv_tiles_run", "count", run.inference.tiles_run, meth),
        _m(ev_id, "cv_tiles_skipped", "count", run.inference.tiles_skipped, meth),
    ]
    facts = {
        "origin": "model_output",
        "outcome": run.outcome,
        "model_id": ident.model_id,
        "model_version": ident.model_version,
        "detector_kind": ident.detector_kind,
        "model_sha256": ident.model_sha256,
        "detections_sha256": run.detections_sha256,
        "source_evidence_id": src.evidence_id,
        "contracts": dict(V.VERSIONS),
    }
    if ident.manifest:  # ONNX detectors (Stage D): runtime and manifest identity travel with the evidence
        facts["runtime"] = dict(ident.runtime)
        facts["detector_manifest"] = dict(ident.manifest)
    out.append(
        CvEvidence(
            ev_id, "cv_detection_summary", facts, tuple(ms_l), lims_t, None, None, ("cv_detections_json", "cv_detections_gpkg")
        )
    )
    for ev in out:
        validate(ev)
    return out


# --- comparison --------------------------------------------------------------------------------------------


def comparison_evidence(request_key: str, cmp: ComparisonResult, key_a: str, key_b: str) -> list[CvEvidence]:
    reg = cmp.registration
    base = ["cv_geolocation_uncertainty", *_model_lims(cmp.run_a), *_model_lims(cmp.run_b)]
    if reg.limitation:
        base.append(reg.limitation)
    lims = _ordered(base)
    meth = METHOD["match"]
    out: list[CvEvidence] = []
    for r in cmp.records:
        ev_id = evidence_id(request_key, "cv_match", r.match_id)
        facts = {
            "origin": "model_output",
            "match_id": r.match_id,
            "status": r.status,
            "class": r.cls,
            "registration_status": reg.status,
            "detection_evidence_id_a": detection_evidence_id(key_a, r.det_a.detection_id) if r.det_a else None,
            "detection_evidence_id_b": detection_evidence_id(key_b, r.det_b.detection_id) if r.det_b else None,
            "acquisition_date_a": cmp.run_a.image.acquisition_date.isoformat(),
            "acquisition_date_b": cmp.run_b.image.acquisition_date.isoformat(),
        }
        ms: list[CvMeasurement] = []
        if r.iou is not None and r.centroid_distance_m is not None:
            ms = [
                _m(ev_id, "cv_match_iou", "value", float(r.iou), meth),
                _m(ev_id, "cv_centroid_distance", "value", r.centroid_distance_m, meth),
            ]
        out.append(CvEvidence(ev_id, "cv_match", facts, tuple(ms), lims))
    ev_id = evidence_id(request_key, "cv_comparison_summary", cmp.matches_sha256)
    counts = cmp.status_counts()
    ms_s = [
        _m(ev_id, f"cv_match_count.{s}.{c}", "count", counts.get((s, c), 0), meth, region="aoi")
        for s in MATCH_STATUSES
        for c in ACTIVE_CLASSES
    ]
    if reg.shift_m is not None:
        ms_s.append(_m(ev_id, "cv_reg_shift_m", "value", reg.shift_m, meth))
    if reg.error is not None:  # raw phase-correlation error: diagnostic only (cv.register.v2 §3.2), never a gate
        ms_s.append(_m(ev_id, "cv_reg_error", "value", reg.error, meth))
    if reg.agreement is not None:
        if reg.agreement.r is not None:
            ms_s.append(_m(ev_id, "cv_reg_agreement", "value", reg.agreement.r, meth))
        ms_s.append(_m(ev_id, "cv_reg_agreement_support", "count", reg.agreement.support_px, meth))
    facts = {
        "origin": "model_output",
        "registration_status": reg.status,
        "registration_reason": reg.reason,
        "matches_sha256": cmp.matches_sha256,
        "acquisition_date_a": cmp.run_a.image.acquisition_date.isoformat(),
        "acquisition_date_b": cmp.run_b.image.acquisition_date.isoformat(),
        "outcome": "ok",
        "contracts": dict(V.VERSIONS),
    }
    out.append(CvEvidence(ev_id, "cv_comparison_summary", facts, tuple(ms_s), lims, None, None, ("cv_matches_json",)))
    for ev in out:
        validate(ev)
    return out


# --- fusion ------------------------------------------------------------------------------------------------


def fusion_evidence(
    request_key: str,
    fusion: FusionResult,
    *,
    detection_keys: dict[str, str],
    synthetic_lims: list[str],
    match_keys: str | None = None,
) -> list[CvEvidence]:
    """``detection_keys`` maps a detection role (single/a/b) to its detection run's request key."""
    base = [
        "cv_resolution_mismatch",
        "cv_geolocation_uncertainty",
        "cv_thresholds_untuned",
        "cv_model_not_evaluated",
        *synthetic_lims,
    ]
    if fusion.ballpark:
        base.append("cv_crs_transform_ballpark")
    if fusion.registration_limitation:
        base.append(fusion.registration_limitation)
    meth = METHOD["fusion"]
    out: list[CvEvidence] = []
    for r in fusion.records:
        ev_id = evidence_id(request_key, "cv_fusion", r.fusion_id)
        lims = list(base)
        if r.temporal.offset_days > 0:
            lims.append("cv_temporal_offset")
        facts = {
            "origin": "model_output",
            "fusion_id": r.fusion_id,
            "relation": r.relation,
            "analysed_status": r.analysed_status,
            "detection_evidence_id": detection_evidence_id(detection_keys[r.detection_role], r.detection_id),
            "detection_role": r.detection_role,
            "match_evidence_id": evidence_id(match_keys, "cv_match", r.match_id) if (match_keys and r.match_id) else None,
            "match_status": r.match_status,
            "event_evidence_id": r.event.evidence_id if r.event else None,
            "event_label": r.event.event_label if r.event else None,
            "event_category": r.event.category if r.event else None,
            "event_confidence_band": r.event.confidence_band if r.event else None,
            "change_run_id": fusion.change_run_id,
            "acquisition_date": r.temporal.acquisition_date.isoformat(),
            "s2_period": r.temporal.period,
            "s2_period_start": r.temporal.period_start.isoformat(),
            "s2_period_end": r.temporal.period_end.isoformat(),
            "offset_side": r.temporal.side,
        }
        ms = [_m(ev_id, "cv_temporal_offset_days", "value", r.temporal.offset_days, meth)]
        if r.event_distance_m is not None:
            ms.append(_m(ev_id, "cv_event_distance", "value", r.event_distance_m, meth))
        out.append(CvEvidence(ev_id, "cv_fusion", facts, tuple(ms), _ordered(lims)))
    ev_id = evidence_id(request_key, "cv_fusion_summary", fusion.fusion_sha256)
    lims_s = list(base)
    if fusion.blocked:
        lims_s.append("cv_temporal_offset_exceeded")
    elif any(t.offset_days > 0 for t in fusion.temporals):
        lims_s.append("cv_temporal_offset")
    ms_s = [_m(ev_id, f"cv_fusion_count.{k}", "count", n, meth, region="aoi") for k, n in fusion.counts]
    ms_s += [_m(ev_id, f"cv_temporal_offset_days.{t.period}", "value", t.offset_days, meth) for t in fusion.temporals]
    facts = {
        "origin": "model_output",
        "outcome": fusion.outcome,
        "change_run_id": fusion.change_run_id,
        "cv_input_kind": fusion.cv_input_kind,
        "cv_input_sha256": fusion.cv_input_sha256,
        "fusion_sha256": fusion.fusion_sha256,
        "temporal": [{k: v for k, v in t.canonical().items() if k != "offset_days"} for t in fusion.temporals],
        "temporal_rendered": [t.rendered() for t in fusion.temporals],
        "contracts": dict(V.VERSIONS),
    }
    out.append(CvEvidence(ev_id, "cv_fusion_summary", facts, tuple(ms_s), _ordered(lims_s), None, None, ("cv_fusion_json",)))
    for ev in out:
        validate(ev)
    return out


def bundle_sha256(evidence: list[CvEvidence]) -> str:
    """CV-E2 surface: sha256 over the canonical form of every evidence draft, in ID order."""
    return canonical_sha256([e.canonical() for e in sorted(evidence, key=lambda e: e.evidence_id)])


def refuse_unless_enabled(enabled: bool) -> None:
    if not enabled:
        raise CvRefused("cv_disabled", "the CV evidence layer is disabled (AETHER_CV_DETECTION_ENABLED=false)")
