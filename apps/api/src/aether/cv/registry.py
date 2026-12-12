"""CV evidence kinds, limitation and quantity registries (ADR-025 Decision 8).

These registries are **separate** from ``aether.domain.registries``. The ``analyst.v2`` response schema derives its
caveat enum from the Phase registry, so adding CV codes there would change a frozen schema. Limitation text is
fixed here and never stored free-form (C7 §8).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from aether.cv.detector import ACTIVE_CLASSES
from aether.domain.errors import InvariantViolation
from aether.geo.change.rules import CATEGORIES as _CHANGE_CATEGORIES

# Evidence kind → allowed facts.origin values (schema const per kind).
KIND_ORIGINS: Final[dict[str, frozenset[str]]] = {
    "cv_source_image": frozenset({"observation", "synthetic"}),
    "model_detection": frozenset({"model_output"}),
    "cv_detection_summary": frozenset({"model_output"}),
    "cv_match": frozenset({"model_output"}),
    "cv_comparison_summary": frozenset({"model_output"}),
    "cv_fusion": frozenset({"model_output"}),
    "cv_fusion_summary": frozenset({"model_output"}),
}
CV_KINDS: Final = frozenset(KIND_ORIGINS)


@dataclass(frozen=True)
class CvLimitation:
    code: str
    blocking: bool
    text: str


CV_LIMITATIONS: Final[dict[str, CvLimitation]] = {
    lim.code: lim
    for lim in [
        CvLimitation(
            "cv_model_not_evaluated",
            False,
            "This detector has not been evaluated on a held-out labelled test set (CV-E4); its output is engineering "
            "and model evidence only.",
        ),
        CvLimitation(
            "cv_evaluation_scope",
            False,
            "Detector evaluation figures apply only to the evaluated imagery resolution, region, years and dataset "
            "version recorded in CV-E4.",
        ),
        CvLimitation(
            "cv_score_uncalibrated",
            False,
            "Detector scores are uncalibrated model scores. They are not probabilities or confidence levels.",
        ),
        CvLimitation(
            "cv_thresholds_untuned",
            False,
            "CV score, matching and fusion thresholds are untuned engineering defaults.",
        ),
        CvLimitation(
            "cv_resolution_mismatch",
            False,
            "Detections come from sub-metre imagery while change events come from 10 m Sentinel-2 pixels; the "
            "spatial relation is approximate.",
        ),
        CvLimitation(
            "cv_geolocation_uncertainty",
            False,
            "Positional uncertainty of several metres between images limits how precisely locations can be related.",
        ),
        CvLimitation(
            "cv_temporal_offset",
            False,
            "The VHR image was acquired outside the associated Sentinel-2 period; the offset in days is recorded.",
        ),
        CvLimitation(
            "cv_temporal_offset_exceeded",
            True,
            "The VHR acquisition date is too far from the associated Sentinel-2 period; no spatial relation is reported.",
        ),
        CvLimitation(
            "cv_pair_not_registered",
            False,
            "The two VHR images could not be registered to each other; matches are at most possible matches.",
        ),
        CvLimitation(
            "cv_registration_unassessable",
            False,
            "Registration between the two VHR images could not be assessed; matches are at most possible matches.",
        ),
        CvLimitation(
            "cv_crs_transform_ballpark",
            False,
            "A datum-ignoring coordinate transformation was used; positions may be offset by about a metre or more.",
        ),
        CvLimitation("cv_synthetic_source", False, "Synthetic test imagery; not an observation of any real place."),
        CvLimitation(
            "cv_synthetic_detector",
            False,
            "Output of a synthetic test detector (the scripted fake detector or a synthetic_test ONNX graph) used for "
            "engineering tests; not a real model.",
        ),
    ]
}

UNITS: Final = frozenset({"m2", "m", "count", "1", "px", "d"})

MATCH_STATUSES: Final = (
    "present_in_both",
    "possible_match",
    "outside_counterpart_coverage",
    "unmatched_low_score_counterpart",
    "present_in_A_only",
    "present_in_B_only",
)
FUSION_RELATIONS: Final = ("geometry_invalid", "within", "overlaps", "near_boundary", "outside_all_events")
ANALYSED_STATUSES: Final = ("analysed", "partially_analysed", "not_analysed")
# Phase 2 event categories, read-only (fusion copies them verbatim); "none" for records without an event.
EVENT_CATEGORIES: Final = frozenset(_CHANGE_CATEGORIES.values()) | {"none"}


@dataclass(frozen=True)
class CvQuantity:
    name: str
    unit: str
    statistics: frozenset[str]
    denominator: str | None = None
    calibrated: bool = False  # no CV quantity is calibrated (I-20)


def _q(name: str, unit: str, *stats: str, denominator: str | None = None) -> CvQuantity:
    return CvQuantity(name, unit, frozenset(stats), denominator)


CV_QUANTITIES: Final[dict[str, CvQuantity]] = {
    q.name: q
    for q in [
        _q("detector_score", "1", "value"),
        _q("cv_detection_count", "count", "count"),
        _q("cv_out_of_vocabulary_count", "count", "count"),
        _q("cv_inspectable_area", "m2", "value"),
        _q("cv_inspected_area", "m2", "value"),
        _q("aoi_area", "m2", "value"),
        _q("cv_inspected_fraction", "1", "fraction", denominator="aoi_area"),
        _q("cv_gsd_x", "m", "value"),
        _q("cv_gsd_y", "m", "value"),
        _q("cv_window_width_px", "px", "value"),
        _q("cv_window_height_px", "px", "value"),
        _q("cv_tiles_run", "count", "count"),
        _q("cv_tiles_skipped", "count", "count"),
        _q("cv_match_iou", "1", "value"),
        _q("cv_centroid_distance", "m", "value"),
        _q("cv_reg_shift_m", "m", "value"),
        _q("cv_reg_error", "1", "value"),
        _q("cv_reg_agreement", "1", "value"),
        _q("cv_reg_agreement_support", "count", "count"),
        _q("cv_match_count", "count", "count"),
        _q("cv_event_distance", "m", "value"),
        _q("cv_temporal_offset_days", "d", "value"),
        _q("cv_fusion_count", "count", "count"),
    ]
}

# Qualified quantity names: base + "." + qualifiers from closed sets (no free text).
_QUALIFIERS: Final[dict[str, tuple[frozenset[str], ...]]] = {
    "cv_detection_count": (frozenset(ACTIVE_CLASSES),),
    "cv_match_count": (frozenset(MATCH_STATUSES), frozenset(ACTIVE_CLASSES)),
    "cv_fusion_count": (frozenset(FUSION_RELATIONS), frozenset(ANALYSED_STATUSES), EVENT_CATEGORIES),
    "cv_temporal_offset_days": (frozenset({"a", "b"}),),
}
# Bases that may also appear unqualified (per-record offset); the qualified form is the per-period summary value.
_UNQUALIFIED_OK: Final = frozenset({"cv_temporal_offset_days"})


def resolve_quantity(name: str) -> CvQuantity:
    if name in CV_QUANTITIES and (name not in _QUALIFIERS or name in _UNQUALIFIED_OK):
        return CV_QUANTITIES[name]
    base, _, rest = name.partition(".")
    sets = _QUALIFIERS.get(base)
    parts = rest.split(".") if rest else []
    if sets is None or len(parts) != len(sets) or any(p not in s for p, s in zip(parts, sets, strict=True)):
        raise InvariantViolation("cv_unknown_quantity", f"CV quantity {name!r} is not registered")
    return CV_QUANTITIES[base]


def limitation(code: str) -> dict[str, object]:
    if code not in CV_LIMITATIONS:
        raise InvariantViolation("cv_unknown_limitation", f"CV limitation {code!r} is not registered")
    return {"code": code, "blocking": CV_LIMITATIONS[code].blocking}
