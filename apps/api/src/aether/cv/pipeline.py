"""Pure CV pipeline and request identity (ADR-025; Stage C).

source → detector → postprocess → (compare) → (fuse) → evidence drafts. Nothing here touches the database, the
network or the clock. Request keys hash every input that affects output (AOI identity, source/window identity,
detector identity incl. model hash, contract versions, parameters). They never include secrets, timestamps or
signed URLs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aether.cv import versions as V
from aether.cv.canonical import canonical_sha256
from aether.cv.detector import Detector, run_detector
from aether.cv.evidence import CvEvidence, comparison_evidence, detection_evidence, fusion_evidence
from aether.cv.fusion import FusionResult, SpectralContext, fuse_comparison, fuse_detection_run
from aether.cv.match import ComparisonResult, compare
from aether.cv.postprocess import DetectionRun, postprocess
from aether.cv.source import SourceCandidate, SourceImage, admit_source


def _aoi_identity(aoi: dict[str, Any]) -> dict[str, str]:
    return {"aoi_id": str(aoi["id"]), "geometry_hash": str(aoi["geometry_hash"])}


def detection_request_key(aoi: dict[str, Any], run: DetectionRun) -> str:
    return canonical_sha256(
        {
            "kind": "cv_detection",
            "aoi": _aoi_identity(aoi),
            "source": run.image.window_identity(),
            "acquisition_date": run.image.acquisition_date.isoformat(),
            "detector": run.inference.identity.as_dict(),
            "versions": dict(V.VERSIONS),
            "parameters": V.postprocess_parameters(),
        }
    )


def comparison_request_key(key_a: str, key_b: str) -> str:
    return canonical_sha256(
        {"kind": "cv_comparison", "inputs": [key_a, key_b], "versions": dict(V.VERSIONS), "parameters": V.match_parameters()}
    )


def fusion_request_key(cv_key: str, change_run_id: str, change_idempotency_key: str, period: str | None) -> str:
    return canonical_sha256(
        {
            "kind": "cv_fusion",
            "cv_input": cv_key,
            "change_run": {"id": change_run_id, "idempotency_key": change_idempotency_key},
            "period": period,
            "versions": dict(V.VERSIONS),
            "parameters": V.fusion_parameters(),
        }
    )


@dataclass(frozen=True)
class DetectionOutput:
    request_key: str
    run: DetectionRun
    evidence: tuple[CvEvidence, ...]


def detect(aoi: dict[str, Any], candidate: SourceCandidate, detector: Detector) -> DetectionOutput:
    return detect_image(aoi, admit_source(candidate, aoi["geometry"]), detector)


def detect_image(aoi: dict[str, Any], image: SourceImage, detector: Detector) -> DetectionOutput:
    """Detector → postprocess → evidence for an already admitted window (e.g. ``naip.read_naip(...).image``)."""
    inference = run_detector(detector, image.rgb, image.inspectable)
    run = postprocess(image, inference)
    key = detection_request_key(aoi, run)
    return DetectionOutput(key, run, tuple(detection_evidence(key, run)))


@dataclass(frozen=True)
class ComparisonOutput:
    request_key: str
    result: ComparisonResult
    evidence: tuple[CvEvidence, ...]


def compare_runs(aoi: dict[str, Any], a: DetectionOutput, b: DetectionOutput) -> ComparisonOutput:
    result = compare(a.run, b.run, aoi_id_a=str(aoi["id"]), aoi_id_b=str(aoi["id"]))
    key = comparison_request_key(a.request_key, b.request_key)
    return ComparisonOutput(key, result, tuple(comparison_evidence(key, result, a.request_key, b.request_key)))


@dataclass(frozen=True)
class FusionOutput:
    request_key: str
    result: FusionResult
    evidence: tuple[CvEvidence, ...]


def _synthetic_lims(*runs: DetectionRun) -> list[str]:
    out: list[str] = []
    for r in runs:
        out.extend(r.image.limitations)
        if r.inference.identity.synthetic:  # fake detector or synthetic_test ONNX model
            out.append("cv_synthetic_detector")
    return out


def fuse_detection(
    aoi: dict[str, Any], det: DetectionOutput, ctx: SpectralContext, change_idempotency_key: str, *, period: str
) -> FusionOutput:
    result = fuse_detection_run(det.run, ctx, aoi_id=str(aoi["id"]), period=period)
    key = fusion_request_key(det.request_key, ctx.change_run_id, change_idempotency_key, period)
    ev = fusion_evidence(key, result, detection_keys={"single": det.request_key}, synthetic_lims=_synthetic_lims(det.run))
    return FusionOutput(key, result, tuple(ev))


def fuse_compared(
    aoi: dict[str, Any],
    a: DetectionOutput,
    b: DetectionOutput,
    cmp: ComparisonOutput,
    ctx: SpectralContext,
    change_idempotency_key: str,
) -> FusionOutput:
    result = fuse_comparison(cmp.result, ctx, aoi_id=str(aoi["id"]))
    key = fusion_request_key(cmp.request_key, ctx.change_run_id, change_idempotency_key, None)
    ev = fusion_evidence(
        key,
        result,
        detection_keys={"a": a.request_key, "b": b.request_key},
        synthetic_lims=_synthetic_lims(a.run, b.run),
        match_keys=cmp.request_key,
    )
    return FusionOutput(key, result, tuple(ev))
