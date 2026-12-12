"""Synthetic detector provenance (Stage E corrective fix; separate from the ``cv.detector.v2`` decoding change).

Stage D defect: fusion evidence decided ``cv_synthetic_detector`` from ``detector_kind == "fake"`` and so lost the
marking for a synthetic_test ONNX model. ``DetectorIdentity.synthetic`` is now the one canonical predicate, and
``DetectorIdentity.validate`` refuses any identity whose synthetic/production provenance is inconsistent.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest
from shapely.geometry import box

from aether.cv import pipeline as P
from aether.cv import versions as V
from aether.cv.detector import FAKE_MODEL_ID, DetectorIdentity, identity_from_mapping
from aether.cv.errors import CvRefused
from aether.cv.onnx_detector import OnnxDetector
from aether.cv.postprocess import map_box_mm
from tests import cv_onnx_fixture as O
from tests import cv_world as W

SRC = Path(__file__).resolve().parents[2] / "src" / "aether"


@pytest.fixture
def onnx_det(tmp_path: Path) -> OnnxDetector:
    mp, mo, _ = O.write(tmp_path)
    return OnnxDetector.from_files(mp, mo)


def _ctx_near(run: P.DetectionOutput, aoi_id: object) -> object:
    near = box(*(v / 1000 for v in map_box_mm(run.run.image, run.run.reported[0]))).buffer(15, join_style="mitre")
    return W.spectral_context([("ev_" + "2" * 32, 1, "veg_loss", "moderate", near)], aoi_id=aoi_id)


def test_full_chain_source_to_evidence_stays_synthetic(onnx_det: OnnxDetector) -> None:
    """synthetic source → synthetic ONNX model → detector → postprocess → fusion → evidence."""
    aoi = W.aoi_record()
    det = P.detect(aoi, W.candidate("a"), onnx_det)
    ident = det.run.inference.identity
    assert ident.synthetic and ident.detector_kind == "onnx"
    assert dict(ident.manifest)["artifact_class"] == "synthetic_test"
    assert ident.model_id.startswith(V.SYNTHETIC_TEST_MODEL_PREFIX) and ident.model_id != V.PRODUCTION_MODEL_ID
    assert det.run.reported, "the synthetic graph must yield reported detections for this test to mean anything"
    # detection-level evidence (source, detections, summary)
    model_ev = [e for e in det.evidence if e.facts.get("origin") == "model_output"]
    assert model_ev and all("cv_synthetic_detector" in e.limitations for e in model_ev)
    assert all(e.facts.get("model_id") == ident.model_id for e in model_ev)
    assert all("cv_synthetic_source" in e.limitations for e in det.evidence)
    # fusion evidence (single period)
    fused = P.fuse_detection(aoi, det, _ctx_near(det, aoi["id"]), "k" * 64, period="b")  # type: ignore[arg-type]
    assert fused.evidence and all("cv_synthetic_detector" in e.limitations for e in fused.evidence)
    # A/B comparison + fusion
    b = P.detect(aoi, W.candidate("b"), onnx_det)
    cmp = P.compare_runs(aoi, det, b)
    both = P.fuse_compared(aoi, det, b, cmp, _ctx_near(det, aoi["id"]), "k" * 64)  # type: ignore[arg-type]
    assert both.evidence and all("cv_synthetic_detector" in e.limitations for e in both.evidence)


def test_identity_round_trip_keeps_the_synthetic_marking(onnx_det: OnnxDetector) -> None:
    again = identity_from_mapping(onnx_det.identity.as_dict())
    assert again == onnx_det.identity and again.synthetic
    again.validate()


def _onnx(**manifest: str) -> DetectorIdentity:
    model_id = manifest.pop("model_id")
    pairs = tuple(sorted(manifest.items()))
    return DetectorIdentity("onnx", model_id, "1", "a" * 64, ((0, "building"),), (), manifest=pairs)


@pytest.mark.parametrize(
    "ident",
    [
        # synthetic_test claiming the production identity or an RF-DETR family
        _onnx(model_id=V.PRODUCTION_MODEL_ID, artifact_class="synthetic_test", model_family="synthetic-test"),
        _onnx(model_id=V.SYNTHETIC_TEST_MODEL_PREFIX + "x", artifact_class="synthetic_test", model_family="rf-detr"),
        # production carrying a synthetic model ID, another ID, or another family
        _onnx(model_id=V.SYNTHETIC_TEST_MODEL_PREFIX + "x", artifact_class="production", model_family="rf-detr"),
        _onnx(model_id="aether.cv.building.other", artifact_class="production", model_family="rf-detr"),
        _onnx(model_id=V.PRODUCTION_MODEL_ID, artifact_class="production", model_family="synthetic-test"),
        # no or unknown artifact class
        _onnx(model_id=V.PRODUCTION_MODEL_ID, model_family="rf-detr"),
        _onnx(model_id=V.PRODUCTION_MODEL_ID, artifact_class="latest", model_family="rf-detr"),
        # a fake detector pretending to be a model
        DetectorIdentity("fake", V.PRODUCTION_MODEL_ID, "1", "a" * 64, ((0, "building"),), (("name", "fake"),)),
    ],
)
def test_inconsistent_provenance_is_refused(ident: DetectorIdentity) -> None:
    with pytest.raises(CvRefused) as e:
        ident.validate()
    assert e.value.code == "cv_model_unavailable"


def test_consistent_identities_validate() -> None:
    _onnx(model_id=V.SYNTHETIC_TEST_MODEL_PREFIX + "x", artifact_class="synthetic_test", model_family="synthetic-test").validate()
    prod = _onnx(model_id=V.PRODUCTION_MODEL_ID, artifact_class="production", model_family="rf-detr")
    prod.validate()
    assert not prod.synthetic  # the only way to be non-synthetic is a consistent production identity
    assert W.fake().identity.model_id == FAKE_MODEL_ID and W.fake().identity.synthetic


def test_a_tampered_identity_cannot_run(onnx_det: OnnxDetector) -> None:
    forged = dataclasses.replace(onnx_det.identity, model_id=V.PRODUCTION_MODEL_ID)
    stub = dataclasses.replace(onnx_det, identity=forged)
    with pytest.raises(CvRefused):
        P.detect(W.aoi_record(), W.candidate("a"), stub)


def test_no_module_decides_synthetic_provenance_from_the_detector_kind() -> None:
    """Only ``DetectorIdentity`` may look at ``detector_kind == "fake"``; everyone else uses ``identity.synthetic``."""
    pattern = re.compile(r"detector_kind\s*[!=]=\s*[\"']fake[\"']")
    hits = [
        f"{p.relative_to(SRC)}:{i}"
        for p in sorted(SRC.rglob("*.py"))
        for i, line in enumerate(p.read_text().splitlines(), 1)
        if pattern.search(line) and p.name != "detector.py"
    ]
    assert hits == []
