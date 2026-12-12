"""Stage D: ONNX Runtime boundary (``cv.detector.v2`` §2.2, §4, §6, §8; v2 decoding) with a test-generated synthetic model.

The model is built in ``tests/cv_onnx_fixture.py`` at test time. It is not a detector; these tests prove the
engineering boundary only (loading, hash pinning, provider control, I/O validation, decoding, determinism and the
hand-off to the unchanged ``cv.postprocess.v1``).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest

from aether.cv import pipeline as P
from aether.cv import versions as V
from aether.cv.detector import RawDetection, TileKey, run_detector
from aether.cv.errors import CvRefused
from aether.cv.model_manifest import parse_manifest
from aether.cv.onnx_detector import OnnxDetector, decode, load_served_detector, read_verified
from aether.settings import Settings
from tests import cv_onnx_fixture as F
from tests import cv_world as W


def _refused(code: str, fn: Any, *a: Any, **kw: Any) -> CvRefused:
    with pytest.raises(CvRefused) as e:
        fn(*a, **kw)
    assert e.value.code == code, e.value
    return e.value


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, dict[str, Any]]:
    return F.write(tmp_path_factory.mktemp("onnx"))


@pytest.fixture(scope="module")
def det(model_dir: tuple[Path, Path, dict[str, Any]]) -> OnnxDetector:
    return OnnxDetector.from_files(model_dir[0], model_dir[1])


def _raw(m: dict[str, Any]) -> bytes:
    return json.dumps(m).encode()


# --- dependency and runtime pin ---------------------------------------------------------------------------------


def test_runtime_is_the_pinned_onnxruntime_on_cpu_only(det: OnnxDetector):
    assert ort.__version__ == V.ORT_VERSION == "1.32.0"
    assert det._session.get_providers() == ["CPUExecutionProvider"]  # never Azure/CUDA even if installed
    rt = dict(det.identity.runtime)
    assert rt["name"] == "onnxruntime" and rt["version"] == "1.32.0" and rt["execution_provider"] == V.ORT_PROVIDER
    assert rt["session.intra_op_num_threads"] == "1" and rt["session.execution_mode"] == "ORT_SEQUENTIAL"


def test_installed_onnxruntime_must_equal_the_pin(model_dir, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ort, "__version__", "1.31.0")
    _refused("cv_model_unavailable", OnnxDetector.from_files, model_dir[0], model_dir[1])


# --- manifest --------------------------------------------------------------------------------------------------


def test_synthetic_manifest_identity_is_explicit_and_not_rf_detr(det: OnnxDetector):
    ident = det.identity
    mf = dict(ident.manifest)
    assert ident.detector_kind == "onnx" and ident.synthetic
    assert ident.model_id == "aether.cv.synthetic_test.boundary" and mf["artifact_class"] == "synthetic_test"
    assert mf["model_family"] == "synthetic-test" and mf["preprocessing_version"] == V.PREPROCESS_ID
    assert mf["decoder_version"] == V.DECODER_ID and mf["manifest_version"] == "cv.model_manifest.v1"
    assert not any(m in json.dumps(ident.as_dict()).lower() for m in ("rf-detr", "rfdetr", "rf_detr"))
    assert "path" not in json.dumps(ident.as_dict()).lower()  # identity never derives from a file location


@pytest.mark.parametrize(
    ("override", "why"),
    [
        ({"manifest_version": "cv.model_manifest.v2"}, "unsupported manifest version"),
        ({"artifact_class": "latest"}, "unknown artifact class"),
        ({"runtime_version": "1.31.0"}, "runtime version"),
        ({"execution_provider": "CUDAExecutionProvider"}, "provider"),
        ({"preprocessing_version": "imagenet"}, "preprocessing"),
        ({"decoder_version": "yolo"}, "decoder"),
        ({"input_size": 640}, "input size"),
        ({"onnx_opset": 18}, "opset"),
        ({"model_version": "latest"}, "model version"),
        ({"model_sha256": "ABC"}, "hash format"),
        ({"model_family": "rf-detr"}, "synthetic model claiming RF-DETR"),
        ({"model_variant": "RFDETRSmall"}, "synthetic model claiming RF-DETR"),
        ({"model_id": "aether.cv.building.rfdetr_s"}, "synthetic model with the production id"),
        ({"num_queries": 0}, "query bound"),
        ({"num_queries": True}, "bool is not an int"),
        ({"class_index_map": [[5, "building"]]}, "index outside logits"),
        ({"input_name": "../model"}, "name pattern"),
        ({"score_semantics": "probability"}, "score semantics"),
        ({"extra": "x"}, "unknown key"),
    ],
)
def test_manifest_rejects_deviations(model_dir, override: dict[str, Any], why: str):
    _refused("cv_model_unavailable", parse_manifest, _raw({**model_dir[2], **override}))


def test_manifest_rejects_missing_keys_nan_and_non_objects(model_dir):
    m = dict(model_dir[2])
    del m["weights_id"]
    _refused("cv_model_unavailable", parse_manifest, _raw(m))
    _refused("cv_model_unavailable", parse_manifest, b'{"manifest_version": NaN}')
    _refused("cv_model_unavailable", parse_manifest, b"[]")
    _refused("cv_model_unavailable", parse_manifest, b"\xff")
    _refused("cv_model_unavailable", parse_manifest, b" " * (64 * 1024 + 1))


@pytest.mark.parametrize("cls", ["person", "vehicle", "aircraft", "ship", "weapon", "tank", "custom_target"])
def test_manifest_with_an_excluded_or_unknown_class_is_refused(model_dir, cls: str):
    _refused("cv_model_vocabulary_invalid", parse_manifest, _raw({**model_dir[2], "class_index_map": [[0, cls]]}))


def test_production_manifest_requires_training_provenance(model_dir):
    prod = {**model_dir[2], "artifact_class": "production", "model_id": V.PRODUCTION_MODEL_ID}
    prod |= {"model_family": "rf-detr", "model_variant": "RFDETRSmall", "weights_id": "aether-building-v1"}
    _refused("cv_model_unavailable", parse_manifest, _raw(prod))  # training fields missing
    full = prod | {
        "base_weights_sha256": "1" * 64,
        "training_dataset_sha256": "2" * 64,
        "training_config_sha256": "3" * 64,
        "training_seed": 0,
        "export_toolchain": {"rfdetr": "1.13.0", "onnx": "1.23.2"},
    }
    m = parse_manifest(_raw(full))  # format only: no such artifact exists in the repository
    assert m.artifact_class == "production" and not m.synthetic
    _refused("cv_model_unavailable", parse_manifest, _raw(full | {"model_family": "yolo"}))
    _refused("cv_model_unavailable", parse_manifest, _raw(full | {"training_dataset_sha256": "x"}))


# --- artifact hash verification (before any session exists) ----------------------------------------------------


def test_missing_model_is_refused(model_dir, tmp_path: Path):
    _refused("cv_model_unavailable", OnnxDetector.from_files, model_dir[0], tmp_path / "absent.onnx")
    _refused("cv_model_unavailable", OnnxDetector.from_files, tmp_path / "absent.json", model_dir[1])
    _refused("cv_model_unavailable", read_verified, tmp_path, "0" * 64)  # a directory is not a model


def test_wrong_hash_is_refused_and_no_session_is_created(model_dir, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    other = tmp_path / "other.onnx"
    other.write_bytes(F.build_model(queries=F.QUERIES[:2]))
    created: list[Any] = []
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **k: created.append(a))
    err = _refused("cv_model_unavailable", OnnxDetector.from_files, model_dir[0], other)
    assert "sha256" in str(err) and created == []


def test_corrupted_model_with_a_matching_hash_fails_at_session_creation(tmp_path: Path):
    _mp, mo, m = F.write(tmp_path)
    bad = bytearray(mo.read_bytes())
    bad[10:40] = b"\x00" * 30
    mo.write_bytes(bytes(bad))
    m2 = F.manifest(bytes(bad))
    _refused("cv_model_unavailable", OnnxDetector.load, parse_manifest(_raw(m)), mo)  # old hash no longer matches
    _refused("cv_inference_failed", OnnxDetector.load, parse_manifest(_raw(m2)), mo)  # detector §8


def test_a_model_with_external_data_cannot_make_the_runtime_open_other_files(tmp_path: Path):
    import onnx

    model = onnx.load_from_string(F.build_model())
    onnx.save_model(model, tmp_path / "ext.onnx", save_as_external_data=True, location="weights.bin", size_threshold=0)
    data = (tmp_path / "ext.onnx").read_bytes()
    _refused("cv_inference_failed", OnnxDetector.load, parse_manifest(_raw(F.manifest(data))), tmp_path / "ext.onnx")


def test_signature_must_match_the_manifest(model_dir):
    for override in ({"num_queries": len(F.QUERIES) + 1}, {"num_logits": 4}, {"input_name": "pixels"}, {"output_boxes": "dets"}):
        m = parse_manifest(_raw({**model_dir[2], **override}))
        _refused("cv_model_unavailable", OnnxDetector.load, m, model_dir[1])


def test_served_loader_fails_closed_without_a_production_model(model_dir):
    _refused("cv_model_unavailable", load_served_detector, Settings())  # nothing configured (the current state)
    cfg = Settings(cv_model_manifest_path=str(model_dir[0]), cv_model_path=str(model_dir[1]))
    err = _refused("cv_model_unavailable", load_served_detector, cfg)  # a synthetic_test model is never served
    assert "production" in str(err)
    assert Settings().cv_model_manifest_path is None and Settings().cv_model_path is None


# --- decoding (detector §6) --------------------------------------------------------------------------------------


def test_decode_applies_sigmoid_argmax_and_tile_pixels_without_threshold():
    boxes = np.array([[0.5, 0.25, 0.1, 0.2], [0.1, 0.1, 0.02, 0.02]], dtype=np.float32)
    logits = np.array([[0.0, 2.0, 2.0], [-9.0, -10.0, -11.0]], dtype=np.float32)
    d0, d1 = decode(boxes, logits, [0, 1, 2])
    assert d0.class_index == 1  # tie between 1 and 2 → lower index
    assert d0.score == pytest.approx(1 / (1 + np.exp(-2.0)))
    assert (d0.xmin, d0.xmax) == pytest.approx(((0.5 - 0.05) * 512, (0.5 + 0.05) * 512))
    assert (d0.ymin, d0.ymax) == pytest.approx(((0.25 - 0.1) * 512, (0.25 + 0.1) * 512))
    assert d1.class_index == 0 and 0 < d1.score < 0.001  # tiny scores are kept: no threshold in the adapter
    assert all(isinstance(v, float) for v in (d0.score, d0.xmin, d0.ymin, d0.xmax, d0.ymax))


def test_decode_passes_non_finite_values_to_postprocess_unchanged():
    d = decode(np.array([[np.nan, 0.5, 0.1, 0.1]], dtype=np.float32), np.array([[np.nan, 1.0]], dtype=np.float32), [0, 1])[0]
    assert np.isnan(d.score) and np.isnan(d.xmin)


def test_empty_output_yields_no_detections(tmp_path: Path):
    low = [("low", 0.5, 0.5, 0.1, 0.1, (-9.0, -9.0, -9.0))]
    mp, mo, _ = F.write(tmp_path, queries=low)
    out = P.detect(W.aoi_record(), W.candidate("a"), OnnxDetector.from_files(mp, mo))
    assert out.run.outcome == "ok" and out.run.reported == () and out.run.retained_low == ()


# --- inference failures (detector §8) ----------------------------------------------------------------------------


def test_wrong_input_tensor_is_refused(det: OnnxDetector):
    t = TileKey(0, 0)
    _refused("cv_inference_failed", det.detect, np.zeros((1, 3, 256, 256), np.float32), t)
    _refused("cv_inference_failed", det.detect, np.zeros((1, 3, 512, 512), np.float64), t)
    _refused("cv_inference_failed", det.detect, np.zeros((1, 3, 512, 512), np.float32)[..., ::-1], t)


def test_runtime_failure_fails_the_whole_run(tmp_path: Path):
    mp, mo, _ = F.write(tmp_path, variant="runtime_failure")
    d = OnnxDetector.from_files(mp, mo)
    _refused("cv_inference_failed", P.detect, W.aoi_record(), W.candidate("a"), d)


class _StubSession:
    def __init__(self, out: Any) -> None:
        self.out = out

    def run(self, names: Any, feeds: Any) -> Any:
        return self.out


@pytest.mark.parametrize(
    "bad",
    [
        [np.zeros((1, 8, 4), np.float32)],  # one output
        [np.zeros((1, 9, 4), np.float32), np.zeros((1, 8, 3), np.float32)],  # unexpected query count
        [np.zeros((1, 8, 4), np.float32), np.zeros((1, 8, 5), np.float32)],  # unexpected logits width
        [np.zeros((1, 8, 4), np.float64), np.zeros((1, 8, 3), np.float32)],  # wrong dtype
        [np.zeros((8, 4), np.float32), np.zeros((1, 8, 3), np.float32)],  # wrong rank
        [[0.0], np.zeros((1, 8, 3), np.float32)],  # not an array
    ],
)
def test_invalid_output_structure_is_refused(det: OnnxDetector, bad: Any):
    stub = dataclasses.replace(det, _session=_StubSession(bad))
    _refused("cv_inference_failed", stub.detect, np.zeros((1, 3, 512, 512), np.float32), TileKey(0, 0))


# --- pipeline: the ONNX output passes through the unchanged postprocess ------------------------------------------


@pytest.fixture(scope="module")
def onnx_run(det: OnnxDetector) -> P.DetectionOutput:
    return P.detect(W.aoi_record(), W.candidate("a"), det)


def test_postprocess_filters_every_invalid_record_class(onnx_run: P.DetectionOutput):
    drops = dict(onnx_run.run.drop_counts)
    for reason in ("non_finite", "degenerate", "inactive_class", "below_floor", "outside_core"):
        assert drops[reason] > 0, reason
    # cv.detector.v2 §6: the unmapped index 2 never competes, so the ONNX path emits no out-of-vocabulary record (the
    # "out_of_vocabulary" query decodes to a low building score and is removed by the floor). The postprocess rule
    # itself is still exercised by the fake detector (test_cv_core).
    assert drops["out_of_vocabulary"] == 0
    rep = onnx_run.run.reported
    assert rep and {d.cls for d in rep} == {"building"}
    assert all(0.5 <= d.score_q / V.SCORE_Q <= 1.0 for d in rep)


def test_tile_boundary_ownership_and_edge_flags(onnx_run: P.DetectionOutput, det: OnnxDetector):
    inf = onnx_run.run.inference
    assert (inf.row_origins, inf.col_origins) == (W.ROW_ORIGINS, W.COL_ORIGINS)
    assert [(t.tile.row, t.tile.col) for t in inf.tiles] == [(r, c) for r in W.ROW_ORIGINS for c in W.COL_ORIGINS]
    ids = [d.detection_id for d in onnx_run.run.detections]
    assert len(ids) == len(set(ids))  # each window location is owned by exactly one tile core
    assert dict(onnx_run.run.drop_counts)["outside_core"] > 0  # the same tile record in another core is dropped


def test_aoi_clipping_only_reports_inspectable_detections(tmp_path: Path):
    # One box inside the AOI, one in the 32 px window margin outside it (window ≈ 431 px → a single padded tile).
    q = [("in_aoi", 0.40, 0.40, 0.06, 0.06, (3.0, -6.0, -6.0)), ("margin", 0.03, 0.50, 0.03, 0.04, (3.0, -6.0, -6.0))]
    mp, mo, _ = F.write(tmp_path, queries=q)
    out = P.detect(W.aoi_record(half=110.0), W.candidate("a"), OnnxDetector.from_files(mp, mo))
    img = out.run.image
    assert dict(out.run.drop_counts)["not_inspectable"] == 1 and len(out.run.reported) == 1
    for d in out.run.reported:
        cx = round((d.xmin_q + d.xmax_q) / 2 / V.COORD_Q)
        cy = round((d.ymin_q + d.ymax_q) / 2 / V.COORD_Q)
        assert img.inspectable[min(cy, img.height - 1), min(cx, img.width - 1)]


def test_repeated_inference_is_identical_in_process(det: OnnxDetector, model_dir):
    img = P.admit_source(W.candidate("a"), W.aoi_record()["geometry"])
    r1 = run_detector(det, img.rgb, img.inspectable)
    r2 = run_detector(OnnxDetector.from_files(model_dir[0], model_dir[1]), img.rgb, img.inspectable)
    assert r1.input_tensors_sha256 == r2.input_tensors_sha256
    assert repr([t.detections for t in r1.tiles]) == repr([t.detections for t in r2.tiles])  # repr: NaN != NaN
    a = P.detect(W.aoi_record(), W.candidate("a"), det)
    b = P.detect(W.aoi_record(), W.candidate("a"), det)
    assert a.run.canonical_bytes == b.run.canonical_bytes and a.request_key == b.request_key


def test_tile_content_reaches_the_model(onnx_run: P.DetectionOutput):
    """The probe query's score depends on each tile's mean, so different tiles give different raw scores."""
    probe = {t.tile: next(r for r in t.detections if r.query_index == 1).score for t in onnx_run.run.inference.tiles if t.ran}
    assert len(set(probe.values())) > 1


# --- evidence and identity propagation ---------------------------------------------------------------------------


def test_evidence_carries_model_runtime_and_synthetic_marking(onnx_run: P.DetectionOutput, det: OnnxDetector):
    summary = next(e for e in onnx_run.evidence if e.kind == "cv_detection_summary")
    f = summary.facts
    assert f["detector_kind"] == "onnx" and f["model_sha256"] == det.identity.model_sha256
    assert f["runtime"]["version"] == "1.32.0" and f["detector_manifest"]["artifact_class"] == "synthetic_test"
    assert f["detector_manifest"]["preprocessing_version"] == V.PREPROCESS_ID
    for e in onnx_run.evidence:
        if e.kind != "cv_source_image":
            assert {"cv_synthetic_detector", "cv_model_not_evaluated", "cv_score_uncalibrated"} <= set(e.limitations)
    dets = [e for e in onnx_run.evidence if e.kind == "model_detection"]
    assert dets and all(
        e.facts["origin"] == "model_output" and e.facts["score_semantics"] == "uncalibrated_detector_score" for e in dets
    )


def test_provenance_records_identity_and_platform(onnx_run: P.DetectionOutput):
    from aether.cv.postprocess import provenance_steps

    inf = next(s for s in provenance_steps(onnx_run.run) if s["kind"] == "cv_inference")
    assert inf["detector"]["manifest"]["model_family"] == "synthetic-test"
    assert set(inf["platform"]) == {"machine", "system", "python", "numpy", "onnxruntime"}


def test_request_key_changes_with_the_model(tmp_path: Path, onnx_run: P.DetectionOutput):
    q = [*F.QUERIES[:-1], ("tile_edge", 0.985, 0.5, 0.06, 0.07, (3.0, -6.0, -6.0))]
    mp, mo, _ = F.write(tmp_path, queries=q)
    other = P.detect(W.aoi_record(), W.candidate("a"), OnnxDetector.from_files(mp, mo))
    assert other.request_key != onnx_run.request_key


def test_fake_detector_identity_is_unchanged_by_stage_d():
    ident = W.fake().identity
    assert ident.manifest == () and "manifest" not in ident.as_dict() and ident.synthetic


def test_scripted_raw_records_and_onnx_records_share_one_type(det: OnnxDetector):
    out = det.detect(np.zeros((1, 3, 512, 512), np.float32), TileKey(0, 0))
    assert len(out) == len(F.QUERIES) and all(type(r) is RawDetection for r in out)
