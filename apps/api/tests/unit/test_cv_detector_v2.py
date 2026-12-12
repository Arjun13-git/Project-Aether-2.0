"""``cv.detector.v2`` §6: the no-object slot never competes with a mapped class (Stage E semantic repair).

Evidence for the rule: rfdetr 1.13.1 ``export/_runtime/decode.py`` scores every slot with an independent sigmoid and
removes the trailing no-object slot before ranking. These tests pin v2 and show what retired v1 got wrong. They use a
test-generated synthetic ONNX graph shaped like RF-DETR's head (``[building, no_object]``); it is not a detector.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from aether.cv import pipeline as P
from aether.cv import versions as V
from aether.cv.errors import CvRefused
from aether.cv.model_manifest import parse_manifest
from aether.cv.onnx_detector import OnnxDetector, decode
from tests import cv_onnx_fixture as F
from tests import cv_world as W

BOX = np.array([[0.5, 0.5, 0.1, 0.1]], dtype=np.float32)
RFDETR_MAP = [[0, "building"]]  # RF-DETR single-class head: index 1 is the trailing no-object slot


def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _one(logits: list[float], mapped: list[int] | None = None) -> Any:
    return decode(BOX, np.array([logits], dtype=np.float32), [0] if mapped is None else mapped)[0]


def _rfdetr_shaped(tmp: Path, building: float, no_object: float) -> OnnxDetector:
    """A one-query synthetic graph with RF-DETR's head layout: 2 logits, only index 0 mapped."""
    q = [("q", 0.30, 0.30, 0.06, 0.06, (building, no_object, 0.0))]
    data = F.build_model("ok", q, num_logits=2)
    (tmp / "model.onnx").write_bytes(data)
    m = F.manifest(data, num_queries=1, num_logits=2, class_index_map=RFDETR_MAP)
    (tmp / "manifest.json").write_text(json.dumps(m, sort_keys=True))
    return OnnxDetector.from_files(tmp / "manifest.json", tmp / "model.onnx")


# --- versions and identifiers -----------------------------------------------------------------------------------


def test_v2_is_the_active_detector_contract_and_v1_is_retired() -> None:
    assert V.DETECTOR_VERSION == "cv.detector.v2" and V.VERSIONS["detector"] == "cv.detector.v2"
    assert V.DECODER_ID == "cv.decode.cxcywh_sigmoid_mapped_argmax.v2"
    assert "cv.decode.cxcywh_sigmoid_argmax.v1" in V.RETIRED_DECODER_IDS and V.DECODER_ID not in V.RETIRED_DECODER_IDS
    assert W.fake().identity.as_dict()["detector_contract"] == "cv.detector.v2"


@pytest.mark.parametrize(
    "override",
    [
        {"detector_contract": "cv.detector.v1"},
        {"decoder_version": "cv.decode.cxcywh_sigmoid_argmax.v1"},
    ],
)
def test_a_manifest_written_for_v1_is_refused(override: dict[str, str]) -> None:
    m = F.manifest(F.build_model(), **override)
    with pytest.raises(CvRefused) as e:
        parse_manifest(json.dumps(m).encode())
    assert e.value.code == "cv_model_unavailable"


def test_onnx_identity_records_the_v2_decoder(tmp_path: Path) -> None:
    det = _rfdetr_shaped(tmp_path, 1.0, 0.0)
    d = det.identity.as_dict()
    assert d["detector_contract"] == "cv.detector.v2"
    assert d["manifest"]["decoder_version"] == V.DECODER_ID  # type: ignore[index]
    assert d["manifest"]["preprocessing_version"] == V.PREPROCESS_ID  # type: ignore[index]


# --- A–E: decoding semantics --------------------------------------------------------------------------------------


def test_a_building_logit_above_no_object_is_a_building_candidate() -> None:
    d = _one([2.0, -1.0])
    assert d.class_index == 0 and d.score == pytest.approx(_sig(2.0))


def test_b_no_object_logit_never_competes_with_the_building_logit() -> None:
    # v1 took the argmax over both slots and emitted index 1 (dropped as out of vocabulary). v2 reads only index 0;
    # the building score is its own sigmoid, exactly as upstream, and postprocess alone decides whether it is reported.
    d = _one([0.5, 0.9])
    assert d.class_index == 0 and d.score == pytest.approx(_sig(0.5)) and d.score > V.TAU_DET
    assert int(np.argmax([0.5, 0.9])) == 1  # what retired v1 would have selected


def test_b_end_to_end_a_building_is_reported_even_when_no_object_is_larger(tmp_path: Path) -> None:
    out = P.detect(W.aoi_record(), W.candidate("a"), _rfdetr_shaped(tmp_path, 0.5, 0.9))
    rep = out.run.reported
    assert rep and {d.cls for d in rep} == {"building"}
    assert all(abs(d.score_q - _sig(0.5) * V.SCORE_Q) <= 1 for d in rep)
    assert dict(out.run.drop_counts)["out_of_vocabulary"] == 0


def test_b_end_to_end_a_low_building_score_is_removed_by_postprocess_not_by_the_no_object_slot(tmp_path: Path) -> None:
    out = P.detect(W.aoi_record(), W.candidate("a"), _rfdetr_shaped(tmp_path, -3.0, 4.0))
    drops = dict(out.run.drop_counts)
    assert out.run.detections == () and drops["out_of_vocabulary"] == 0 and drops["below_floor"] > 0


def test_c_equal_logits_keep_the_building_deterministically() -> None:
    a, b = _one([1.0, 1.0]), _one([1.0, 1.0])
    assert a == b and a.class_index == 0 and a.score == pytest.approx(_sig(1.0))
    # among mapped classes a tie goes to the lower index
    t = _one([2.0, 2.0, 9.0], mapped=[0, 1])
    assert t.class_index == 0 and t.score == pytest.approx(_sig(2.0))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_d_a_non_finite_mapped_logit_gives_a_nan_score_for_postprocess_step_0(bad: float) -> None:
    d = _one([bad, 0.0])
    assert d.class_index == 0 and math.isnan(d.score)


def test_d_an_unmapped_slot_is_never_read_even_when_non_finite() -> None:
    d = _one([1.5, float("nan")])
    assert d.class_index == 0 and d.score == pytest.approx(_sig(1.5))


def test_d_non_finite_box_values_pass_through_unchanged() -> None:
    d = decode(np.array([[np.nan, 0.5, 0.1, 0.1]], np.float32), np.array([[1.0, 0.0]], np.float32), [0])[0]
    assert math.isnan(d.xmin) and math.isnan(d.xmax) and not math.isnan(d.score)


def test_d_end_to_end_non_finite_records_are_dropped_and_counted(tmp_path: Path) -> None:
    mp, mo, _ = F.write(tmp_path)
    out = P.detect(W.aoi_record(), W.candidate("a"), OnnxDetector.from_files(mp, mo))
    assert dict(out.run.drop_counts)["non_finite"] > 0


def test_e_multi_class_mapping_considers_only_mapped_indices_deterministically() -> None:
    logits = [1.0, 9.0, 3.0]  # index 1 is unmapped and has the largest logit
    d = _one(logits, mapped=[0, 2])
    assert d.class_index == 2 and d.score == pytest.approx(_sig(3.0))
    assert _one(logits, mapped=[2, 0]) == d  # the order the map is given in does not matter
    assert _one([4.0, 9.0, 3.0], mapped=[0, 2]).class_index == 0


def test_e_inactive_mapped_class_is_still_dropped_by_postprocess(tmp_path: Path) -> None:
    # solar_array is mapped (deferred, §3) and wins the mapped argmax; postprocess drops it as inactive, unchanged.
    q = [("solar", 0.30, 0.30, 0.06, 0.06, (-6.0, 4.0, 9.0))]
    mp, mo, _ = F.write(tmp_path, queries=q)
    out = P.detect(W.aoi_record(), W.candidate("a"), OnnxDetector.from_files(mp, mo))
    drops = dict(out.run.drop_counts)
    assert out.run.detections == () and drops["inactive_class"] > 0 and drops["out_of_vocabulary"] == 0


def test_decoder_refuses_a_class_map_outside_the_logits() -> None:
    with pytest.raises(CvRefused) as e:
        decode(BOX, np.array([[0.0, 0.0]], np.float32), [2])
    assert e.value.code == "cv_inference_failed"
    with pytest.raises(CvRefused):
        decode(BOX, np.array([[0.0, 0.0]], np.float32), [])


def test_decoding_applies_no_threshold() -> None:
    d = _one([-9.0, 9.0])
    assert d.class_index == 0 and 0 < d.score < 0.001
