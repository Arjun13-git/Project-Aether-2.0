"""Tiny synthetic ONNX test model for the Stage D inference boundary (generated at test time; never committed).

This is **not a detector** and not RF-DETR. It is a fixed graph whose outputs have the ``cv.detector.v2`` §6 shape
(normalised cx/cy/w/h boxes and per-class logits) so the real ONNX Runtime path can be exercised end to end:

    image [1,3,512,512] ─ReduceMean─▶ m [1]
    logits = L + m · P        (P is zero except one probe entry, so tile content provably reaches the model)
    boxes  = B + m · 0

The query table deliberately mixes cases that ``cv.postprocess.v1`` must handle: reportable buildings, an inactive
class, an unmapped index with the largest logit (never read under ``cv.detector.v2``; the query decodes to a low
building score), a below-floor score, a degenerate box, a non-finite logit and a box crossing the tile edge. The bytes
are deterministic for a given ``onnx`` version (fixed IR, opset, names, producer).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from aether.cv import versions as V

INPUT, BOXES, LOGITS = "image", "boxes", "logits"
NUM_LOGITS = 3
CLASS_MAP = [[0, "building"], [1, "solar_array"]]  # index 2 is deliberately unmapped
IR_VERSION = 8

# (tag, cx, cy, w, h, logits[3]) — normalised to the 512 px tile
QUERIES: list[tuple[str, float, float, float, float, tuple[float, float, float]]] = [
    ("building_a", 0.25, 0.25, 0.08, 0.08, (3.0, -6.0, -6.0)),
    ("building_probe", 0.30, 0.62, 0.06, 0.05, (2.0, -6.0, -6.0)),  # logit 0 also gets + PROBE · mean(tile)
    ("inactive_class", 0.55, 0.30, 0.05, 0.05, (-6.0, 4.0, -6.0)),
    ("out_of_vocabulary", 0.60, 0.70, 0.05, 0.05, (-6.0, -6.0, 5.0)),
    ("below_floor", 0.70, 0.20, 0.06, 0.06, (-3.0, -6.0, -6.0)),
    ("degenerate", 0.40, 0.45, -0.02, 0.04, (3.0, -6.0, -6.0)),
    ("non_finite", 0.45, 0.80, 0.05, 0.05, (float("nan"), -6.0, -6.0)),
    ("tile_edge", 0.985, 0.50, 0.06, 0.06, (3.0, -6.0, -6.0)),
]
PROBE = 0.25


def build_model(variant: str = "ok", queries: list[Any] | None = None, num_logits: int = NUM_LOGITS) -> bytes:
    """Serialised ONNX bytes. Variants: ``ok``; ``runtime_failure`` (out-of-range Gather on the input at run time)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    q = queries if queries is not None else QUERIES
    n = len(q)
    b = np.array([[[cx, cy, w, h] for _, cx, cy, w, h, _ in q]], dtype=np.float32)
    lg = np.array([[list(lo)[:num_logits] for *_, lo in q]], dtype=np.float32)
    p = np.zeros((1, n, num_logits), dtype=np.float32)
    if n > 1:
        p[0, 1, 0] = PROBE
    inits = [
        numpy_helper.from_array(b, "B"),
        numpy_helper.from_array(lg, "L"),
        numpy_helper.from_array(p, "P"),
        numpy_helper.from_array(np.zeros((1, n, 4), dtype=np.float32), "Z"),
    ]
    nodes = []
    src = INPUT
    if variant == "runtime_failure":
        inits.append(numpy_helper.from_array(np.array([5], dtype=np.int64), "bad_index"))
        nodes.append(helper.make_node("Gather", [INPUT, "bad_index"], ["gathered"], axis=0))
        src = "gathered"
    elif variant != "ok":
        raise ValueError(variant)
    nodes += [
        helper.make_node("ReduceMean", [src], ["m"], axes=[1, 2, 3], keepdims=0),
        helper.make_node("Mul", ["m", "P"], ["probe"]),
        helper.make_node("Add", ["L", "probe"], [LOGITS]),
        helper.make_node("Mul", ["m", "Z"], ["zero"]),
        helper.make_node("Add", ["B", "zero"], [BOXES]),
    ]
    s = V.TILE_SIZE
    graph = helper.make_graph(
        nodes,
        "aether_synthetic_test_model",
        [helper.make_tensor_value_info(INPUT, TensorProto.FLOAT, [1, 3, s, s])],
        [
            helper.make_tensor_value_info(BOXES, TensorProto.FLOAT, [1, n, 4]),
            helper.make_tensor_value_info(LOGITS, TensorProto.FLOAT, [1, n, num_logits]),
        ],
        initializer=inits,
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", V.ONNX_OPSET)],
        producer_name="aether-tests-synthetic",
        producer_version="1",
        ir_version=IR_VERSION,
    )
    onnx.checker.check_model(model)
    return bytes(model.SerializeToString(deterministic=True))


def manifest(model_bytes: bytes, num_queries: int | None = None, **overrides: Any) -> dict[str, Any]:
    m: dict[str, Any] = {
        "manifest_version": V.MODEL_MANIFEST_VERSION,
        "artifact_class": "synthetic_test",
        "model_id": V.SYNTHETIC_TEST_MODEL_PREFIX + "boundary",
        "model_version": "1",
        "model_family": "synthetic-test",
        "model_variant": "fixed-graph",
        "weights_id": "synthetic-test-constants-v1",
        "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
        "detector_contract": V.DETECTOR_VERSION,
        "runtime": "onnxruntime",
        "runtime_version": V.ORT_VERSION,
        "execution_provider": V.ORT_PROVIDER,
        "onnx_opset": V.ONNX_OPSET,
        "preprocessing_version": V.PREPROCESS_ID,
        "decoder_version": V.DECODER_ID,
        "input_name": INPUT,
        "input_size": V.TILE_SIZE,
        "output_boxes": BOXES,
        "output_logits": LOGITS,
        "num_queries": num_queries if num_queries is not None else len(QUERIES),
        "num_logits": NUM_LOGITS,
        "class_index_map": CLASS_MAP,
        "score_semantics": "uncalibrated_detector_score",
    }
    m.update(overrides)
    return m


def write(
    tmp: Path, variant: str = "ok", queries: list[Any] | None = None, **overrides: Any
) -> tuple[Path, Path, dict[str, Any]]:
    """Write ``model.onnx`` and ``manifest.json`` into ``tmp``; return (manifest_path, model_path, manifest dict)."""
    data = build_model(variant, queries)
    model_path = tmp / "model.onnx"
    model_path.write_bytes(data)
    nq = len(queries) if queries is not None else len(QUERIES)
    m = manifest(data, num_queries=nq, **overrides)
    manifest_path = tmp / "manifest.json"
    manifest_path.write_text(json.dumps(m, sort_keys=True))
    return manifest_path, model_path, m
