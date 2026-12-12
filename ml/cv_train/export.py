"""RF-DETR Small → ONNX, checked against cv.detector.v2 before a production manifest can exist (offline only).

    uv run --locked python export.py probe  --out DIR
    uv run --locked python export.py export --checkpoint BEST.pth --run RUN.json --dataset ROOT --version N --out DIR

``probe`` exports a **randomly initialised** model. It needs no weights and no data and proves only the graph's
structure. It never writes a manifest. ``export`` takes a trained checkpoint and writes ``cv_model_manifest.json``
only if every check passes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch
from train import chips

from aether.cv import versions as V
from aether.cv.canonical import canonical_bytes, canonical_sha256
from aether.cv.dataset import build_manifest
from aether.cv.detector import TileKey, tile_tensor
from aether.cv.model_manifest import parse_manifest
from aether.cv.onnx_detector import decode, session_options

NUM_CLASSES = 1  # building
# Upstream's head has one slot per class plus a trailing no-object slot (rfdetr 1.13.1, export/_runtime/adapters.py).
CLASS_INDEX_MAP = [[0, "building"]]
NUM_LOGITS = NUM_CLASSES + 1
INPUT, BOXES, LOGITS = "input", "dets", "labels"  # rfdetr 1.13.1, export/prepare.py
# Parity with PyTorch is informational (cv.eval.v2 §2): the maxima are recorded as measured. RF-DETR ranks its proposals
# with a TopK, so two proposals with nearly equal scores can swap slots between runtimes and change both queries. Only a
# gross disagreement rejects an export; this share is an untuned sanity limit, not a quality threshold.
PARITY_SCORE = 1e-3
PARITY_BOX_PX = 0.5
PARITY_MIN_SHARE = 0.95


class ExportRejected(Exception):
    pass


def onnx_export(model: Any, out: Path) -> bytes:
    s = V.TILE_SIZE
    path = model.export(output_dir=str(out), opset_version=V.ONNX_OPSET, shape=(s, s), batch_size=1, verbose=False)
    return Path(path).read_bytes()


def check_graph(data: bytes) -> dict[str, Any]:
    """The exported graph must have exactly the interface the served adapter checks for."""
    import onnx
    import onnxruntime as ort

    g = onnx.load_model_from_string(data)
    opset = {o.domain: o.version for o in g.opset_import}
    ops = sorted({n.op_type for n in g.graph.node})
    sess = ort.InferenceSession(data, sess_options=session_options(), providers=[V.ORT_PROVIDER])
    ins = [(i.name, i.type, list(i.shape)) for i in sess.get_inputs()]
    outs = [(o.name, o.type, list(o.shape)) for o in sess.get_outputs()]
    s = V.TILE_SIZE
    nq = outs[0][2][1]
    want_in = [(INPUT, "tensor(float)", [1, 3, s, s])]
    want_out = [(BOXES, "tensor(float)", [1, nq, 4]), (LOGITS, "tensor(float)", [1, nq, NUM_LOGITS])]
    producers = {t: n.op_type for n in g.graph.node for t in n.output}
    problems = []
    if opset != {"": V.ONNX_OPSET}:
        problems.append(f"opset {opset}")
    if (ins, outs) != (want_in, want_out):
        problems.append(f"signature {ins} → {outs}")
    if "NonMaxSuppression" in ops:
        problems.append("the graph performs suppression")
    if producers.get(LOGITS) in ("Sigmoid", "Softmax"):
        problems.append("the graph already activates the class scores")
    if any(t.external_data for t in g.graph.initializer):
        problems.append("external data")
    if problems:
        raise ExportRejected("; ".join(problems))
    return {"opset": opset[""], "ir_version": g.ir_version, "num_queries": nq, "num_logits": NUM_LOGITS, "ops": ops}


def check_behaviour(model: Any, data: bytes, tiles: list[np.ndarray]) -> dict[str, Any]:
    """Aether's tensor, runtime and decoder against upstream's own preprocessing, PyTorch model and postprocess."""
    import onnxruntime as ort
    from PIL import Image
    from rfdetr.export._runtime.preprocess import preprocess_to_nchw
    from rfdetr.models.postprocess import PostProcess

    if any(t.shape != (3, V.TILE_SIZE, V.TILE_SIZE) for t in tiles) or not tiles:
        raise ValueError("compare 512 px tiles only: upstream resizes anything else")
    sess = ort.InferenceSession(data, sess_options=session_options(), providers=[V.ORT_PROVIDER])
    net = model.model.model.cpu().eval()
    s = V.TILE_SIZE
    out: dict[str, Any] = {
        "tiles": len(tiles),
        "preprocess_max_abs": 0.0,
        "parity_queries_agreeing": 0,
        "parity_score_max_abs": 0.0,
        "parity_box_px_max_abs": 0.0,
        "decoder_score_max_abs": 0.0,
        "decoder_box_px_max_abs": 0.0,
        "repeat_identical": True,
        "queries": 0,
        # Informational: queries whose no-object logit exceeds their building logit. Retired cv.detector.v1 would have
        # dropped these; cv.detector.v2 never reads the no-object slot, so they are decoded like every other query.
        "queries_no_object_logit_higher": 0,
        "queries_no_object_logit_higher_at_or_above_floor": 0,
        "queries_decoded_outside_class_map": 0,
    }

    def worst(key: str, a: np.ndarray, b: np.ndarray) -> None:
        out[key] = max(out[key], float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()))

    for rgb in tiles:
        x = tile_tensor(rgb, TileKey(0, 0))
        worst("preprocess_max_abs", x, preprocess_to_nchw(Image.fromarray(rgb.transpose(1, 2, 0)), s, s))
        boxes, logits = sess.run([BOXES, LOGITS], {INPUT: x})
        again = sess.run([BOXES, LOGITS], {INPUT: x})
        out["repeat_identical"] &= boxes.tobytes() == again[0].tobytes() and logits.tobytes() == again[1].tobytes()
        with torch.no_grad():
            pt = net(torch.from_numpy(x))
        pt_boxes, pt_prob = pt["pred_boxes"].numpy() * s, pt["pred_logits"].sigmoid().numpy()
        prob = 1 / (1 + np.exp(-logits.astype(np.float64)))
        worst("parity_box_px_max_abs", boxes * s, pt_boxes)
        worst("parity_score_max_abs", prob, pt_prob)
        near = (np.abs(boxes * s - pt_boxes).max(-1) <= PARITY_BOX_PX) & (np.abs(prob - pt_prob).max(-1) <= PARITY_SCORE)
        out["parity_queries_agreeing"] += int(near.sum())
        # Upstream ranks every (query, class) pair; take its rows for class 0 and compare with ours query by query.
        raw = {"pred_boxes": torch.from_numpy(boxes), "pred_logits": torch.from_numpy(logits)}
        nq = boxes.shape[1]
        sc, lab, bx, qi = (t[0].numpy() for t in PostProcess(nq * NUM_LOGITS).select_queries(raw, torch.tensor([[s, s]])))
        theirs = {int(q): (float(p), b) for p, c, b, q in zip(sc, lab, bx, qi, strict=True) if c == 0}
        mapped = [i for i, _ in CLASS_INDEX_MAP]
        for d in decode(boxes[0], logits[0], mapped):
            score, box = theirs[d.query_index]
            out["queries"] += 1
            if d.class_index not in mapped:
                out["queries_decoded_outside_class_map"] += 1
                continue
            if logits[0, d.query_index, NUM_LOGITS - 1] > logits[0, d.query_index, 0]:
                out["queries_no_object_logit_higher"] += 1
                out["queries_no_object_logit_higher_at_or_above_floor"] += int(score >= V.TAU_FLOOR)
            worst("decoder_score_max_abs", np.array([d.score]), np.array([score]))
            # upstream clamps to the tile; cv.postprocess.v1 step 1 clips to the window later
            worst("decoder_box_px_max_abs", np.clip([d.xmin, d.ymin, d.xmax, d.ymax], 0, s), box)
    return out


def verdict(b: dict[str, Any]) -> list[str]:
    """Reasons the export cannot be described by cv.detector.v2 as implemented. Empty means it can."""
    why = []
    if b["preprocess_max_abs"] > 1e-5:
        why.append("preprocessing differs from upstream")
    if b["parity_queries_agreeing"] < PARITY_MIN_SHARE * b["queries"]:
        why.append("ONNX output differs from PyTorch")
    if b["decoder_score_max_abs"] > 1e-6 or b["decoder_box_px_max_abs"] > 1e-2:
        why.append("decoded boxes or scores differ from upstream")
    if not b["repeat_identical"]:
        why.append("repeated inference is not byte-identical")
    if b["queries_decoded_outside_class_map"]:
        why.append("the decoder emitted a class index outside the class map (cv.detector.v2 §6 forbids it)")
    return why


def synthetic_tiles(n: int = 4) -> list[np.ndarray]:
    rng = np.random.default_rng(0)
    return [rng.integers(0, 256, (3, V.TILE_SIZE, V.TILE_SIZE), dtype=np.uint8) for _ in range(n)]


def probe(out: Path) -> dict[str, Any]:
    from rfdetr import RFDETRSmall

    torch.manual_seed(0)
    model = RFDETRSmall(pretrain_weights=None, num_classes=NUM_CLASSES, device="cpu")
    data = onnx_export(model, out)
    b = check_behaviour(model, data, synthetic_tiles())
    return {
        "kind": "structural_probe.random_weights",
        "rfdetr": metadata.version("rfdetr"),
        "graph": check_graph(data),
        "behaviour": b,
        "verdict": verdict(b),
    }


def export(a: argparse.Namespace) -> dict[str, Any]:
    from rfdetr import RFDETRSmall

    run = json.loads(Path(a.run).read_bytes())
    ds = build_manifest(a.dataset)
    if ds.synthetic or ds.version != run["training_dataset_sha256"]:
        raise ExportRejected("the run record does not match this dataset, or the dataset is synthetic")
    if hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest() != run["checkpoint_sha256"]:
        raise ExportRejected("the checkpoint is not the one the run record describes")
    model = RFDETRSmall(pretrain_weights=str(Path(a.checkpoint).resolve()), num_classes=NUM_CLASSES, device="cpu")
    data = onnx_export(model, a.out)
    graph = check_graph(data)
    b = check_behaviour(model, data, [c for t in ds.of("val") for *_, c in chips(t.image.rgb)])
    if why := verdict(b):
        raise ExportRejected("; ".join(why))
    manifest = {
        "manifest_version": V.MODEL_MANIFEST_VERSION,
        "artifact_class": "production",
        "model_id": V.PRODUCTION_MODEL_ID,
        "model_version": a.version,
        "model_family": "rf-detr",
        "model_variant": "RFDETRSmall",
        "weights_id": f"aether-cv-building-{run['checkpoint_sha256'][:16]}",
        "model_sha256": hashlib.sha256(data).hexdigest(),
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
        "num_queries": graph["num_queries"],
        "num_logits": NUM_LOGITS,
        "class_index_map": CLASS_INDEX_MAP,
        "score_semantics": "uncalibrated_detector_score",
        "base_weights_sha256": run["base_weights_sha256"],
        "training_dataset_sha256": ds.version,
        "training_config_sha256": run["training_config_sha256"],
        "training_seed": run["config"]["seed"],
        "export_toolchain": {p: metadata.version(p) for p in ("rfdetr", "torch", "torchvision", "onnx")},
    }
    raw = canonical_bytes(manifest)
    parse_manifest(raw)  # the served parser must accept it
    (a.out / "cv_model_manifest.json").write_bytes(raw)
    return {"graph": graph, "behaviour": b, "manifest_sha256": canonical_sha256(manifest)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    e = sub.add_parser("export")
    for q in (p, e):
        q.add_argument("--out", required=True, type=Path)
    e.add_argument("--checkpoint", required=True)
    e.add_argument("--run", required=True)
    e.add_argument("--dataset", required=True, type=Path)
    e.add_argument("--version", required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    report = probe(a.out) if a.cmd == "probe" else export(a)
    (a.out / "export_report.json").write_bytes(canonical_bytes(report))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
