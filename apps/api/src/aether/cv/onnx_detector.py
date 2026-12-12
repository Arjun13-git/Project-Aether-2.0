"""ONNX Runtime detector adapter (``cv.detector.v2`` §2.2, §4, §6, §8; Stage D, decoder repaired in v2).

The boundary is deliberately narrow:

    validated manifest + verified model bytes + one normalised tile tensor
        → ONNX Runtime (CPUExecutionProvider only, single-threaded, sequential)
        → structurally validated raw outputs
        → §6 decoding (per-query argmax over *mapped* class logits, sigmoid, normalised cx/cy/w/h → tile px)
        → ``RawDetection`` records with **no threshold**

Nothing else happens here: no NMS, clipping, geometry, AOI logic, matching, fusion or evidence. Those stay in
``cv.postprocess.v1`` and later stages. Non-finite values inside a structurally valid output reach postprocess step 0
as NaN scores or non-finite box values, which it drops and counts under its existing contract.

Safety properties:

- The model is read once from a server-configured path, hashed, and compared to the manifest's ``model_sha256``
  **before** a session exists. The session is created from those same bytes, so the file cannot be swapped
  between the check and the load. There is no download, cache, "latest" lookup or fallback model.
- Only ``CPUExecutionProvider`` is passed. Any other provider in the environment (e.g. Azure, CUDA) is never used.
- A model with external data cannot load from bytes, so a model cannot make the runtime open other files.
- Scores are ``uncalibrated_detector_score`` values, never probabilities.
"""

from __future__ import annotations

import hashlib
import math
import platform
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
import onnxruntime as ort

from aether.cv import versions as V
from aether.cv.detector import DetectorIdentity, RawDetection, TileKey
from aether.cv.errors import CvRefused
from aether.cv.model_manifest import ModelManifest, parse_manifest
from aether.settings import Settings, get_settings

MAX_MODEL_BYTES: Final = 1 << 30  # 1 GiB; RF-DETR Small exports are far smaller


def _unavailable(msg: str) -> CvRefused:
    return CvRefused("cv_model_unavailable", msg)


def read_verified(path: Path, expected_sha256: str) -> bytes:
    """Read the model bytes and verify them against the manifest. Missing, oversized or mismatched → refused."""
    try:
        size = path.stat().st_size
        if not path.is_file():
            raise _unavailable("model artifact is not a regular file")
        if size > MAX_MODEL_BYTES:
            raise _unavailable("model artifact exceeds the size limit")
        data = path.read_bytes()
    except FileNotFoundError:
        raise _unavailable("model artifact is missing") from None
    except OSError:
        raise _unavailable("model artifact is unreadable") from None
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise _unavailable("model artifact sha256 does not match the manifest")
    return data


def session_options() -> ort.SessionOptions:
    """detector §4 session options; every value comes from ``versions.ORT_SESSION_OPTIONS``."""
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(V.ORT_SESSION_OPTIONS["intra_op_num_threads"])
    so.inter_op_num_threads = int(V.ORT_SESSION_OPTIONS["inter_op_num_threads"])
    so.execution_mode = getattr(ort.ExecutionMode, V.ORT_SESSION_OPTIONS["execution_mode"])
    so.graph_optimization_level = getattr(ort.GraphOptimizationLevel, V.ORT_SESSION_OPTIONS["graph_optimization_level"])
    so.use_deterministic_compute = V.ORT_SESSION_OPTIONS["use_deterministic_compute"] == "true"
    so.log_severity_level = 3  # errors only; ORT never logs tensors or paths at this level
    return so


def platform_tag() -> dict[str, str]:
    """Recorded in provenance so cross-platform differences are attributable (detector §7). Never gating."""
    return {
        "machine": platform.machine(),
        "system": platform.system(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "onnxruntime": ort.__version__,
    }


def _check_signature(sess: ort.InferenceSession, m: ModelManifest) -> None:
    """The artifact must match its manifest exactly: one float input [1,3,512,512], two float outputs."""
    ins, outs = sess.get_inputs(), sess.get_outputs()
    s = V.TILE_SIZE
    if len(ins) != 1 or ins[0].name != m.input_name or ins[0].type != "tensor(float)" or list(ins[0].shape) != [1, 3, s, s]:
        raise _unavailable("model input does not match the manifest (one float tensor [1, 3, 512, 512])")
    want = {m.output_boxes: [1, m.num_queries, 4], m.output_logits: [1, m.num_queries, m.num_logits]}
    got = {o.name: (o.type, list(o.shape)) for o in outs}
    if set(got) != set(want) or any(got[n] != ("tensor(float)", shape) for n, shape in want.items()):
        raise _unavailable("model outputs do not match the manifest (float boxes [1,Q,4] and logits [1,Q,C])")


def decode(boxes: np.ndarray, logits: np.ndarray, mapped: Sequence[int]) -> list[RawDetection]:
    """cv.detector.v2 §6. ``boxes`` (Q, 4) normalised cx, cy, w, h; ``logits`` (Q, C); ``mapped`` the class indices of
    the manifest's ``class_index_map``. No threshold is applied.

    Per query, only the mapped logits are read. The selected class is the mapped index with the largest logit (ties go
    to the lower index); its score is the sigmoid of that logit, in float64. Unmapped slots, such as RF-DETR's trailing
    no-object slot, never compete and never produce a record: this matches upstream, which removes the background slot
    before ranking and scores every class with an independent sigmoid (rfdetr 1.13.1 ``export/_runtime/decode.py``).
    A non-finite mapped logit (NaN or ±inf) gives the record a NaN score, and a NaN box value stays NaN, so postprocess
    step 0 drops and counts the record (``non_finite``).
    """
    idx = np.asarray(sorted(set(mapped)), dtype=np.intp)
    if idx.size == 0 or idx[0] < 0 or idx[-1] >= logits.shape[1]:
        raise CvRefused("cv_inference_failed", "class_index_map does not index the model's logits")
    b = boxes.astype(np.float64)
    sub = logits[:, idx].astype(np.float64)
    finite = np.isfinite(sub).all(axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        prob = 1.0 / (1.0 + np.exp(-sub))
    s = float(V.TILE_SIZE)
    out: list[RawDetection] = []
    for q in range(b.shape[0]):
        j = int(np.argmax(sub[q])) if finite[q] else 0  # np.argmax returns the first maximum: ties → lower index
        cx, cy, w, h = (float(v) for v in b[q])
        out.append(
            RawDetection(
                query_index=q,
                class_index=int(idx[j]),
                score=float(prob[q, j]) if finite[q] else math.nan,
                xmin=(cx - w / 2.0) * s,
                ymin=(cy - h / 2.0) * s,
                xmax=(cx + w / 2.0) * s,
                ymax=(cy + h / 2.0) * s,
            )
        )
    return out


@dataclass(frozen=True)
class OnnxDetector:
    """A loaded, hash-verified ONNX model. Implements the ``Detector`` protocol."""

    manifest: ModelManifest
    identity: DetectorIdentity
    _session: Any = field(repr=False, compare=False)

    @classmethod
    def load(cls, manifest: ModelManifest, model_path: Path) -> OnnxDetector:
        if ort.__version__ != V.ORT_VERSION:
            raise _unavailable(f"onnxruntime {ort.__version__} is installed; {V.ORT_VERSION} is required")
        data = read_verified(model_path, manifest.model_sha256)
        identity = manifest.identity()  # validates vocabulary (cv_model_vocabulary_invalid)
        try:
            sess = ort.InferenceSession(data, sess_options=session_options(), providers=[V.ORT_PROVIDER])
        except Exception as exc:  # detector §8: a session creation error fails the run
            raise CvRefused("cv_inference_failed", f"ONNX Runtime could not create a session ({type(exc).__name__})") from None
        if sess.get_providers() != [V.ORT_PROVIDER]:
            raise _unavailable(f"session providers {sess.get_providers()} are not exactly [{V.ORT_PROVIDER}]")
        _check_signature(sess, manifest)
        return cls(manifest, identity, sess)

    @classmethod
    def from_files(cls, manifest_path: Path, model_path: Path) -> OnnxDetector:
        try:
            raw = manifest_path.read_bytes()
        except OSError:
            raise _unavailable("model manifest is missing or unreadable") from None
        return cls.load(parse_manifest(raw), model_path)

    def detect(self, tensor: np.ndarray, tile: TileKey) -> Sequence[RawDetection]:
        s = V.TILE_SIZE
        if tensor.shape != (1, 3, s, s) or tensor.dtype != np.float32 or not tensor.flags.c_contiguous:
            raise CvRefused("cv_inference_failed", "input tensor is not a C-contiguous float32 [1, 3, 512, 512]")
        m = self.manifest
        try:
            res = self._session.run([m.output_boxes, m.output_logits], {m.input_name: tensor})
        except Exception as exc:  # detector §8: any inference exception fails the whole run
            msg = f"inference failed on tile ({tile.row}, {tile.col}): {type(exc).__name__}"
            raise CvRefused("cv_inference_failed", msg) from None
        if len(res) != 2:
            raise CvRefused("cv_inference_failed", "model returned an unexpected number of outputs")
        boxes, logits = res
        shapes_ok = (
            isinstance(boxes, np.ndarray)
            and isinstance(logits, np.ndarray)
            and boxes.dtype == np.float32
            and logits.dtype == np.float32
            and boxes.shape == (1, m.num_queries, 4)
            and logits.shape == (1, m.num_queries, m.num_logits)
        )
        if not shapes_ok:
            raise CvRefused("cv_inference_failed", "model output structure differs from the manifest")
        return decode(boxes[0], logits[0], [i for i, _ in self.identity.class_index_map])


def load_served_detector(settings: Settings | None = None) -> OnnxDetector:
    """The only serving entry point. Paths come from server settings; the model must be a production artifact.

    No production artifact exists before Stage E, so this currently always refuses with ``cv_model_unavailable``.
    """
    s = settings or get_settings()
    if s.cv_model_manifest_path is None or s.cv_model_path is None:
        raise _unavailable("no served CV model is configured (production detector artifact not yet available)")
    try:
        raw = Path(s.cv_model_manifest_path).read_bytes()
    except OSError:
        raise _unavailable("configured model manifest is missing or unreadable") from None
    manifest = parse_manifest(raw)
    if manifest.artifact_class != "production":
        raise _unavailable("only a production model artifact can be served; synthetic_test models are test-only")
    return OnnxDetector.load(manifest, Path(s.cv_model_path))
