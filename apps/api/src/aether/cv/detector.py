"""Detector interface, frozen vocabulary, tiling and the Stage C fake detector (``cv.detector.v2``).

The interface is vendor-neutral. A detector receives one normalised 512 × 512 tile tensor and returns per-query
records in tile pixels. Vendor decoding (mapped-class argmax and sigmoid, detector §6) belongs inside a real adapter
(``onnx_detector``, Stage D). :class:`FakeDetector` (Stage C) is scripted, has no ML dependency and never reads
pixel values. No detector's scores are probabilities.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Final, Protocol

import numpy as np

from aether.cv import versions as V
from aether.cv.canonical import canonical_sha256, sha256_hex
from aether.cv.errors import CvRefused

# --- vocabulary (frozen, civilian; detector §3) ------------------------------------------------------------
ACTIVE_CLASSES: Final = ("building",)
DEFERRED_CLASSES: Final = ("solar_array",)
VOCABULARY: Final = frozenset(ACTIVE_CLASSES + DEFERRED_CLASSES)
# Permanently excluded. Any of these names in a model's class map refuses the model at load.
EXCLUDED_CLASSES: Final = frozenset(
    {
        "person",
        "people",
        "pedestrian",
        "vehicle",
        "car",
        "truck",
        "bus",
        "van",
        "motorcycle",
        "bicycle",
        "train",
        "aircraft",
        "airplane",
        "plane",
        "helicopter",
        "drone",
        "ship",
        "boat",
        "vessel",
        "military",
        "military_vehicle",
        "tank",
        "weapon",
        "missile",
        "launcher",
        "artillery",
    }
)
SCORE_SEMANTICS: Final = "uncalibrated_detector_score"


FAKE_MODEL_ID: Final = "aether.cv.fake"


def validate_class_index_map(class_index_map: Sequence[tuple[int, str]]) -> None:
    """Unique non-negative indices, every class inside the frozen civilian vocabulary (detector §3)."""
    idx = [i for i, _ in class_index_map]
    if len(set(idx)) != len(idx) or any(not isinstance(i, int) or isinstance(i, bool) or i < 0 for i in idx):
        raise CvRefused("cv_model_vocabulary_invalid", "class indices must be unique non-negative integers")
    for _, name in class_index_map:
        if name in EXCLUDED_CLASSES or name not in VOCABULARY:
            raise CvRefused("cv_model_vocabulary_invalid", f"class {name!r} is outside the frozen civilian vocabulary")


def _validate_provenance(kind: str, model_id: str, manifest: Mapping[str, str]) -> None:
    """Synthetic and production identities can never be confused (Stage E repair; fail closed).

    - The fake detector is always ``aether.cv.fake``.
    - An ONNX identity states its ``artifact_class``. A ``synthetic_test`` one carries the synthetic model-ID prefix
      and never an RF-DETR family. A ``production`` one is exactly the production model ID and family ``rf-detr``.
    """
    if kind == "fake":
        if model_id != FAKE_MODEL_ID:
            raise CvRefused("cv_model_unavailable", f"the fake detector is always {FAKE_MODEL_ID!r}")
        return
    cls = manifest.get("artifact_class")
    family = manifest.get("model_family", "")
    synthetic_id = model_id.startswith(V.SYNTHETIC_TEST_MODEL_PREFIX)
    if cls == "synthetic_test":
        ok = synthetic_id and family == "synthetic-test"
    elif cls == "production":
        ok = model_id == V.PRODUCTION_MODEL_ID and not synthetic_id and family == "rf-detr"
    else:
        ok = False
    if not ok:
        raise CvRefused("cv_model_unavailable", "detector provenance is inconsistent (synthetic_test vs production)")


@dataclass(frozen=True)
class DetectorIdentity:
    """Detector metadata, kept separate from detections (detector §2.2a)."""

    detector_kind: str  # "fake" | "onnx"
    model_id: str
    model_version: str
    model_sha256: str
    class_index_map: tuple[tuple[int, str], ...]
    runtime: tuple[tuple[str, str], ...]
    input_size: int = V.TILE_SIZE
    score_semantics: str = SCORE_SEMANTICS
    detector_contract: str = V.DETECTOR_VERSION
    # ONNX detectors (Stage D): sorted (key, value) string pairs from the validated model manifest
    # (``model_manifest.ModelManifest.identity_pairs``). Empty for the fake detector, and then omitted from
    # ``as_dict`` so Stage C identities, request keys and hashes are unchanged.
    manifest: tuple[tuple[str, str], ...] = ()

    @property
    def synthetic(self) -> bool:
        """The one canonical synthetic-provenance predicate (Stage E repair). Every consumer that decides whether to
        mark output ``cv_synthetic_detector`` (evidence, fusion, persistence, evaluation) must use this and never
        test ``detector_kind`` itself. True for the Stage C fake detector and for any ``synthetic_test`` ONNX model.
        ``validate`` guarantees that a ``False`` here can only come from a ``production`` manifest identity."""
        return self.detector_kind == "fake" or dict(self.manifest).get("artifact_class") == "synthetic_test"

    def validate(self) -> None:
        if self.detector_kind not in ("fake", "onnx"):
            raise CvRefused("cv_model_unavailable", f"unknown detector kind {self.detector_kind!r}")
        if (self.detector_kind == "onnx") != bool(self.manifest):
            raise CvRefused("cv_model_unavailable", "an ONNX detector requires a model manifest; the fake detector has none")
        _validate_provenance(self.detector_kind, self.model_id, dict(self.manifest))
        if len(self.model_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.model_sha256):
            raise CvRefused("cv_model_unavailable", "model_sha256 must be 64 lowercase hex characters")
        validate_class_index_map(self.class_index_map)
        if self.input_size != V.TILE_SIZE or self.score_semantics != SCORE_SEMANTICS:
            raise CvRefused("cv_model_unavailable", "detector input size or score semantics differ from cv.detector")

    def class_of(self, index: int) -> str | None:
        return dict(self.class_index_map).get(index)

    def as_dict(self) -> dict[str, object]:
        return {
            "detector_contract": self.detector_contract,
            "detector_kind": self.detector_kind,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "model_sha256": self.model_sha256,
            "class_index_map": [[i, c] for i, c in self.class_index_map],
            "input_size": self.input_size,
            "score_semantics": self.score_semantics,
            "runtime": dict(self.runtime),
        } | ({"manifest": dict(self.manifest)} if self.manifest else {})


@dataclass(frozen=True)
class RawDetection:
    """One per-query detector record in **tile** pixel coordinates (no threshold applied)."""

    query_index: int
    class_index: int
    score: float
    xmin: float
    ymin: float
    xmax: float
    ymax: float


@dataclass(frozen=True)
class TileKey:
    row: int  # tile row origin in window pixels
    col: int  # tile column origin in window pixels


class Detector(Protocol):
    identity: DetectorIdentity

    def detect(self, tensor: np.ndarray, tile: TileKey) -> Sequence[RawDetection]: ...


# --- tiling (detector §5) ---------------------------------------------------------------------------------


def tile_origins(n: int, size: int = V.TILE_SIZE, stride: int = V.TILE_STRIDE) -> tuple[int, ...]:
    """Origins ``0, stride, …``; the last is anchored at ``max(0, n − size)``; duplicates removed."""
    if n <= size:
        return (0,)
    out = [*range(0, n - size, stride), n - size]
    return tuple(sorted(set(out)))


def core_bounds(origins: Sequence[int], n: int, size: int = V.TILE_SIZE) -> tuple[tuple[int, int], ...]:
    """Core intervals ``[lo, hi)`` in hundredths of a pixel (postprocess §3 step 2).

    The boundary between consecutive origins is the midpoint of their overlap, ``(o_{i+1} + o_i + size) / 2``.
    The last interval is closed at ``n`` (represented here as ``hi = n·100 + 1``).
    """
    q = V.COORD_Q
    cuts = [(o2 + o1 + size) * q // 2 for o1, o2 in pairwise(origins)]
    lows = [0, *cuts]
    highs = [*cuts, n * q + 1]
    return tuple(zip(lows, highs, strict=True))


def tile_tensor(rgb: np.ndarray, tile: TileKey) -> np.ndarray:
    """Normalised NCHW float32 tensor for one tile; the high side is zero-padded (uint8 0) before normalising."""
    s = V.TILE_SIZE
    block = np.zeros((3, s, s), dtype=np.uint8)
    part = rgb[:, tile.row : tile.row + s, tile.col : tile.col + s]
    block[:, : part.shape[1], : part.shape[2]] = part
    x = block.astype(np.float32) / np.float32(255.0)
    mean = np.asarray(V.NORM_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(V.NORM_STD, dtype=np.float32).reshape(3, 1, 1)
    return np.ascontiguousarray(((x - mean) / std)[None, ...], dtype=np.float32)


@dataclass(frozen=True)
class TileRun:
    tile: TileKey
    ran: bool
    tensor_sha256: str | None
    detections: tuple[RawDetection, ...]


@dataclass(frozen=True)
class InferenceResult:
    identity: DetectorIdentity
    row_origins: tuple[int, ...]
    col_origins: tuple[int, ...]
    tiles: tuple[TileRun, ...]
    input_tensors_sha256: str

    @property
    def tiles_run(self) -> int:
        return sum(1 for t in self.tiles if t.ran)

    @property
    def tiles_skipped(self) -> int:
        return sum(1 for t in self.tiles if not t.ran)


def run_detector(detector: Detector, rgb: np.ndarray, inspectable: np.ndarray) -> InferenceResult:
    """Tile the window in row-major order and run the detector on every tile that passes the skip rule.

    Any exception inside the detector fails the whole run (``cv_inference_failed``). A partial run never emits
    detections (detector §8).
    """
    detector.identity.validate()
    _, h, w = rgb.shape
    rows, cols = tile_origins(h), tile_origins(w)
    s = V.TILE_SIZE
    runs: list[TileRun] = []
    digests: list[str] = []
    for r in rows:
        for c in cols:
            key = TileKey(r, c)
            frac = float(inspectable[r : r + s, c : c + s].sum()) / float(s * s)
            if frac < V.TILE_MIN_INSPECTABLE_FRACTION:
                runs.append(TileRun(key, False, None, ()))
                continue
            tensor = tile_tensor(rgb, key)
            digest = sha256_hex(tensor.tobytes(order="C"))
            try:
                dets = tuple(detector.detect(tensor, key))
            except CvRefused:
                raise
            except Exception as exc:
                raise CvRefused("cv_inference_failed", f"detector failed on tile ({r}, {c})") from exc
            runs.append(TileRun(key, True, digest, dets))
            digests.append(digest)
    joined = sha256_hex("".join(digests).encode("ascii"))
    return InferenceResult(detector.identity, rows, cols, tuple(runs), joined)


# --- fake detector (Stage C only) -------------------------------------------------------------------------


@dataclass(frozen=True)
class ScriptedBox:
    """A scripted output.

    ``tile is None``: the box is in window pixels and is emitted, translated to tile coordinates, by every tile whose
    extent it overlaps with positive area. This emulates the duplicates real overlapping tiles produce.
    ``tile`` set: the record is emitted verbatim (tile coordinates) by that tile only. This is used for malformed
    or non-finite records.
    """

    class_index: int
    score: float
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    tile: TileKey | None = None
    tag: str = ""


def _jsonable(v: float) -> object:
    return v if np.isfinite(v) else repr(float(v))


@dataclass(frozen=True)
class FakeDetector:
    """Deterministic scripted detector. It reads no pixels and claims no real-model performance.

    One fake *model* holds a script per synthetic item (``scripts``). Its identity (``model_sha256``) covers every
    script, so A and B runs share one model identity, as real comparisons require. :meth:`for_item` binds the
    script that ``detect`` emits; binding does not change the identity.
    """

    scripts: tuple[tuple[str, tuple[ScriptedBox, ...]], ...]
    class_index_map: tuple[tuple[int, str], ...] = ((0, "building"),)
    active: str | None = None
    identity: DetectorIdentity = field(init=False, compare=False)

    def __post_init__(self) -> None:
        payload = {
            "fake": "aether.cv.fake.v1",
            "class_index_map": [[i, c] for i, c in self.class_index_map],
            "scripts": {
                item: [
                    {
                        "class_index": b.class_index,
                        "score": _jsonable(b.score),
                        "box": [_jsonable(b.xmin), _jsonable(b.ymin), _jsonable(b.xmax), _jsonable(b.ymax)],
                        "tile": None if b.tile is None else [b.tile.row, b.tile.col],
                        "tag": b.tag,
                    }
                    for b in boxes
                ]
                for item, boxes in self.scripts
            },
        }
        ident = DetectorIdentity(
            detector_kind="fake",
            model_id=FAKE_MODEL_ID,
            model_version="1",
            model_sha256=canonical_sha256(payload),
            class_index_map=self.class_index_map,
            runtime=(("name", "fake"),),
        )
        object.__setattr__(self, "identity", ident)

    def for_item(self, item_id: str) -> FakeDetector:
        if item_id not in dict(self.scripts):
            raise ValueError(f"no fake script for {item_id!r}")
        return FakeDetector(self.scripts, self.class_index_map, item_id)

    def detect(self, tensor: np.ndarray, tile: TileKey) -> Sequence[RawDetection]:
        if tensor.shape != (1, 3, V.TILE_SIZE, V.TILE_SIZE) or tensor.dtype != np.float32:
            raise ValueError("fake detector received a tensor of the wrong shape or dtype")
        if self.active is None:
            raise ValueError("fake detector is not bound to an item (use for_item)")
        s = V.TILE_SIZE
        out: list[RawDetection] = []
        for q, b in enumerate(dict(self.scripts)[self.active]):
            if b.tile is not None:
                if b.tile == tile:
                    out.append(RawDetection(q, b.class_index, b.score, b.xmin, b.ymin, b.xmax, b.ymax))
                continue
            ix = min(b.xmax, tile.col + s) - max(b.xmin, tile.col)
            iy = min(b.ymax, tile.row + s) - max(b.ymin, tile.row)
            if ix > 0 and iy > 0:
                out.append(
                    RawDetection(
                        q, b.class_index, b.score, b.xmin - tile.col, b.ymin - tile.row, b.xmax - tile.col, b.ymax - tile.row
                    )
                )
        return out


def identity_from_mapping(d: Mapping[str, object]) -> DetectorIdentity:
    """Rebuild an identity from its ``as_dict`` form (used when reloading persisted runs)."""
    cim = d["class_index_map"]
    rt = d["runtime"]
    mf = d.get("manifest", {})
    assert isinstance(cim, list) and isinstance(rt, dict) and isinstance(mf, dict)
    return DetectorIdentity(
        detector_kind=str(d["detector_kind"]),
        model_id=str(d["model_id"]),
        model_version=str(d["model_version"]),
        model_sha256=str(d["model_sha256"]),
        class_index_map=tuple((int(i), str(c)) for i, c in cim),
        runtime=tuple((str(k), str(v)) for k, v in sorted(rt.items())),
        input_size=int(d["input_size"]),  # type: ignore[call-overload]
        score_semantics=str(d["score_semantics"]),
        detector_contract=str(d["detector_contract"]),
        manifest=tuple((str(k), str(v)) for k, v in sorted(mf.items())),
    )
