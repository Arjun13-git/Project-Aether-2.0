"""Synthetic Stage E dataset: seeded textures with painted rectangles, labelled by two invented test annotators.

Nothing here is an observation, a real label or a quality result. It exercises the dataset, leakage and metric code.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from pyproj import Transformer
from shapely.geometry import box, mapping

from aether.cv import versions as V
from aether.cv.dataset import store_tile
from aether.cv.detector import DetectorIdentity, RawDetection, TileKey, tile_tensor
from aether.cv.source import SourceCandidate, SourceImage, admit_source

EPSG, GSD, HALF_M = 32610, 0.6, 60.0  # 120 m AOI → a 264 px window
E0, N0 = 300, 2130  # block indices
BOXES = [[8000, 8000, 12000, 11000], [15000, 9000, 18000, 13000]]  # two buildings, 18–24 m sides
SMALL = [5000, 18000, 5500, 18500]  # 3.3 m: below the 4 m ignore limit

# (split, block east offset, block north offset, year)
PLAN = [
    ("train", 0, 0, 2020),
    ("train", 1, 0, 2020),
    ("val", 0, 1, 2020),
    ("test", 3, 0, 2022),
    ("test", 3, 1, 2020),
    ("test_hard_negative", 4, 0, 2022),
]


def aoi(de: int, dn: int) -> dict[str, Any]:
    cx, cy = (E0 + de + 0.5) * 2000, (N0 + dn + 0.5) * 2000
    t = Transformer.from_crs(f"EPSG:{EPSG}", "EPSG:4326", always_xy=True)
    sq = box(cx - HALF_M, cy - HALF_M, cx + HALF_M, cy + HALF_M)
    g = shapely.transform(sq, lambda xy: np.column_stack(t.transform(xy[:, 0], xy[:, 1])))
    return json.loads(json.dumps(mapping(g)))


def image(de: int, dn: int, year: int, seed: int) -> SourceImage:
    rng = np.random.default_rng(seed)
    px = rng.integers(60, 120, (3, 400, 400), dtype=np.uint8)
    cx, cy = (E0 + de + 0.5) * 2000, (N0 + dn + 0.5) * 2000
    c = SourceCandidate(
        source="synthetic",
        item_id=f"synthetic:stage-e-{seed}",
        acquisition=f"{year}-07-01",
        crs_epsg=EPSG,
        transform=(GSD, 0.0, cx - 200 * GSD, 0.0, -GSD, cy + 200 * GSD),
        pixels=px,
        naip_year=year,
    )
    return admit_source(c, aoi(de, dn))


def obj(b: Sequence[int]) -> dict[str, Any]:
    return {"class": "building", "box_q": list(b)}


def label(im: SourceImage, boxes: Sequence[Sequence[int]] = (*BOXES, SMALL), **over: Any) -> dict[str, Any]:
    d: dict[str, Any] = {
        "annotation_version": "cv.annotation.v2",
        "method": "manual",
        "item_id": im.item_id,
        "window_sha256": im.window_sha256,
        "width": im.width,
        "height": im.height,
        "first_pass": {
            "annotator": "ann-01",
            "started_at": "2026-01-01T09:00:00Z",
            "completed_at": "2026-01-01T09:40:00Z",
            "objects": [obj(b) for b in boxes],
        },
        "review": {
            "annotator": "ann-02",
            "started_at": "2026-01-02T14:00:00+01:00",
            "completed_at": "2026-01-02T14:30:00+01:00",
            "objects": [obj(b) for b in boxes],
        },
        "adjudication": None,
    }
    return d | over


def write_label(root: Path, d: dict[str, Any], sha: str | None = None) -> Path:
    (root / "labels").mkdir(exist_ok=True)
    p = root / "labels" / f"{sha or d['window_sha256']}.json"
    p.write_text(json.dumps(d))
    return p


def build_root(root: Path, plan: Sequence[tuple[str, int, int, int]] = PLAN) -> list[SourceImage]:
    out = []
    for i, (split, de, dn, year) in enumerate(plan):
        im = image(de, dn, year, seed=100 + i)
        store_tile(root, im, aoi(de, dn), split)
        d = label(im)
        if split == "test_hard_negative":
            d["review"]["objects"].append({"class": "confuser", "category": "parking_lot", "box_q": [1000, 1000, 6000, 6000]})
        write_label(root, d)
        out.append(im)
    return out


class ScriptedDetector:
    """Returns scripted window boxes for known windows. A test double: it detects nothing."""

    def __init__(self, scripts: Sequence[tuple[SourceImage, Sequence[tuple[float, Sequence[int]]]]]) -> None:
        self._by = {tile_tensor(im.rgb, TileKey(0, 0)).tobytes(): list(s) for im, s in scripts}
        self.identity = DetectorIdentity("fake", "aether.cv.fake", "1", "ab" * 32, ((0, "building"),), (("name", "fake"),))

    def detect(self, tensor: np.ndarray, tile: TileKey) -> list[RawDetection]:
        assert tile == TileKey(0, 0) and tensor.shape[-1] == V.TILE_SIZE
        return [RawDetection(i, 0, s, *(v / 100 for v in b)) for i, (s, b) in enumerate(self._by[tensor.tobytes()])]  # type: ignore[arg-type]
