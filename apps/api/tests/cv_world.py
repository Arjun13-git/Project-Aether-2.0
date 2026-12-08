"""Synthetic CV world (Stage C): an explicit, seeded, georeferenced image pair and scripted detections.

Nothing here is an observation. Every item ID starts with ``synthetic:``, and the imagery is a seeded texture with
painted rectangles. It is generated in code and never committed (ADR-023). The georeference (EPSG:32610 near
Davis, CA) exists only so that CRS, area and fusion logic can be exercised. It claims nothing about that place.
"""

from __future__ import annotations

import uuid
from datetime import date
from functools import cache
from itertools import pairwise
from typing import Any

import numpy as np
import shapely
from pyproj import Transformer
from scipy import ndimage
from shapely.geometry import box, mapping

from aether.cv.detector import FakeDetector, ScriptedBox, TileKey
from aether.cv.fusion import JointValidGrid, SpectralContext, SpectralEvent
from aether.cv.source import SourceCandidate

EPSG = 32610
GSD = 0.6
CX, CY = 609_000.0, 4_266_000.0
IMG_W, IMG_H = 1200, 1100
X0, Y0 = CX - IMG_W * GSD / 2, CY + IMG_H * GSD / 2  # item image origin (upper-left)
AOI_HALF = 150.0
DATE_A, DATE_B = "2022-07-15T18:30:00Z", "2024-07-20T18:45:00Z"
SHIFT_ROWS, SHIFT_COLS = 2, 3  # B content displaced by (+2 rows, +3 cols) relative to A
NODATA_PATCH = (450, 520, 450, 520)  # window rows r0:r1, cols c0:c1 set to nodata in B
CLASS_MAP = ((0, "building"), (1, "solar_array"))


def aoi_record(half: float = AOI_HALF, cx: float = CX, cy: float = CY, aoi_id: str | None = None) -> dict[str, Any]:
    t = Transformer.from_crs(f"EPSG:{EPSG}", "EPSG:4326", always_xy=True)
    g = shapely.transform(
        box(cx - half, cy - half, cx + half, cy + half), lambda xy: np.column_stack(t.transform(xy[:, 0], xy[:, 1]))
    )
    return {
        "id": aoi_id or str(uuid.UUID(int=1)),
        "geometry_hash": "synthetic-aoi",
        "geometry": mapping(g),
        "project_id": uuid.UUID(int=2),
    }


@cache
def _texture(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = ndimage.gaussian_filter(rng.normal(size=(IMG_H + 40, IMG_W + 40)), 3.0)
    t = (t - t.min()) / (t.max() - t.min())
    return (60 + 140 * t).astype(np.uint8)


def _image(seed: int, d_rows: int, d_cols: int) -> np.ndarray:
    base = _texture(seed)
    # content displacement: output(r, c) = base(r − d_rows, c − d_cols), drawn from the padded texture
    sub = base[20 - d_rows : 20 - d_rows + IMG_H, 20 - d_cols : 20 - d_cols + IMG_W]
    rgb = np.stack([sub, np.clip(sub.astype(int) + 10, 0, 255).astype(np.uint8), sub // 2 + 50])
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def candidate(
    which: str = "a",
    *,
    seed: int = 7,
    item_id: str | None = None,
    acquisition: str | None = None,
    epsg: int = EPSG,
    gsd: float = GSD,
    pixels: np.ndarray | None = None,
    nodata_patch: bool = False,
    window_origin: tuple[int, int] | None = None,
    **kw: Any,
) -> SourceCandidate:
    d = (SHIFT_ROWS, SHIFT_COLS) if which == "b" else (0, 0)
    px = pixels if pixels is not None else _image(seed, *d)
    if nodata_patch:
        px = px.copy()
        r0, r1, c0, c1 = NODATA_PATCH
        wr, wc = window_origin or (0, 0)
        px[:, wr + r0 : wr + r1, wc + c0 : wc + c1] = 0
    return SourceCandidate(
        source=kw.pop("source", "synthetic"),
        item_id=item_id or f"synthetic:cv-world-{which}",
        acquisition=acquisition or (DATE_A if which == "a" else DATE_B),
        crs_epsg=epsg,
        transform=(gsd, 0.0, X0, 0.0, -gsd, Y0),
        pixels=px,
        nodata=0,
        **kw,
    )


ITEM_A, ITEM_B = "synthetic:cv-world-a", "synthetic:cv-world-b"
ROW_ORIGINS, COL_ORIGINS = (0, 52), (0, 54)  # the 566 (W) × 564 (H) px world window (asserted in tests)


def fake(scripts: dict[str, list[ScriptedBox]] | None = None) -> FakeDetector:
    s = scripts if scripts is not None else {ITEM_A: script_a(), ITEM_B: script_b()}
    return FakeDetector(tuple((k, tuple(v)) for k, v in sorted(s.items())), CLASS_MAP)


def sb(x0: float, y0: float, x1: float, y1: float, score: float, cls: int = 0, tag: str = "") -> ScriptedBox:
    """A window-pixel box, emitted by every tile it overlaps (cross-tile duplicates are real)."""
    return ScriptedBox(cls, score, x0, y0, x1, y1, None, tag)


def _core_origin(v: float, origins: tuple[int, ...]) -> int:
    cuts = [(o2 + o1 + 512) / 2 for o1, o2 in pairwise(origins)]
    for o, cut in zip(origins, [*cuts, float("inf")], strict=True):
        if v < cut:
            return o
    raise AssertionError


def tb(x0: float, y0: float, x1: float, y1: float, score: float, cls: int = 0, tag: str = "") -> ScriptedBox:
    """A window-pixel record emitted verbatim (tile coordinates) by the single tile whose core holds its centre.

    Used for records that must reach postprocess exactly once (malformed, non-finite, near-duplicates).
    """
    cx = (x0 + x1) / 2 if np.isfinite(x0) and np.isfinite(x1) else 50.0
    cy = (y0 + y1) / 2 if np.isfinite(y0) and np.isfinite(y1) else 50.0
    tile = TileKey(_core_origin(cy, ROW_ORIGINS), _core_origin(cx, COL_ORIGINS))
    return ScriptedBox(cls, score, x0 - tile.col, y0 - tile.row, x1 - tile.col, y1 - tile.row, tile, tag)


def script_a() -> list[ScriptedBox]:
    """Window-pixel boxes for image A (window origin = AOI bounds − 32 px margin; 566 × 564 px)."""
    return [
        sb(100, 100, 140, 130, 0.90, tag="valid_building"),  # overlaps all four tiles → cross-tile duplicates
        tb(200, 100, 240, 130, 0.85, tag="nms_keep"),
        tb(202, 101, 241, 131, 0.80, tag="nms_suppressed_duplicate"),
        tb(300, 100, 340, 130, 0.90, tag="overlap_kept_1"),
        tb(325, 100, 365, 130, 0.88, tag="overlap_kept_2"),  # IoU 0.23 with overlap_kept_1
        tb(100, 200, 140, 230, 0.30, tag="retained_low"),
        tb(160, 200, 200, 230, 0.10, tag="below_floor"),
        tb(100, 250, 140, 280, 1.50, tag="malformed_score"),
        tb(float("nan"), 250, 190, 280, 0.90, tag="non_finite"),
        tb(240, 250, 230, 280, 0.90, tag="degenerate"),
        ScriptedBox(0, 0.90, -50, -50, -10, -10, TileKey(0, 0), "degenerate_after_clip"),
        tb(300, 250, 340, 280, 0.90, cls=7, tag="unknown_class"),
        tb(360, 250, 400, 280, 0.90, cls=1, tag="deferred_class"),
        tb(5, 300, 25, 330, 0.90, tag="outside_aoi_centre"),
        sb(20, 400, 60, 430, 0.90, tag="aoi_boundary"),
        sb(20, 150, 520, 180, 0.90, tag="tile_edge"),
        sb(400, 300, 440, 330, 0.70, tag="tie_keep"),
        sb(402, 300, 442, 330, 0.70, tag="tie_suppressed"),
        sb(450, 470, 452, 472, 0.90, tag="too_small"),
        sb(100, 450, 140, 480, 0.90, tag="possible_match_a"),
        sb(460, 460, 500, 490, 0.90, tag="outside_counterpart_coverage"),
    ]


def script_b() -> list[ScriptedBox]:
    """Image B: the same buildings displaced by (+3 cols, +2 rows) plus B-only and low-score cases."""
    dx, dy = SHIFT_COLS, SHIFT_ROWS
    return [
        sb(100 + dx, 100 + dy, 140 + dx, 130 + dy, 0.92, tag="valid_building"),
        tb(300 + dx, 100 + dy, 340 + dx, 130 + dy, 0.90, tag="pair_of_overlap_kept_1"),
        tb(328 + dx, 102 + dy, 368 + dx, 132 + dy, 0.30, tag="low_score_counterpart"),
        sb(400 + dx, 300 + dy, 440 + dx, 330 + dy, 0.75, tag="tie_keep_pair"),
        sb(20 + dx, 150 + dy, 520 + dx, 180 + dy, 0.90, tag="tile_edge_pair"),
        sb(20 + dx, 400 + dy, 60 + dx, 430 + dy, 0.90, tag="aoi_boundary_pair"),
        sb(115 + dx, 450 + dy, 155 + dx, 480 + dy, 0.90, tag="possible_match_b"),
        sb(100, 350, 140, 380, 0.90, tag="b_only"),
    ]


def spectral_context(
    events: list[tuple[str, int, str, str, Any]],
    *,
    aoi_id: str | None = None,
    period_a: tuple[date, date] = (date(2023, 6, 1), date(2023, 8, 31)),
    period_b: tuple[date, date] = (date(2024, 6, 1), date(2024, 8, 31)),
    invalid_box: tuple[float, float, float, float] | None = None,
    **kw: Any,
) -> SpectralContext:
    """A G10 joint-valid grid over the world, everywhere valid except ``invalid_box`` (UTM)."""
    gx0, gy0 = 608_700.0, 4_266_300.0
    n = 60
    mask = np.ones((n, n), dtype=bool)
    if invalid_box is not None:
        x0, y0, x1, y1 = invalid_box
        c0, c1 = int((x0 - gx0) // 10), int((x1 - gx0) // 10)
        r0, r1 = int((gy0 - y1) // 10), int((gy0 - y0) // 10)
        mask[r0 : r1 + 1, c0 : c1 + 1] = False
    return SpectralContext(
        change_run_id=kw.get("change_run_id", str(uuid.UUID(int=3))),
        aoi_id=aoi_id or str(uuid.UUID(int=1)),
        type=kw.get("type", "change"),
        status=kw.get("status", "succeeded"),
        outcome=kw.get("outcome", "completed"),
        epsg=EPSG,
        period_a=period_a,
        period_b=period_b,
        events=tuple(SpectralEvent(*e) for e in events),
        joint_valid=JointValidGrid(EPSG, (10.0, 0.0, gx0, 0.0, -10.0, gy0), mask),
    )
