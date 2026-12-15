"""Building dataset: admission, quality control, leakage checks and the reproducible manifest (cv.eval.v2 §4).

Layout (always **outside** the repository; ADR-023)::

    root/tiles.json                  the tile list (one record per admitted window)
    root/images/{window_sha256}.npy  uint8 (3, H, W), exactly the admitted window
    root/labels/{window_sha256}.json ``cv.annotation.v2``
    root/licence_admission.json      owner decision on NAIP, ``cv.licence_admission.v1`` (required for any ``usda_naip`` tile)

``build_manifest`` re-admits every stored window through the unchanged ``cv.source.v1`` checks, parses every label and
runs every check. One error means no manifest. The sha256 of the canonical manifest is the dataset version.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from pyproj import Transformer

from aether.cv import versions as V
from aether.cv.annotation import ANNOTATION_VERSION, CLASS, DatasetError, Label, agreement, is_ignored, parse_label
from aether.cv.canonical import canonical_bytes, sha256_hex
from aether.cv.errors import CvRefused
from aether.cv.licence_admission import contains_secret, parse_licence_admission
from aether.cv.source import SourceCandidate, SourceImage, admit_source

DATASET_MANIFEST_VERSION: Final = "cv.dataset_manifest.v2"  # v2 (2026-12-12): per-row GSD, bounds, adjudication
SPLITS: Final = ("train", "val", "test", "test_hard_negative")
TEST_SPLITS: Final = ("test", "test_hard_negative")
BLOCK_M: Final = 2000  # cv.eval.v2 §4: 2 km × 2 km blocks

_TILE_KEYS: Final = frozenset(
    {
        "source",
        "item_id",
        "acquisition",
        "naip_year",
        "crs_epsg",
        "transform",
        "width",
        "height",
        "nodata",
        "window_sha256",
        "aoi_geometry",
        "split",
    }
)


@dataclass(frozen=True)
class Block:
    epsg: int
    east: int
    north: int

    @property
    def id(self) -> str:
        return f"{self.epsg}:{self.east}:{self.north}"


@dataclass(frozen=True)
class Tile:
    record: Mapping[str, Any]
    image: SourceImage
    label: Label
    block: Block

    @property
    def split(self) -> str:
        return str(self.record["split"])

    @property
    def year(self) -> int:
        return self.image.acquisition_date.year


@dataclass(frozen=True)
class Dataset:
    tiles: tuple[Tile, ...]
    manifest: Mapping[str, Any]

    @property
    def version(self) -> str:
        return sha256_hex(canonical_bytes(self.manifest))

    @property
    def synthetic(self) -> bool:
        return any(t.image.synthetic for t in self.tiles)

    def of(self, split: str) -> tuple[Tile, ...]:
        return tuple(t for t in self.tiles if t.split == split)

    @property
    def held_out_years(self) -> tuple[int, ...]:
        seen = {t.year for t in self.tiles if t.split in ("train", "val")}
        return tuple(sorted({t.year for t in self.tiles if t.split == "test"} - seen))


# --- S-L1 licence admission ---------------------------------------------------------------------------------


def require_licence_admission(root: Path) -> dict[str, Any]:
    """The owner's recorded S-L1 decision, ``cv.licence_admission.v1``. Absent, malformed or not accepted → no NAIP."""
    path = root / "licence_admission.json"
    if not path.is_file():
        raise DatasetError(
            "licence_not_admitted", "S-L1: the dataset root holds no cv.licence_admission.v1 record; NAIP pixels may not be used"
        )
    try:
        d = json.loads(path.read_bytes())
    except (UnicodeDecodeError, ValueError):
        raise DatasetError("licence_not_admitted", "S-L1 record is not JSON") from None
    return parse_licence_admission(d)


# --- storage ------------------------------------------------------------------------------------------------


def require_outside_git(root: Path) -> Path:
    """Imagery and labels are never stored inside a git work tree (ADR-023, S-L3)."""
    r = root.resolve()
    if any((p / ".git").exists() for p in (r, *r.parents)):
        raise DatasetError("dataset_inside_repository", "the dataset root must be outside any git repository")
    return r


def tile_record(image: SourceImage, aoi_geometry: Mapping[str, Any], split: str) -> dict[str, Any]:
    return {
        "source": image.source,
        "item_id": image.item_id,
        "acquisition": image.acquisition_date.isoformat(),
        "naip_year": image.acquisition_date.year,
        "crs_epsg": image.crs_epsg,
        "transform": [float(v) for v in image.transform],
        "width": image.width,
        "height": image.height,
        "nodata": image.nodata,
        "window_sha256": image.window_sha256,
        "aoi_geometry": json.loads(json.dumps(aoi_geometry)),
        "split": split,
    }


def store_tile(root: Path, image: SourceImage, aoi_geometry: Mapping[str, Any], split: str) -> dict[str, Any]:
    """Write one admitted window and append its record to ``tiles.json``. NAIP needs the S-L1 record first."""
    root = require_outside_git(root)
    if image.source == "usda_naip":
        require_licence_admission(root)
    if split not in SPLITS:
        raise DatasetError("split_invalid", f"split must be one of {SPLITS}")
    listing = root / "tiles.json"
    tiles = json.loads(listing.read_bytes()) if listing.exists() else []
    if any(t["window_sha256"] == image.window_sha256 for t in tiles):
        raise DatasetError("window_duplicate", "this window is already in the dataset")
    (root / "images").mkdir(parents=True, exist_ok=True)
    np.save(root / "images" / f"{image.window_sha256}.npy", image.rgb, allow_pickle=False)
    rec = tile_record(image, aoi_geometry, split)
    listing.write_bytes(canonical_bytes([*tiles, rec]))
    return rec


def _load_image(root: Path, rec: Mapping[str, Any]) -> SourceImage:
    path = root / "images" / f"{rec['window_sha256']}.npy"
    if not path.is_file():
        raise DatasetError("image_missing", f"no stored window {rec['window_sha256'][:12]}")
    try:
        px = np.load(path, allow_pickle=False)
    except (ValueError, OSError, EOFError):
        raise DatasetError("image_corrupt", "stored window is not a readable array") from None
    if px.dtype != np.uint8 or px.shape != (3, rec["height"], rec["width"]):
        raise DatasetError("image_corrupt", "stored window has the wrong dtype or shape")
    if hashlib.sha256(px.tobytes(order="C")).hexdigest() != rec["window_sha256"]:
        raise DatasetError("image_corrupt", "stored window does not match its sha256")
    if all(int(b.min()) == int(b.max()) for b in px):
        raise DatasetError("image_corrupt", "stored window is constant")
    cand = SourceCandidate(
        source=rec["source"],
        item_id=rec["item_id"],
        acquisition=rec["acquisition"],
        crs_epsg=rec["crs_epsg"],
        transform=tuple(rec["transform"]),
        pixels=px,
        nodata=rec["nodata"],
        naip_year=rec["naip_year"],
    )
    try:
        image = admit_source(cand, dict(rec["aoi_geometry"]))
    except CvRefused as exc:
        raise DatasetError("source_not_admissible", exc.code) from None
    if image.window_sha256 != rec["window_sha256"]:
        raise DatasetError("image_corrupt", "re-admission does not reproduce the stored window")
    return image


# --- blocks and leakage -------------------------------------------------------------------------------------


def block_of(image: SourceImage) -> Block:
    """The 2 km block holding the whole AOI. A tile that straddles blocks would leak between splits: refused."""
    x0, y0, x1, y1 = image.aoi_item.bounds
    lo = (math.floor(x0 / BLOCK_M), math.floor(y0 / BLOCK_M))
    hi = (math.ceil(x1 / BLOCK_M) - 1, math.ceil(y1 / BLOCK_M) - 1)
    if lo != hi:
        raise DatasetError("tile_straddles_blocks", "the tile AOI must lie inside one 2 km block")
    return Block(image.crs_epsg, *lo)


def separated(a: Block, b: Block) -> bool:
    """At least one whole block lies between ``a`` and ``b`` (ground distance when the CRS zones differ)."""
    if a.epsg == b.epsg:
        return max(abs(a.east - b.east), abs(a.north - b.north)) >= 2
    t = Transformer.from_crs(f"EPSG:{b.epsg}", f"EPSG:{a.epsg}", always_xy=True)
    s = BLOCK_M
    bx0, by0, bx1, by1 = t.transform_bounds(b.east * s, b.north * s, (b.east + 1) * s, (b.north + 1) * s)
    dx = max(bx0 - (a.east + 1) * s, a.east * s - bx1, 0.0)
    dy = max(by0 - (a.north + 1) * s, a.north * s - by1, 0.0)
    return max(dx, dy) >= s


def split_errors(tiles: Sequence[tuple[str, str, Block, int]]) -> list[tuple[str, str]]:
    """Leakage checks on (tile id, split, block, year)."""
    err: list[tuple[str, str]] = []
    by_block: dict[Block, set[str]] = {}
    for _, split, block, _ in tiles:
        by_block.setdefault(block, set()).add("test" if split in TEST_SPLITS else split)
    for block, splits in sorted(by_block.items(), key=lambda kv: kv[0].id):
        if len(splits) > 1:
            err.append(("split_leakage", f"block {block.id} is in {sorted(splits)}"))
    held = [b for b, s in by_block.items() if "test" in s]
    seen = [b for b, s in by_block.items() if s & {"train", "val"}]
    for a in sorted(held, key=lambda b: b.id):
        for b in sorted(seen, key=lambda b: b.id):
            if a != b and not separated(a, b):
                err.append(("geographic_leakage", f"test block {a.id} is not separated from {b.id}"))
    for s in SPLITS:
        if not any(t[1] == s for t in tiles):
            err.append(("split_empty", f"split {s} has no tiles"))
    seen_years = {y for _, s, _, y in tiles if s in ("train", "val")}
    if not {y for _, s, _, y in tiles if s == "test"} - seen_years:
        err.append(("temporal_leakage", "test has no acquisition year that is absent from train and val"))
    return err


def propose_splits(blocks: Iterable[Block], *, salt: str, test_fraction: float, val_fraction: float) -> dict[str, str]:
    """Deterministic block → split proposal. Blocks too close to a test block become ``excluded_buffer``.

    The order is sha256(salt, block id), so it depends on neither input order nor image content.
    """
    if not (0 < test_fraction < 1 and 0 < val_fraction < 1 and test_fraction + val_fraction < 1):
        raise DatasetError("split_invalid", "fractions must be positive and leave room for train")
    order = sorted(set(blocks), key=lambda b: (sha256_hex(f"{salt}|{b.id}".encode()), b.id))
    test = order[: math.ceil(len(order) * test_fraction)]
    rest = [b for b in order if b not in test]
    usable = [b for b in rest if all(separated(b, t) for t in test)]
    val = usable[: math.ceil(len(usable) * val_fraction)]
    out = {b.id: "excluded_buffer" for b in rest}
    out |= {b.id: "train" for b in usable} | {b.id: "val" for b in val} | {b.id: "test" for b in test}
    return dict(sorted(out.items()))


# --- manifest -----------------------------------------------------------------------------------------------


def _read_tiles(root: Path) -> list[dict[str, Any]]:
    try:
        tiles = json.loads((root / "tiles.json").read_bytes())
    except FileNotFoundError:
        raise DatasetError("tiles_missing", "tiles.json does not exist") from None
    except (UnicodeDecodeError, ValueError):
        raise DatasetError("tiles_malformed", "tiles.json is not JSON") from None
    if not isinstance(tiles, list) or not tiles or not all(isinstance(t, dict) and set(t) == _TILE_KEYS for t in tiles):
        raise DatasetError("tiles_malformed", f"tiles.json must be a non-empty list of records with keys {sorted(_TILE_KEYS)}")
    if not all(isinstance(t["window_sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", t["window_sha256"]) for t in tiles):
        raise DatasetError("tiles_malformed", "window_sha256 must be 64 lowercase hex characters")  # also used as a file name
    return tiles


def inspect(root: Path) -> tuple[list[Tile], dict[str, Any]]:
    """Run every check. Returns the valid tiles and a deterministic quality report; never modifies anything."""
    root = require_outside_git(root)
    records = sorted(_read_tiles(root), key=lambda r: str(r["window_sha256"]))
    errors: list[dict[str, str]] = []

    def fail(tile: str, code: str, msg: str) -> None:
        errors.append({"tile": tile, "code": code, "message": msg})

    for sha, n in sorted(Counter(str(r["window_sha256"]) for r in records).items()):
        if n > 1:
            fail(sha, "window_duplicate", f"listed {n} times")
    if any(r["source"] == "usda_naip" for r in records):
        try:
            require_licence_admission(root)
        except DatasetError as exc:
            # S-L1 is checked before any stored pixel is opened.
            return [], _report(records, [], [{"tile": "*", "code": exc.code, "message": str(exc)}])
    if len({r["source"] for r in records}) > 1:
        fail("*", "source_mixed", "synthetic and real tiles may not share a dataset")
    good: list[Tile] = []
    for r in records:
        sha = str(r["window_sha256"])
        try:
            if r["split"] not in SPLITS:
                raise DatasetError("split_invalid", f"unknown split {r['split']!r}")
            image = _load_image(root, r)
            path = root / "labels" / f"{sha}.json"
            if not path.is_file():
                raise DatasetError("label_missing", "no label file for this window")
            label = parse_label(
                path.read_bytes(), width=image.width, height=image.height, window_sha256=sha, item_id=image.item_id
            )
            good.append(Tile(r, image, label, block_of(image)))
        except DatasetError as exc:
            fail(sha, exc.code, str(exc))
    for p in sorted((root / "labels").glob("*.json")) if (root / "labels").is_dir() else []:
        if p.stem not in {str(r["window_sha256"]) for r in records}:
            fail(p.stem, "image_missing", "label file without a listed window")
    footprints = [(t.record["window_sha256"], t) for t in good]
    for i, (sha, t) in enumerate(footprints):
        for _, u in footprints[i + 1 :]:
            same = (t.image.item_id, t.image.crs_epsg) == (u.image.item_id, u.image.crs_epsg)
            if same and t.image.aoi_item.intersection(u.image.aoi_item).area > 0:
                fail(str(sha), "window_overlap", f"overlaps {u.record['window_sha256'][:12]} in the same item")
    for code, msg in split_errors([(str(t.record["window_sha256"]), t.split, t.block, t.year) for t in good]):
        fail("*", code, msg)
    return good, _report(records, good, errors)


_PROVENANCE_MATCH: Final = ("item_id", "split", "window_sha256", "crs_epsg", "naip_year")


def preflight(root: Path) -> dict[str, Any]:
    """Every label-independent check, for a dataset that is not labelled yet (``cv.dataset_preflight.v1``).

    Re-admits each stored window, cross-checks its acquisition provenance (real tiles), and runs the duplicate,
    overlap, block and held-out-year checks that :func:`inspect` applies only to labelled tiles. Changes nothing.
    """
    root = require_outside_git(root)
    records = sorted(_read_tiles(root), key=lambda r: str(r["window_sha256"]))
    errors: list[dict[str, str]] = []

    def fail(tile: str, code: str, msg: str) -> None:
        errors.append({"tile": tile, "code": code, "message": msg})

    for sha, n in sorted(Counter(str(r["window_sha256"]) for r in records).items()):
        if n > 1:
            fail(sha, "window_duplicate", f"listed {n} times")
    lic_sha = None
    if any(r["source"] == "usda_naip" for r in records):
        try:
            lic_sha = sha256_hex(canonical_bytes(require_licence_admission(root)))
        except DatasetError as exc:
            # S-L1 is checked before any stored pixel is opened; the report keeps its full shape.
            return {
                "report_version": "cv.dataset_preflight.v1",
                "status": "rejected",
                "tiles_listed": len(records),
                "tiles_valid": 0,
                "labels_present": 0,
                "licence_admission_sha256": None,
                "held_out_years": [],
                "tiles": [],
                "errors": [{"tile": "*", "code": exc.code, "message": str(exc)}],
            }
    if len({r["source"] for r in records}) > 1:
        fail("*", "source_mixed", "synthetic and real tiles may not share a dataset")
    ok: list[tuple[Mapping[str, Any], SourceImage, Block]] = []
    for r in records:
        sha = str(r["window_sha256"])
        try:
            if r["split"] not in SPLITS:
                raise DatasetError("split_invalid", f"unknown split {r['split']!r}")
            image = _load_image(root, r)
            block = block_of(image)
            if image.source == "usda_naip":
                path = root / "provenance" / f"{sha}.json"
                if not path.is_file():
                    raise DatasetError("provenance_missing", "no acquisition provenance for this window")
                try:
                    steps = json.loads(path.read_bytes())
                except (UnicodeDecodeError, ValueError):
                    raise DatasetError("provenance_malformed", "acquisition provenance is not JSON") from None
                if not isinstance(steps, list):
                    raise DatasetError("provenance_malformed", "acquisition provenance must be a list of steps")
                if contains_secret(steps):
                    raise DatasetError("secret_in_provenance", "provenance holds credential material")
                acq = [s for s in steps if isinstance(s, dict) and s.get("kind") == "cv_dataset_acquisition"]
                want = {k: r[k] for k in _PROVENANCE_MATCH} | {"block_id": block.id, "licence_admission_sha256": lic_sha}
                if len(acq) != 1 or any(acq[0].get(k) != v for k, v in want.items()):
                    raise DatasetError("provenance_mismatch", "acquisition provenance disagrees with the tile record")
            ok.append((r, image, block))
        except DatasetError as exc:
            fail(sha, exc.code, str(exc))
    listed = {str(r["window_sha256"]) for r in records}
    for p in sorted((root / "provenance").glob("*.json")) if (root / "provenance").is_dir() else []:
        if p.stem not in listed:
            fail(p.stem, "provenance_orphan", "provenance without a listed window")
    for i, (rec, im, _) in enumerate(ok):
        for u, jm, _ in ok[i + 1 :]:
            if (im.item_id, im.crs_epsg) == (jm.item_id, jm.crs_epsg) and im.aoi_item.intersection(jm.aoi_item).area > 0:
                fail(str(rec["window_sha256"]), "window_overlap", f"overlaps {str(u['window_sha256'])[:12]} in the same item")
    for code, msg in split_errors([(str(r["window_sha256"]), str(r["split"]), b, im.acquisition_date.year) for r, im, b in ok]):
        fail("*", code, msg)
    tv = {im.acquisition_date.year for r, im, _ in ok if r["split"] in ("train", "val")}
    return {
        "report_version": "cv.dataset_preflight.v1",
        "status": "rejected" if errors else "passed",
        "tiles_listed": len(records),
        "tiles_valid": len(ok),
        "labels_present": sum((root / "labels" / f"{s}.json").is_file() for s in listed),
        "licence_admission_sha256": lic_sha,
        "held_out_years": sorted({im.acquisition_date.year for r, im, _ in ok if r["split"] == "test"} - tv),
        "tiles": [
            {
                "window_sha256": str(r["window_sha256"]),
                "item_id": im.item_id,
                "acquisition": im.acquisition_date.isoformat(),
                "crs_epsg": im.crs_epsg,
                "gsd_m": [im.gsd_x, im.gsd_y],
                "width": im.width,
                "height": im.height,
                "block_id": b.id,
                "split": str(r["split"]),
            }
            for r, im, b in ok
        ],
        "errors": sorted(errors, key=lambda e: (e["tile"], e["code"], e["message"])),
    }


def _report(records: Sequence[Mapping[str, Any]], good: Sequence[Tile], errors: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "report_version": "cv.dataset_quality.v1",
        "status": "rejected" if errors else "passed",
        "tiles_listed": len(records),
        "tiles_valid": len(good),
        "errors": sorted(errors, key=lambda e: (e["tile"], e["code"], e["message"])),
    }


def build_manifest(root: Path) -> Dataset:
    """Validate everything and build the manifest. Raises ``DatasetError('dataset_rejected')`` on any error."""
    tiles, report = inspect(root)
    if report["errors"]:
        codes = sorted({e["code"] for e in report["errors"]})
        raise DatasetError("dataset_rejected", f"{len(report['errors'])} error(s): {', '.join(codes)}")
    source = tiles[0].image.source
    rows = [
        {
            **{k: t.record[k] for k in sorted(_TILE_KEYS)},
            "block_id": t.block.id,
            "label_sha256": t.label.label_sha256,
            "annotation_version": ANNOTATION_VERSION,
            "gsd_m": [t.image.gsd_x, t.image.gsd_y],
            "window_bounds": list(window_bounds(t.image)),
            "annotator": t.label.annotator,
            "reviewer": t.label.reviewer,
            "first_pass_completed_at": t.label.first_completed_at,
            "review_completed_at": t.label.review_completed_at,
            "adjudicator": t.label.adjudicator,
            "adjudicated_at": t.label.adjudicated_at,
            "disagreements": len(t.label.decisions),
            "adjudication_decisions": [list(x) for x in t.label.decisions],
            "hard_negative_regions": len(t.label.confusers),
            "buildings": len(t.label.final),
            "buildings_ignored": sum(is_ignored(b, t.image.gsd_x, t.image.gsd_y) for b in t.label.final),
        }
        for t in tiles
    ]
    manifest = {
        "manifest_version": DATASET_MANIFEST_VERSION,
        "annotation_version": ANNOTATION_VERSION,
        "eval_protocol": V.EVAL_VERSION,
        "class_vocabulary": [CLASS],
        "imagery_source": source,
        "licence_admission": (lic := require_licence_admission(root) if source == "usda_naip" else None),
        "licence_admission_sha256": None if lic is None else sha256_hex(canonical_bytes(lic)),
        "annotator_agreement": agreement([t.label for t in tiles]),
        "split_counts": {s: sum(t.split == s for t in tiles) for s in SPLITS},
        "tiles": rows,
    }
    return Dataset(tuple(tiles), manifest)


def window_bounds(image: SourceImage) -> tuple[float, float, float, float]:
    """(minx, miny, maxx, maxy) of the window in its native CRS (north-up transform, admitted by cv.source.v1)."""
    a, _, c, _, e, f = image.transform
    return (c, f + e * image.height, c + a * image.width, f)


# --- E3: data-quality audit before training -------------------------------------------------------------------


def dataset_audit(ds: Dataset) -> dict[str, Any]:
    """Descriptive counts of a built dataset, and the structural conditions without which CV-E4 is undefined.

    It describes; it balances, drops or repairs nothing. Whether the data are *enough* is not decided here: the
    protocol sets no minimum size, so adequacy is an owner judgement recorded before training. ``cv_e4_structural``
    lists only conditions under which a protocol metric would be undefined (empty split, no held-out year, no
    building to recall)."""
    by_split = {s: ds.of(s) for s in SPLITS}

    def per(ts: Sequence[Tile]) -> dict[str, Any]:
        ign = sum(is_ignored(b, t.image.gsd_x, t.image.gsd_y) for t in ts for b in t.label.final)
        return {
            "windows": len(ts),
            "blocks": len({t.block.id for t in ts}),
            "years": sorted({t.year for t in ts}),
            "buildings": sum(len(t.label.final) for t in ts),
            "buildings_ignored_lt_4m": ign,
            "empty_windows": sum(1 for t in ts if not t.label.final),
            "hard_negative_regions": sum(len(t.label.confusers) for t in ts),
            "disagreements": sum(len(t.label.decisions) for t in ts),
            "adjudicated_windows": sum(1 for t in ts if t.label.adjudicator is not None),
        }

    tiles = ds.tiles
    decisions = Counter(f"{d[2]}:{d[3]}" for t in tiles for d in t.label.decisions)
    reasons: list[str] = []
    for s in SPLITS:
        if not by_split[s]:
            reasons.append(f"split {s} is empty")
    for s in ("val", "test"):
        if by_split[s] and not any(t.label.final for t in by_split[s]):
            reasons.append(f"split {s} has no building, so recall is undefined")
    if not ds.held_out_years:
        reasons.append("no test year is absent from train/val (held-out-year metrics undefined)")
    return {
        "audit_version": "cv.dataset_audit.v1",
        "dataset_version": ds.version,
        "imagery_source": ds.manifest["imagery_source"],
        "synthetic": ds.synthetic,
        "total": per(tiles),
        "by_split": {s: per(v) for s, v in by_split.items()},
        "held_out_years": list(ds.held_out_years),
        "class_distribution": {CLASS: sum(len(t.label.final) for t in tiles)},
        "confusers_by_category": dict(sorted(Counter(c for t in tiles for c, _ in t.label.confusers).items())),
        "annotator_agreement": dict(ds.manifest["annotator_agreement"]),
        "adjudication_decisions": dict(sorted(decisions.items())),
        "annotators": sorted({p for t in tiles for p in (t.label.annotator, t.label.reviewer)}),
        "adjudicators": sorted({t.label.adjudicator for t in tiles if t.label.adjudicator}),
        "image_sizes_px": dict(sorted(Counter(f"{t.image.width}x{t.image.height}" for t in tiles).items())),
        "gsd_m": dict(sorted(Counter(f"{t.image.gsd_x:g}x{t.image.gsd_y:g}" for t in tiles).items())),
        "crs_epsg": dict(sorted(Counter(str(t.image.crs_epsg) for t in tiles).items())),
        "items": len({t.image.item_id for t in tiles}),
        "cv_e4_structural": {"ready": not reasons, "reasons": reasons},
        "size_adequacy": "owner judgement; the protocol sets no minimum",
    }
