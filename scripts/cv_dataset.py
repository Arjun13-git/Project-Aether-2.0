"""CV building dataset and CV-E4 command line (ADR-025 Stage E; docs/cv/STAGE-E.md).

Usage:  uv run --project apps/api python scripts/cv_dataset.py COMMAND --root /path/outside/the/repo …

  acquire      read one NAIP window (refused unless the dataset root holds a valid cv.licence_admission.v1 record)
  export-png   lossless PNG of every window, for drawing boxes in any annotation tool
  package      the annotator package: PNGs named by sha256, empty COCO template, frozen instructions; nothing else
  import-coco  two people's COCO exports → label files; their disagreements are listed for adjudication
  preflight    before labelling: re-admit every window, cross-check provenance, run every leakage check
  check        run every quality and leakage check and print the report
  build        write cv_dataset_manifest.json (only if every check passes)
  audit        E3 data-quality audit of a built dataset (descriptive; changes nothing)
  select       choose the threshold on val and write the freeze record
  test         evaluate the frozen model on the test split; every run is logged

No command creates, moves or repairs a box.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from aether.cv.annotation import ANNOTATION_VERSION, CLASS, CONFUSER_CATEGORIES, DatasetError, match_boxes
from aether.cv.canonical import canonical_bytes, sha256_hex
from aether.cv.dataset import SPLITS, build_manifest, inspect, require_licence_admission, require_outside_git, store_tile
from aether.cv.errors import CvRefused


def _write(path: Path, obj: Any) -> None:
    path.write_bytes(canonical_bytes(obj))
    print(f"{path}  sha256={sha256_hex(canonical_bytes(obj))}")


def _tiles(root: Path) -> list[dict[str, Any]]:
    return json.loads((root / "tiles.json").read_bytes())


def _comparable(read: Any) -> list[Any]:
    """Everything a second read must reproduce exactly (transport retries are excluded)."""
    search, step = read.steps
    return [read.image.window_identity(), read.image.rgb.tobytes(order="C"), search, {**step, "failed_attempts": None}]


def acquisition_record(read: Any, licence: dict[str, Any], split: str, aoi_geometry: Any) -> dict[str, Any]:
    """The dataset-level acquisition facts kept beside the adapter's own steps. No token, no signed URL."""
    from aether.cv import versions as V
    from aether.cv.dataset import block_of, window_bounds

    img = read.image
    return {
        "kind": "cv_dataset_acquisition",
        "acquired_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": img.source,
        "source_contract": V.SOURCE_VERSION,
        "collection": V.NAIP_COLLECTION,
        "asset_key": V.NAIP_ASSET_KEY,
        "item_id": img.item_id,
        "acquisition_date": img.acquisition_date.isoformat(),
        "naip_year": img.acquisition_date.year,
        "crs_epsg": img.crs_epsg,
        "window_transform": [float(v) for v in img.transform],
        "gsd_m": [img.gsd_x, img.gsd_y],
        "window_bounds": list(window_bounds(img)),
        "width": img.width,
        "height": img.height,
        "nodata": img.nodata,
        "bands_present": img.bands_present,
        "band_order_source": img.band_order_source,
        "window_sha256": img.window_sha256,
        "aoi_geometry_sha256": sha256_hex(canonical_bytes(aoi_geometry)),
        "block_id": block_of(img).id,
        "split": split,
        "licence_admission_version": licence["version"],
        "licence_admission_sha256": sha256_hex(canonical_bytes(licence)),
        "access_path": {
            "catalogue": V.PC_STAC_API,
            "blob_host": V.NAIP_HREF_HOST,
            "token_endpoint": V.PC_SAS_TOKEN_URL,
            "read_mode": "window_range_read_bands_1_3",
        },
        "reread": {"performed": True, "identical": True},
        "attribution": V.NAIP_ATTRIBUTION,
    }


def acquire(a: argparse.Namespace, root: Path) -> None:
    licence = require_licence_admission(root)  # before any network access
    from aether.cv import naip
    from aether.cv.dataset import block_of
    from aether.cv.licence_admission import contains_secret

    geom = json.loads(Path(a.aoi).read_bytes())

    def read() -> Any:
        return naip.read_naip(
            {"geometry": geom},
            a.year,
            catalog=naip.PlanetaryComputerCatalog(),
            signer=naip.PlanetaryComputerSigner(),
            opener=naip.GdalAzureOpener(),
        )

    first = read()
    block_of(first.image)  # a tile straddling 2 km blocks is refused before anything is stored
    # Reproducibility: a second, independent read (fresh token) must give identical bytes and metadata. Nothing is
    # averaged, repaired or overwritten; a difference stores nothing.
    if _comparable(read()) != _comparable(first):
        raise DatasetError("source_not_reproducible", "a second read of the same window differed; nothing was stored")
    provenance = [*first.steps, acquisition_record(first, licence, a.split, geom)]
    if contains_secret(provenance):
        raise DatasetError("secret_in_provenance", "provenance would contain credential material; nothing was stored")
    rec = store_tile(root, first.image, geom, a.split)
    (root / "provenance").mkdir(exist_ok=True)
    _write(root / "provenance" / f"{rec['window_sha256']}.json", provenance)


def export_png(a: argparse.Namespace, root: Path) -> None:
    import rasterio

    out = root / "png"
    out.mkdir(exist_ok=True)
    for t in _tiles(root):
        px = np.load(root / "images" / f"{t['window_sha256']}.npy", allow_pickle=False)
        prof = {"driver": "PNG", "count": 3, "height": px.shape[1], "width": px.shape[2], "dtype": "uint8"}
        with rasterio.open(out / f"{t['window_sha256']}.png", "w", **prof) as ds:
            ds.write(px)
    print(out)


SPEC = Path(__file__).resolve().parents[1] / "docs/cv/CV-ANNOTATION-SPEC.md"


def package(a: argparse.Namespace, root: Path) -> None:
    """What annotators receive, and nothing else: each window as a lossless PNG named by its sha256, an empty COCO
    template (images and categories only), and the frozen instructions. No split, location, item, model output,
    footprint or other label is included."""
    import rasterio

    final, out = root / "annotation_package", root / "annotation_package.partial"
    if final.exists() or out.exists():
        raise DatasetError("package_exists", f"{final.name} (or an interrupted .partial) exists; it is never overwritten")
    (out / "images").mkdir(parents=True)  # built aside and renamed only when complete, so no partial package is handed out
    tiles = sorted(_tiles(root), key=lambda t: t["window_sha256"])
    images = []
    for i, t in enumerate(tiles, start=1):
        sha = t["window_sha256"]
        px = np.load(root / "images" / f"{sha}.npy", allow_pickle=False)
        if sha256_hex(px.tobytes(order="C")) != sha or px.dtype != np.uint8 or px.shape != (3, t["height"], t["width"]):
            raise DatasetError("image_corrupt", f"stored window {sha[:12]} does not match its record")
        prof = {"driver": "PNG", "count": 3, "height": px.shape[1], "width": px.shape[2], "dtype": "uint8"}
        with rasterio.open(out / "images" / f"{sha}.png", "w", **prof) as ds:
            ds.write(px)
        images.append({"id": i, "file_name": f"{sha}.png", "width": t["width"], "height": t["height"]})
    confusers = sorted(CONFUSER_CATEGORIES)
    cats = [{"id": 1, "name": CLASS}] + [{"id": j, "name": f"confuser:{c}"} for j, c in enumerate(confusers, start=2)]
    (out / "coco_template.json").write_bytes(canonical_bytes({"images": images, "categories": cats, "annotations": []}))
    (out / "INSTRUCTIONS.md").write_bytes(SPEC.read_bytes())
    files = {str(p.relative_to(out)): sha256_hex(p.read_bytes()) for p in sorted(out.rglob("*")) if p.is_file()}
    manifest = {
        "package_version": "aether.annotation_package.v1",
        "annotation_version": ANNOTATION_VERSION,
        "instructions_sha256": sha256_hex(SPEC.read_bytes()),
        "windows": len(images),
        "files": files,
        "excluded": "splits, locations, item IDs, model output, building footprints, OSM, any other label",
    }
    (out / "package_manifest.json").write_bytes(canonical_bytes(manifest))
    out.rename(final)
    print(f"{final / 'package_manifest.json'}  sha256={sha256_hex(canonical_bytes(manifest))}")


def _coco_objects(path: Path, sha: str) -> list[dict[str, Any]]:
    """COCO x, y, w, h (pixels) → box_q. A category is 'building' or 'confuser:<category>'."""
    d = json.loads(path.read_bytes())
    ids = [i["id"] for i in d["images"] if Path(i["file_name"]).stem == sha]
    if len(ids) != 1:
        raise DatasetError("image_missing", f"{path.name} does not list {sha[:12]} exactly once")
    names = {c["id"]: c["name"] for c in d["categories"]}
    out = []
    for ann in d["annotations"]:
        if ann["image_id"] != ids[0]:
            continue
        if "score" in ann:  # detector output carries a confidence; a person's box does not (spec §0.6)
            raise DatasetError("label_not_manual", f"{path.name}: an annotation carries a model 'score'; people draw labels")
        x, y, w, h = ann["bbox"]
        box = [round(v * 100) for v in (x, y, x + w, y + h)]
        name = names[ann["category_id"]]
        if name.startswith("confuser:"):
            out.append({"class": "confuser", "category": name.split(":", 1)[1], "box_q": box})
        else:
            out.append({"class": name, "box_q": box})  # anything but 'building' is refused by the label parser
    return out


def _utc_arg(s: str) -> str:
    t = datetime.fromisoformat(s)
    if t.tzinfo is None:
        raise argparse.ArgumentTypeError("a time needs a UTC offset, e.g. 2027-01-05T09:00:00Z")
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def import_coco(a: argparse.Namespace, root: Path) -> None:
    (root / "labels").mkdir(exist_ok=True)
    for t in _tiles(root):
        sha = t["window_sha256"]
        path = root / "labels" / f"{sha}.json"
        if path.exists():
            print(f"{sha[:12]}: label exists, not overwritten")
            continue
        first, review = _coco_objects(Path(a.first), sha), _coco_objects(Path(a.review), sha)
        fb, rb = ([tuple(o["box_q"]) for o in x if o["class"] == CLASS] for x in (first, review))
        pairs = match_boxes(fb, rb)
        todo = [("first_pass", i) for i in range(len(fb)) if i not in {p[0] for p in pairs}]
        todo += [("review", j) for j in range(len(rb)) if j not in {p[1] for p in pairs}]
        label = {
            "annotation_version": ANNOTATION_VERSION,
            "method": "manual",
            "item_id": t["item_id"],
            "window_sha256": sha,
            "width": t["width"],
            "height": t["height"],
            "first_pass": {
                "annotator": a.first_by,
                "started_at": a.first_started,
                "completed_at": a.first_completed,
                "objects": first,
            },
            "review": {
                "annotator": a.review_by,
                "started_at": a.review_started,
                "completed_at": a.review_completed,
                "objects": review,
            },
            # Left undecided on purpose: the label is refused until a named person decides each one, says when,
            # gives a category and a written reason.
            "adjudication": None
            if not todo
            else {
                "adjudicator": "UNASSIGNED",
                "decided_at": "UNDECIDED",
                "decisions": [
                    {"pass": p, "index": i, "decision": "UNDECIDED", "category": "UNDECIDED", "reason": ""} for p, i in todo
                ],
            },
        }
        path.write_text(json.dumps(label, indent=1, sort_keys=True))
        print(f"{sha[:12]}: {len(pairs)} agreed, {len(todo)} to adjudicate")


def preflight(a: argparse.Namespace, root: Path) -> None:
    from aether.cv.dataset import preflight as run

    report = run(root)
    _write(root / "cv_dataset_preflight.json", report)
    print(json.dumps({k: report[k] for k in ("status", "tiles_listed", "tiles_valid", "held_out_years", "errors")}, indent=1))
    if report["errors"]:
        raise SystemExit(1)


def check(a: argparse.Namespace, root: Path) -> None:
    report = inspect(root)[1]
    print(json.dumps(report, indent=1))
    if report["errors"]:
        raise SystemExit(1)


def build(a: argparse.Namespace, root: Path) -> None:
    _write(root / "cv_dataset_manifest.json", build_manifest(root).manifest)


def audit(a: argparse.Namespace, root: Path) -> None:
    from aether.cv.dataset import dataset_audit

    _write(root / "cv_dataset_audit.json", dataset_audit(build_manifest(root)))


def _detector(a: argparse.Namespace) -> Any:
    from aether.cv.onnx_detector import OnnxDetector

    return OnnxDetector.from_files(Path(a.manifest), Path(a.model))


def select(a: argparse.Namespace, root: Path) -> None:
    from aether.cv.evaluate import freeze, select_threshold

    ds, det = build_manifest(root), _detector(a)
    sel = select_threshold(det, ds)
    _write(root / "threshold_selection.json", sel)
    _write(root / "eval_freeze.json", freeze(det, ds, sel))


def test(a: argparse.Namespace, root: Path) -> None:
    from aether.cv.evaluate import evaluate_test

    result = evaluate_test(_detector(a), build_manifest(root), json.loads((root / "eval_freeze.json").read_bytes()))
    log = root / "test_evaluations.jsonl"
    earlier = len(log.read_text().splitlines()) if log.exists() else 0
    entry = {"at": datetime.now(UTC).isoformat(), "by": a.by, "result_sha256": sha256_hex(canonical_bytes(result))}
    with log.open("a") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
    _write(root / "cv_e4_result.json", {"result": result, "run": entry, "earlier_test_evaluations": earlier})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    cmds = {
        "acquire": acquire,
        "export-png": export_png,
        "package": package,
        "import-coco": import_coco,
        "preflight": preflight,
        "check": check,
        "build": build,
        "audit": audit,
        "select": select,
        "test": test,
    }
    p = {k: sub.add_parser(k) for k in cmds}
    for q in p.values():
        q.add_argument("--root", required=True, type=Path)
    p["acquire"].add_argument("--aoi", required=True, help="GeoJSON geometry file (EPSG:4326)")
    p["acquire"].add_argument("--year", required=True, type=int)
    p["acquire"].add_argument("--split", required=True, choices=SPLITS)
    for k in ("first", "review"):
        p["import-coco"].add_argument(f"--{k}", required=True)
        p["import-coco"].add_argument(f"--{k}-by", required=True, help="pseudonymous ID, e.g. ann-01")
        for t in ("started", "completed"):
            p["import-coco"].add_argument(f"--{k}-{t}", required=True, type=_utc_arg, help="ISO 8601 with UTC offset")
    for k in ("select", "test"):
        p[k].add_argument("--manifest", required=True)
        p[k].add_argument("--model", required=True)
    p["test"].add_argument("--by", required=True, help="who runs the evaluation (cv.eval.v2 §5 step 5)")
    a = ap.parse_args()
    try:
        cmds[a.cmd](a, require_outside_git(a.root))
    except (DatasetError, CvRefused) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
