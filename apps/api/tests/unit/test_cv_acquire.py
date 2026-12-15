"""Stage E acquisition: ``scripts/cv_dataset.py acquire`` end to end, offline.

The real ``read_naip`` runs against the test fakes from ``test_cv_naip`` (tiny synthetic COG, fake catalogue, fake
signer whose "token" is a recognisable secret). No NAIP pixel and no network are involved.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from aether.cv import naip
from aether.cv import versions as V
from aether.cv.annotation import DatasetError
from aether.cv.canonical import canonical_bytes, sha256_hex
from aether.cv.licence_admission import contains_secret
from tests import cv_world as W
from tests.unit.test_cv_naip import COLLECTION, SECRET, FakeCatalog, FakeSigner, LocalOpener, _href, footprint, item, write_tif

REPO = Path(__file__).resolve().parents[4]
RECORD_PATH = REPO / "docs/cv/naip-licence-admission.v1.json"
SIZE = 2000  # 1.2 km synthetic item
CY_IN_BLOCK = 4_266_300.0  # AOI 4 266 150–4 266 450 m: inside one 2 km block (W.CY itself is a block line)


def _cli() -> Any:
    spec = importlib.util.spec_from_file_location("cv_dataset_acquire_under_test", REPO / "scripts/cv_dataset.py")
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    root = tmp_path / "root"
    root.mkdir()
    (root / "licence_admission.json").write_bytes(RECORD_PATH.read_bytes())
    cog = write_tif(tmp_path / "a.tif", size=SIZE)
    href = _href("test-fixture-a")
    feat = item("test-fixture-a", href)
    feat["geometry"] = footprint(size=SIZE)
    feat["bbox"] = [-122.0, 38.0, -121.9, 38.1]
    opener = LocalOpener({href: cog})
    monkeypatch.setattr(naip, "PlanetaryComputerCatalog", lambda: FakeCatalog([feat], COLLECTION))
    monkeypatch.setattr(naip, "PlanetaryComputerSigner", FakeSigner)
    monkeypatch.setattr(naip, "GdalAzureOpener", lambda: opener)
    monkeypatch.setattr(naip.time, "sleep", lambda s: None)
    return {"root": root, "opener": opener, "href": href, "tmp": tmp_path}


def _aoi(tmp: Path, cy: float = CY_IN_BLOCK) -> Path:
    p = tmp / f"aoi-{cy:.0f}.json"
    p.write_text(json.dumps(W.aoi_record(cy=cy)["geometry"]))
    return p


def _acquire(w: dict[str, Any], aoi: Path, split: str = "train") -> None:
    _cli().acquire(argparse.Namespace(aoi=str(aoi), year=2022, split=split), w["root"])


def test_acquire_reads_twice_stores_once_and_records_full_provenance(world: dict[str, Any]) -> None:
    _acquire(world, _aoi(world["tmp"]))
    root = world["root"]
    assert len(world["opener"].opened) == 2  # the reproducibility reread
    assert all(tok == SECRET for _, tok in world["opener"].opened)  # the token goes to the opener only
    (tile,) = json.loads((root / "tiles.json").read_bytes())
    sha = tile["window_sha256"]
    px = np.load(root / "images" / f"{sha}.npy", allow_pickle=False)
    assert px.dtype == np.uint8 and px.shape == (3, tile["height"], tile["width"])
    assert sha256_hex(px.tobytes(order="C")) == sha
    search, read, acq = json.loads((root / "provenance" / f"{sha}.json").read_bytes())
    assert search["kind"] == "cv_source_search" and search["chosen_item_bbox_4326"] == [-122.0, 38.0, -121.9, 38.1]
    assert read["kind"] == "cv_source_read" and read["asset_key"] == "image" and read["href"] == world["href"]
    assert acq["kind"] == "cv_dataset_acquisition"
    lic = json.loads(RECORD_PATH.read_bytes())
    assert acq["licence_admission_sha256"] == sha256_hex(canonical_bytes(lic))
    assert acq["licence_admission_version"] == "cv.licence_admission.v1"
    assert acq["source_contract"] == V.SOURCE_VERSION and acq["collection"] == "naip" and acq["asset_key"] == "image"
    assert acq["gsd_m"] == [0.6, 0.6] and acq["split"] == "train" and acq["window_sha256"] == sha
    assert acq["block_id"] == f"{tile['crs_epsg']}:304:2133" and acq["reread"] == {"performed": True, "identical": True}
    assert acq["acquired_at"].endswith("Z") and acq["acquisition_date"] == "2022-06-01" and acq["naip_year"] == 2022
    x0, y0, x1, y1 = acq["window_bounds"]
    assert x1 - x0 == pytest.approx(0.6 * tile["width"]) and y1 - y0 == pytest.approx(0.6 * tile["height"])
    text = "".join(p.read_text() for p in root.rglob("*.json"))
    assert SECRET not in text and "SECRETTOKEN" not in text and "?" not in read["href"]


def test_a_second_read_that_differs_stores_nothing(world: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    real_open = world["opener"].open
    calls = {"n": 0}

    @contextmanager
    def drifting(href: str, token: str) -> Iterator[Any]:
        calls["n"] += 1
        with real_open(href, token) as ds:
            if calls["n"] == 1:
                yield ds
                return
            orig = ds.read

            def read(*a: Any, **k: Any) -> Any:
                out = orig(*a, **k)
                out[0, 0, 0] ^= 1  # one bit differs on the reread
                return out

            ds.read = read
            yield ds

    monkeypatch.setattr(world["opener"], "open", drifting)
    with pytest.raises(DatasetError) as e:
        _acquire(world, _aoi(world["tmp"]))
    assert e.value.code == "source_not_reproducible"
    assert not (world["root"] / "images").exists() and not (world["root"] / "tiles.json").exists()
    assert not (world["root"] / "provenance").exists()


def test_a_tile_straddling_two_blocks_is_refused_before_anything_is_stored(world: dict[str, Any]) -> None:
    with pytest.raises(DatasetError) as e:
        _acquire(world, _aoi(world["tmp"], cy=W.CY))  # W.CY is a 2 km block line
    assert e.value.code == "tile_straddles_blocks"
    assert not (world["root"] / "images").exists() and not (world["root"] / "tiles.json").exists()


def test_provenance_with_credential_material_is_refused(world: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    cli = _cli()
    real = cli.acquisition_record
    monkeypatch.setattr(cli, "acquisition_record", lambda *a: {**real(*a), "leak": SECRET})
    with pytest.raises(DatasetError) as e:
        cli.acquire(argparse.Namespace(aoi=str(_aoi(world["tmp"])), year=2022, split="train"), world["root"])
    assert e.value.code == "secret_in_provenance"
    assert not (world["root"] / "images").exists() and not (world["root"] / "provenance").exists()


@pytest.mark.parametrize(
    "value",
    [
        SECRET,
        "https://naipeuwest.blob.core.windows.net/naip/x.tif?sv=2025-01-01&sig=abcdefghijklmnopqrstuv",
        {"nested": ["AccountKey=abc"]},
        ("tuple", "Bearer abcdefghijklmnopqrstuvwxyz0123"),
    ],
)
def test_contains_secret_finds_credentials_anywhere(value: Any) -> None:
    assert contains_secret({"a": [value]})


def test_contains_secret_passes_plain_provenance() -> None:
    assert not contains_secret({"href": "https://naipeuwest.blob.core.windows.net/naip/v002/x.tif", "years": [2022]})


# --- annotator package and import guard ------------------------------------------------------------------------


def test_package_holds_only_pixels_template_and_instructions(tmp_path: Path) -> None:
    import rasterio

    from tests import cv_stage_e_fixture as F

    ims = F.build_root(tmp_path)
    _cli().package(argparse.Namespace(), tmp_path)
    out = tmp_path / "annotation_package"
    names = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
    pngs = sorted(f"images/{im.window_sha256}.png" for im in ims)
    assert names == sorted([*pngs, "INSTRUCTIONS.md", "coco_template.json", "package_manifest.json"])
    assert (out / "INSTRUCTIONS.md").read_bytes() == (REPO / "docs/cv/CV-ANNOTATION-SPEC.md").read_bytes()
    coco = json.loads((out / "coco_template.json").read_bytes())
    assert coco["annotations"] == [] and set(coco) == {"images", "categories", "annotations"}
    assert coco["categories"][0]["name"] == "building" and len(coco["categories"]) == 10
    assert all(set(i) == {"id", "file_name", "width", "height"} for i in coco["images"])  # no split, item or place
    for im in ims:
        with rasterio.open(out / "images" / f"{im.window_sha256}.png") as ds:
            assert np.array_equal(ds.read(), im.rgb)  # lossless
    man = json.loads((out / "package_manifest.json").read_bytes())
    assert set(man["files"]) == set(names) - {"package_manifest.json"}
    text = json.dumps(coco) + json.dumps(man)
    assert not any(s in text for s in ("train", "test", "val", "synthetic:", "item_id"))
    with pytest.raises(DatasetError) as e:
        _cli().package(argparse.Namespace(), tmp_path)
    assert e.value.code == "package_exists"


def test_import_refuses_annotations_that_carry_a_model_score(tmp_path: Path) -> None:
    sha = "a" * 64
    coco = {
        "images": [{"id": 1, "file_name": f"{sha}.png"}],
        "categories": [{"id": 1, "name": "building"}],
        "annotations": [{"image_id": 1, "category_id": 1, "bbox": [1, 1, 10, 10], "score": 0.93}],
    }
    (tmp_path / "pred.json").write_text(json.dumps(coco))
    with pytest.raises(DatasetError) as e:
        _cli()._coco_objects(tmp_path / "pred.json", sha)
    assert e.value.code == "label_not_manual"


# --- preflight: label-independent checks -----------------------------------------------------------------------


def test_preflight_passes_a_clean_dataset_without_reading_labels(tmp_path: Path) -> None:
    from aether.cv.dataset import preflight
    from tests import cv_stage_e_fixture as F

    ims = F.build_root(tmp_path)
    for p in (tmp_path / "labels").glob("*.json"):
        p.unlink()  # labels play no part
    rep = preflight(tmp_path)
    assert rep["status"] == "passed" and rep["errors"] == [] and rep["labels_present"] == 0
    assert rep["tiles_valid"] == len(ims) and rep["held_out_years"] == [2022]
    assert preflight(tmp_path) == rep  # deterministic


TV = [("train", 0, 0, 2020), ("val", 0, 1, 2020)]
HN = ("test_hard_negative", 4, 0, 2022)


@pytest.mark.parametrize(
    ("plan", "code"),
    [
        ([*TV, ("test", 1, 0, 2022), HN], "geographic_leakage"),
        ([*TV, ("test", 3, 0, 2020), HN], "temporal_leakage"),
        ([*TV, ("test", 3, 0, 2022)], "split_empty"),
    ],
)
def test_preflight_finds_leakage_before_any_label_exists(tmp_path: Path, plan: list[Any], code: str) -> None:
    from aether.cv.dataset import preflight
    from tests import cv_stage_e_fixture as F

    F.build_root(tmp_path, plan)
    for p in (tmp_path / "labels").glob("*.json"):
        p.unlink()
    rep = preflight(tmp_path)
    assert rep["status"] == "rejected" and code in {e["code"] for e in rep["errors"]}


def test_preflight_cross_checks_naip_acquisition_provenance(world: dict[str, Any]) -> None:
    from aether.cv.dataset import preflight

    _acquire(world, _aoi(world["tmp"]))
    root = world["root"]
    codes = {e["code"] for e in preflight(root)["errors"]}
    assert not codes & {"provenance_missing", "provenance_mismatch", "secret_in_provenance", "image_corrupt"}
    (sha,) = [p.stem for p in (root / "provenance").glob("*.json")]
    path = root / "provenance" / f"{sha}.json"
    steps = json.loads(path.read_bytes())
    steps[2]["split"] = "test"  # provenance now disagrees with tiles.json
    path.write_text(json.dumps(steps))
    assert "provenance_mismatch" in {e["code"] for e in preflight(root)["errors"]}
    steps[2]["split"] = "train"
    steps[1]["href"] += "?sv=2025-01-01&sig=abcdefghijklmnopqrstuv"
    path.write_text(json.dumps(steps))
    assert "secret_in_provenance" in {e["code"] for e in preflight(root)["errors"]}
    path.unlink()
    assert "provenance_missing" in {e["code"] for e in preflight(root)["errors"]}
    (root / "licence_admission.json").write_text("{}")
    assert [e["code"] for e in preflight(root)["errors"]] == ["licence_not_admitted"]


def test_preflight_reports_malformed_provenance_instead_of_crashing(world: dict[str, Any]) -> None:
    from aether.cv.dataset import preflight

    _acquire(world, _aoi(world["tmp"]))
    (path,) = (world["root"] / "provenance").glob("*.json")
    for bad in (b"{not json", b'{"kind": "cv_dataset_acquisition"}'):
        path.write_bytes(bad)
        assert "provenance_malformed" in {e["code"] for e in preflight(world["root"])["errors"]}


def test_cli_preflight_refuses_cleanly_without_a_valid_licence(world: dict[str, Any]) -> None:
    _acquire(world, _aoi(world["tmp"]))
    (world["root"] / "licence_admission.json").write_text("{}")
    with pytest.raises(SystemExit):
        _cli().preflight(argparse.Namespace(), world["root"])  # a full report, not a KeyError
    rep = json.loads((world["root"] / "cv_dataset_preflight.json").read_bytes())
    assert rep["status"] == "rejected" and rep["tiles_valid"] == 0
    assert [e["code"] for e in rep["errors"]] == ["licence_not_admitted"]


def test_an_interrupted_package_is_never_handed_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests import cv_stage_e_fixture as F

    F.build_root(tmp_path)
    cli = _cli()
    monkeypatch.setattr(cli, "SPEC", tmp_path / "missing-spec.md")  # fails after the PNGs are written
    with pytest.raises(FileNotFoundError):
        cli.package(argparse.Namespace(), tmp_path)
    assert not (tmp_path / "annotation_package").exists() and (tmp_path / "annotation_package.partial").is_dir()
    with pytest.raises(DatasetError) as e:
        _cli().package(argparse.Namespace(), tmp_path)
    assert e.value.code == "package_exists"
