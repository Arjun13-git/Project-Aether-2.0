"""Stage D: NAIP source adapter (``cv.source.v1`` §2–§5, §7, §10), offline.

No NAIP pixels are used. Each test writes a tiny synthetic GeoTIFF (seeded noise) and serves it through fake
catalogue / signer / opener objects shaped like the Planetary Computer responses observed on 2026-12-08 (collection
``license: "proprietary"`` with FSA as licensor, ``naip:year`` as a string, ``proj:code``, ``eo:bands`` with common
names). Item IDs are marked ``test-fixture`` so they can never be mistaken for real NAIP items.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.errors import RasterioError
from rasterio.transform import Affine

from aether.cv import pipeline as P
from aether.cv import versions as V
from aether.cv.errors import CvRefused
from aether.cv.naip import (
    GdalAzureOpener,
    PlanetaryComputerSigner,
    SourceTransportError,
    check_href,
    read_naip,
    vsiaz_path,
)
from aether.cv.onnx_detector import OnnxDetector
from aether.cv.persistence import persist_detection
from aether.settings import Settings
from tests import cv_onnx_fixture as F
from tests import cv_world as W

SECRET = "sv=2025-01-01&se=2026-12-09&sig=SECRETTOKENVALUE"
HOST = "https://naipeuwest.blob.core.windows.net"
YEAR = 2022
EPSG = 26910


def _href(name: str) -> str:
    return f"{HOST}/naip/v002/test/{YEAR}/{name}.tif"


def write_tif(
    path: Path,
    *,
    epsg: int | None = EPSG,
    gsd: float = 0.6,
    count: int = 4,
    dtype: str = "uint8",
    rotated: bool = False,
    size: int = 1000,
) -> Path:
    x0, y0 = W.CX - size * gsd / 2, W.CY + size * gsd / 2
    t = Affine(gsd, 0.1 if rotated else 0.0, x0, 0.0, -gsd, y0)
    data = np.random.default_rng(3).integers(20, 230, size=(count, size, size)).astype(dtype)
    profile = {"driver": "GTiff", "width": size, "height": size, "count": count, "dtype": dtype, "transform": t, "tiled": True}
    if epsg is not None:
        profile["crs"] = f"EPSG:{epsg}"
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
    return path


def footprint(size: int = 1000, gsd: float = 0.6, epsg: int = EPSG) -> dict[str, Any]:
    t = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    h = size * gsd / 2
    ring = [t.transform(W.CX + dx, W.CY + dy) for dx, dy in [(-h, -h), (h, -h), (h, h), (-h, h), (-h, -h)]]
    return {"type": "Polygon", "coordinates": [[list(p) for p in ring]]}


def item(item_id: str, href: str, **props: Any) -> dict[str, Any]:
    p = {
        "datetime": "2022-06-01T16:00:00Z",
        "naip:year": str(YEAR),
        "naip:state": "test",
        "gsd": 0.6,
        "proj:code": f"EPSG:{EPSG}",
    }
    p.update(props)
    bands = [{"name": n, "common_name": c} for n, c in [("Red", "red"), ("Green", "green"), ("Blue", "blue"), ("NIR", "nir")]]
    return {
        "type": "Feature",
        "id": item_id,
        "collection": "naip",
        "geometry": footprint(),
        "properties": {k: v for k, v in p.items() if v is not None},
        "assets": {"image": {"href": href, "eo:bands": bands}},
    }


COLLECTION = {
    "id": "naip",
    "license": "proprietary",
    "links": [],
    "providers": [
        {"name": "USDA Farm Service Agency", "roles": ["producer", "licensor"]},
        {"name": "Microsoft", "roles": ["host", "processor"]},
    ],
}


class FakeCatalog:
    def __init__(self, features: list[dict[str, Any]], collection: dict[str, Any] | None = None, fail: int = 0) -> None:
        self.features, self.coll, self.fail, self.calls = features, collection or COLLECTION, fail, 0

    def collection(self) -> dict[str, Any]:
        return self.coll

    def search(self, intersects: Any, naip_year: int) -> list[dict[str, Any]]:
        self.calls += 1
        if self.calls <= self.fail:
            raise SourceTransportError("search failed (ConnectTimeout)")
        assert naip_year == YEAR
        return self.features


class FakeSigner:
    def token(self) -> str:
        return SECRET


class LocalOpener:
    """Maps allow-listed hrefs to local files; records every (href, token) it was asked to open."""

    def __init__(self, files: dict[str, Path], fail: int = 0) -> None:
        self.files, self.fail, self.opened = files, fail, []

    @contextmanager
    def open(self, href: str, token: str) -> Iterator[Any]:
        self.opened.append((href, token))
        if len(self.opened) <= self.fail:
            raise RasterioError("simulated transport failure")
        with rasterio.open(self.files[href]) as ds:
            yield ds


def _read(features: list[dict[str, Any]], files: dict[str, Path], **kw: Any) -> Any:
    opener = kw.pop("opener", LocalOpener(files))
    return read_naip(
        W.aoi_record(),
        YEAR,
        catalog=kw.pop("catalog", FakeCatalog(features)),
        signer=FakeSigner(),
        opener=opener,
        sleep=kw.pop("sleep", lambda s: None),
    )


def _refused(code: str, fn: Any, *a: Any, **kw: Any) -> CvRefused:
    with pytest.raises(CvRefused) as e:
        fn(*a, **kw)
    assert e.value.code == code, e.value
    assert SECRET not in str(e.value) and "SECRETTOKEN" not in json.dumps(e.value.details or {})
    return e.value


@pytest.fixture
def cog(tmp_path: Path) -> Path:
    return write_tif(tmp_path / "a.tif")


# --- happy path ---------------------------------------------------------------------------------------------------


def test_admitted_window_records_provenance_and_licence_as_supplied(cog: Path):
    href = _href("test-fixture-a")
    opener = LocalOpener({href: cog})
    res = _read([item("test-fixture-a", href)], {}, opener=opener)
    img = res.image
    assert img.source == "usda_naip" and img.origin == "observation" and img.crs_epsg == EPSG
    assert (
        img.acquisition_date.isoformat() == "2022-06-01" and img.bands_present == "rgbn" and img.band_order_source == "eo_bands"
    )
    assert img.href == href and (img.gsd_x, img.gsd_y) == (0.6, 0.6)
    # window bytes equal a direct read of bands 1–3 at the same window (no resampling, no reordering)
    with rasterio.open(cog) as ds:
        c0 = round((img.transform[2] - ds.transform.c) / 0.6)
        r0 = round((ds.transform.f - img.transform[5]) / 0.6)
        direct = ds.read([1, 2, 3], window=((r0, r0 + img.height), (c0, c0 + img.width)))
    assert np.array_equal(direct, img.rgb)
    search, read = res.steps
    assert search["kind"] == "cv_source_search" and search["chosen_item_id"] == "test-fixture-a"
    assert search["licence_as_supplied"] == {
        "license": "proprietary",
        "license_links": [],
        "licensors": ["USDA Farm Service Agency"],
    }
    assert read["kind"] == "cv_source_read" and read["window_sha256"] == img.window_sha256 and read["failed_attempts"] == []
    assert opener.opened == [(href, SECRET)]  # the token goes to the opener only


def test_token_never_reaches_provenance_evidence_or_logs(cog: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.DEBUG)
    href = _href("test-fixture-a")
    res = _read([item("test-fixture-a", href)], {href: cog})
    mp, mo, _ = F.write(tmp_path)
    out = P.detect_image(W.aoi_record(), res.image, OnnxDetector.from_files(mp, mo))
    src = next(e for e in out.evidence if e.kind == "cv_source_image")
    assert src.facts["origin"] == "observation" and src.facts["collection"] == "naip"
    assert src.facts["candidate_item_ids"] == ["test-fixture-a"] and src.facts["licence_as_supplied"]["license"] == "proprietary"
    blob = json.dumps([res.steps, [e.facts for e in out.evidence], out.request_key], default=str)
    assert "SECRETTOKEN" not in blob and "sig=" not in blob and "?" not in json.dumps(src.facts["href"])
    assert "SECRETTOKEN" not in caplog.text


def test_single_item_rule_picks_the_smallest_id_and_records_all_candidates(cog: Path):
    files = {_href(n): cog for n in ("test-fixture-c", "test-fixture-b")}
    res = _read([item(n, _href(n)) for n in ("test-fixture-c", "test-fixture-b")], files)
    assert res.image.item_id == "test-fixture-b"
    assert res.steps[0]["candidate_item_ids"] == ["test-fixture-b", "test-fixture-c"]


# --- source refusals (fixed order; nothing is read after a refusal) ---------------------------------------------


def test_sentinel2_is_refused_before_any_read(cog: Path):
    s2 = item("S2A_MSIL2A_20220601_test", _href("test-fixture-a"))
    opener = LocalOpener({_href("test-fixture-a"): cog})
    _refused("cv_source_not_allowed", _read, [s2 | {"collection": "sentinel-2-c1-l2a"}], {}, opener=opener)
    assert opener.opened == []
    _refused("cv_source_not_allowed", _read, [s2], {_href("test-fixture-a"): cog})  # S2 product id in a naip item


def test_no_item_and_no_covering_item(cog: Path):
    _refused("cv_no_item", _read, [], {})
    far = item("test-fixture-far", _href("test-fixture-far"))
    far["geometry"] = {"type": "Polygon", "coordinates": [[[0, 0], [0.001, 0], [0.001, 0.001], [0, 0.001], [0, 0]]]}
    _refused("cv_aoi_not_within_single_item", _read, [far], {})


def test_missing_asset_and_disallowed_hrefs_never_reach_gdal(cog: Path):
    no_asset = item("test-fixture-a", _href("test-fixture-a"))
    no_asset["assets"] = {"thumbnail": {"href": _href("thumb")}}
    _refused("cv_asset_missing", _read, [no_asset], {})
    for href in (
        "http://naipeuwest.blob.core.windows.net/naip/v002/x.tif",
        "https://evil.example.com/naip/v002/x.tif",
        "https://naipeuwest.blob.core.windows.net.evil.com/naip/x.tif",
        "https://naipeuwest.blob.core.windows.net:8443/naip/x.tif",
        "https://naipeuwest.blob.core.windows.net/other/x.tif",
        "https://naipeuwest.blob.core.windows.net/naip/../secret/x.tif",
        "https://naipeuwest.blob.core.windows.net/naip/x.tif?sig=abc",
        "https://user@naipeuwest.blob.core.windows.net/naip/x.tif",
        "https://naipeuwest.blob.core.windows.net/naip/x.jp2",
        "file:///etc/passwd",
    ):
        opener = LocalOpener({})
        _refused("cv_href_not_allowed", _read, [item("test-fixture-a", href)], {}, opener=opener)
        assert opener.opened == []


@pytest.mark.parametrize(
    ("tif_kw", "props", "code"),
    [
        ({"epsg": None}, {"proj:code": None}, "cv_crs_unsupported"),  # missing CRS
        ({}, {"proj:code": "EPSG:26911"}, "cv_crs_unsupported"),  # item and COG disagree
        ({"epsg": 4326, "gsd": 0.000006}, {"proj:code": "EPSG:4326"}, "cv_crs_unsupported"),  # not UTM
        ({"rotated": True}, {}, "cv_geotransform_unsupported"),
        ({"gsd": 0.3, "size": 2000}, {"gsd": 0.3}, "cv_gsd_unsupported"),  # 0.3 m NAIP is rejected, not resampled
        ({"gsd": 1.0, "size": 600}, {"gsd": 1.0}, "cv_gsd_unsupported"),
        ({}, {"gsd": 0.62}, "cv_gsd_unsupported"),  # item gsd disagrees with the COG
        ({"dtype": "uint16"}, {}, "cv_dtype_unsupported"),
        ({"count": 2}, {}, "cv_bands_unsupported"),
        ({}, {"datetime": None}, "cv_acquisition_date_invalid"),
        ({}, {"naip:year": "2021"}, "cv_acquisition_date_invalid"),
        ({}, {"naip:year": None}, "cv_acquisition_date_invalid"),
    ],
)
def test_admission_refusals(tmp_path: Path, tif_kw: dict[str, Any], props: dict[str, Any], code: str):
    href = _href("test-fixture-a")
    path = write_tif(tmp_path / "x.tif", **tif_kw)
    it = item("test-fixture-a", href, **props)
    if tif_kw.get("count") == 2:
        it["assets"]["image"]["eo:bands"] = it["assets"]["image"]["eo:bands"][:2]
    _refused(code, _read, [it], {href: path})


def test_wrong_band_order_is_refused(cog: Path):
    href = _href("test-fixture-a")
    it = item("test-fixture-a", href)
    bands = it["assets"]["image"]["eo:bands"]
    bands[0], bands[2] = bands[2], bands[0]
    _refused("cv_bands_unsupported", _read, [it], {href: cog})


def test_missing_licence_or_malformed_items_fail_closed(cog: Path):
    href = _href("test-fixture-a")
    _refused(
        "cv_read_failed",
        _read,
        [item("test-fixture-a", href)],
        {href: cog},
        catalog=FakeCatalog([item("test-fixture-a", href)], {"id": "naip"}),
    )
    broken = item("test-fixture-a", href)
    del broken["properties"]
    _refused("cv_read_failed", _read, [broken], {href: cog})


# --- transport: bounded retries, then cv_read_failed ---------------------------------------------------------------


def test_transient_failures_are_retried_with_the_c1_backoff(cog: Path):
    href = _href("test-fixture-a")
    sleeps: list[float] = []
    opener = LocalOpener({href: cog}, fail=2)
    res = _read([item("test-fixture-a", href)], {}, opener=opener, sleep=sleeps.append)
    assert (
        len(opener.opened) == 3 and sleeps == [1.0, 2.0] and res.steps[1]["failed_attempts"] == ["RasterioError", "RasterioError"]
    )


def test_persistent_failures_end_in_cv_read_failed(cog: Path):
    href = _href("test-fixture-a")
    opener = LocalOpener({href: cog}, fail=99)
    err = _refused("cv_read_failed", _read, [item("test-fixture-a", href)], {}, opener=opener)
    assert len(opener.opened) == V.SOURCE_READ_ATTEMPTS and err.details == {"attempts": ["RasterioError"] * 3}
    cat = FakeCatalog([item("test-fixture-a", href)], fail=99)
    _refused("cv_read_failed", _read, [], {}, catalog=cat)
    assert cat.calls == V.SOURCE_READ_ATTEMPTS


# --- production adapters (no network in tests) ----------------------------------------------------------------------


def test_vsiaz_path_keeps_container_and_key_only_and_the_opener_checks_the_allow_list():
    assert vsiaz_path(_href("x")) == f"/vsiaz/naip/v002/test/{YEAR}/x.tif"
    with pytest.raises(CvRefused) as e, GdalAzureOpener().open("https://evil.example.com/naip/x.tif", SECRET):
        pass
    assert e.value.code == "cv_href_not_allowed"
    check_href(_href("x"))


class _Resp:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *a: Any) -> None:
        return None

    def read(self, n: int) -> bytes:
        return self.body


def test_signer_uses_the_fixed_endpoint_and_validates_the_token():
    seen: list[str] = []

    def urlopen(url: str, timeout: int) -> _Resp:
        seen.append(url)
        return _Resp(json.dumps({"token": SECRET, "msft:expiry": "2026-12-09T00:00:00Z"}).encode())

    assert PlanetaryComputerSigner(urlopen).token() == SECRET and seen == [V.PC_SAS_TOKEN_URL]
    for body in (b"{}", b'{"token": "bad token\\n"}', b"not json"):
        with pytest.raises(SourceTransportError) as e:
            PlanetaryComputerSigner(lambda url, timeout, b=body: _Resp(b)).token()
        assert "bad token" not in str(e.value)


# --- persistence boundary ------------------------------------------------------------------------------------------


def test_real_naip_runs_are_never_persisted_in_stage_d(cog: Path, tmp_path: Path):
    href = _href("test-fixture-a")
    res = _read([item("test-fixture-a", href)], {href: cog})
    mp, mo, _ = F.write(tmp_path)
    out = P.detect_image(W.aoi_record(), res.image, OnnxDetector.from_files(mp, mo))
    err = _refused(
        "cv_source_not_allowed", persist_detection, None, None, W.aoi_record(), out, settings=Settings(cv_detection_enabled=True)
    )  # type: ignore[arg-type]
    assert "window artifact storage" in str(err)
