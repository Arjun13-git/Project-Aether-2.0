"""USDA NAIP source adapter via Planetary Computer (``cv.source.v1`` §2–§5, §7, §10; Stage D).

Flow (fixed order; the first failure sets the outcome and nothing downstream runs):

1. Catalogue: read the ``naip`` collection's licence metadata **exactly as supplied** (no licence is assumed) and
   search ``intersects`` = AOI, ``naip:year`` = the requested year.
2. Single-item rule: among items whose footprint covers the AOI, the lexicographically smallest ``id`` wins; all
   candidate IDs are recorded. No item → ``cv_no_item``; none covers the AOI → ``cv_aoi_not_within_single_item``.
3. Asset ``image`` only (``cv_asset_missing``), and its href must pass the allow-list (``cv_href_not_allowed``)
   before GDAL sees anything.
4. Open the COG with a short-lived SAS token passed to GDAL as a *configuration option* on a ``/vsiaz/`` path, so
   the token never appears in a URL, an error message, a log line, provenance or evidence (S-L5).
5. Build a :class:`~aether.cv.source.SourceCandidate` from the COG header plus item metadata and run the unchanged
   ``admit_source`` checks. Only the admitted window is read, with no resampling or band reordering.

Transport and I/O failures are retried at most ``SOURCE_READ_ATTEMPTS`` times with the C1 back-off, then the
outcome is ``cv_read_failed``. Contract refusals are never retried. The catalogue, signer and opener are injectable
so tests run offline on tiny synthetic COGs. No NAIP pixels are committed or stored by this module.

Status: implemented and tested offline; first real reads 2026-12-13 (17 Stage E dataset windows, stored outside git by
``scripts/cv_dataset.py acquire``). S-L1 owner decision recorded 2026-12-12 as
cv.licence_admission.v1 (``docs/cv/CV-LICENCE-ADMISSION-CONTRACT.md``); the only production caller,
``scripts/cv_dataset.py acquire``, validates that record before calling :func:`read_naip`.
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from typing import Any, Final, Protocol
from urllib.parse import urlsplit

import numpy as np
import rasterio
from rasterio.errors import RasterioError
from rasterio.windows import Window
from shapely.geometry import shape

from aether import science
from aether.cv import versions as V
from aether.cv.canonical import canonical_sha256
from aether.cv.errors import CvRefused
from aether.cv.source import SourceCandidate, SourceImage, admit_source

MAX_ITEMS: Final = 200
_TOKEN_CHARS = re.compile(r"^[A-Za-z0-9%&=._~:+/-]{1,4096}$")
_YEAR = re.compile(r"^[0-9]{4}$")
_EPSG_CODE = re.compile(r"^EPSG:([0-9]{4,5})$")


class SourceTransportError(Exception):
    """A retryable transport failure (catalogue or token service). Its message never contains a token."""


class NaipCatalog(Protocol):
    def collection(self) -> Mapping[str, Any]: ...

    def search(self, intersects: Mapping[str, Any], naip_year: int) -> Sequence[Mapping[str, Any]]: ...


class Signer(Protocol):
    def token(self) -> str: ...


class CogOpener(Protocol):
    def open(self, href: str, token: str) -> AbstractContextManager[Any]: ...


# --- production implementations (fixed endpoints only; nothing here takes a URL from a request) ---------------


class PlanetaryComputerCatalog:
    """STAC access to ``V.PC_STAC_API`` / collection ``naip`` through pystac-client (already a dependency)."""

    def _client(self) -> Any:
        from pystac_client import Client

        return Client.open(V.PC_STAC_API)

    def collection(self) -> Mapping[str, Any]:
        try:
            return dict(self._client().get_collection(V.NAIP_COLLECTION).to_dict())
        except Exception as exc:
            raise SourceTransportError(f"catalogue collection request failed ({type(exc).__name__})") from None

    def search(self, intersects: Mapping[str, Any], naip_year: int) -> Sequence[Mapping[str, Any]]:
        try:
            search = self._client().search(
                collections=[V.NAIP_COLLECTION],
                intersects=dict(intersects),
                query={"naip:year": {"eq": str(naip_year)}},
                max_items=MAX_ITEMS + 1,
            )
            return list(search.items_as_dicts())
        except Exception as exc:
            raise SourceTransportError(f"catalogue search failed ({type(exc).__name__})") from None


class PlanetaryComputerSigner:
    """Anonymous SAS token for the ``naip`` container from the fixed token endpoint. The token is never logged."""

    def __init__(self, urlopen: Callable[..., Any] = urllib.request.urlopen) -> None:
        self._urlopen = urlopen

    def token(self) -> str:
        try:
            with self._urlopen(V.PC_SAS_TOKEN_URL, timeout=30) as resp:
                body = json.loads(resp.read(65536).decode("utf-8"))
        except Exception as exc:
            raise SourceTransportError(f"token request failed ({type(exc).__name__})") from None
        tok = body.get("token") if isinstance(body, dict) else None
        if not isinstance(tok, str) or not _TOKEN_CHARS.match(tok):
            raise SourceTransportError("token response is malformed")
        return tok


class GdalAzureOpener:
    """Opens an allow-listed blob through GDAL ``/vsiaz/``; the SAS token is a GDAL config option, not part of a URL."""

    @contextmanager
    def open(self, href: str, token: str) -> Iterator[Any]:
        check_href(href)
        u = urlsplit(href)
        env = {
            "AZURE_STORAGE_ACCOUNT": u.netloc.split(".", 1)[0],
            "AZURE_STORAGE_SAS_TOKEN": token,
            "AZURE_NO_SIGN_REQUEST": "NO",
            "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
            "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
            "CPL_CURL_VERBOSE": "NO",
            "GDAL_HTTP_MAX_RETRY": "2",
            "GDAL_HTTP_RETRY_DELAY": "1",
        }
        with rasterio.Env(**env), rasterio.open(vsiaz_path(href)) as ds:
            yield ds


def vsiaz_path(href: str) -> str:
    """``https://<account>.blob.core.windows.net/naip/<key>`` → ``/vsiaz/naip/<key>`` (container + key only)."""
    return "/vsiaz" + urlsplit(href).path


# --- pure helpers ---------------------------------------------------------------------------------------------


def _refuse(code: str, msg: str, **details: Any) -> CvRefused:
    return CvRefused(code, msg, details or None)


def check_href(href: str) -> None:
    """source §3 allow-list: https, the exact observed blob host, path under ``/naip/``, a ``.tif``, nothing else."""
    try:
        u = urlsplit(href)
        port = u.port
    except ValueError:
        raise _refuse("cv_href_not_allowed", "asset href does not parse") from None
    ok = (
        u.scheme == "https"
        and u.netloc == V.NAIP_HREF_HOST
        and port is None
        and u.username is None
        and u.path.startswith(V.NAIP_HREF_PATH_PREFIX)
        and u.path.endswith(".tif")
        and "/../" not in u.path
        and "//" not in u.path
        and not u.query
        and not u.fragment
    )
    if not ok:
        raise _refuse("cv_href_not_allowed", "asset href is outside the NAIP allow-list")


def licence_as_supplied(collection: Mapping[str, Any]) -> dict[str, Any]:
    """The catalogue's own licence statement, verbatim. Missing → refused (provenance must be recorded)."""
    lic = collection.get("license")
    if collection.get("id") != V.NAIP_COLLECTION or not isinstance(lic, str) or not lic:
        raise _refuse("cv_read_failed", "the naip collection record lacks its licence field")
    links = [
        str(link.get("href")) for link in collection.get("links", []) if isinstance(link, dict) and link.get("rel") == "license"
    ]
    licensors = [
        str(p.get("name"))
        for p in collection.get("providers", [])
        if isinstance(p, dict) and isinstance(p.get("roles"), list) and "licensor" in p["roles"]
    ]
    return {"license": lic, "license_links": sorted(links), "licensors": sorted(licensors)}


def _feature(f: Any) -> Mapping[str, Any]:
    if not (
        isinstance(f, Mapping)
        and isinstance(f.get("id"), str)
        and isinstance(f.get("geometry"), Mapping)
        and isinstance(f.get("properties"), Mapping)
        and isinstance(f.get("assets"), Mapping)
    ):
        raise _refuse("cv_read_failed", "the catalogue returned a malformed STAC item")
    if f.get("collection") != V.NAIP_COLLECTION:
        raise _refuse("cv_source_not_allowed", "a non-NAIP item was offered to the CV source boundary")
    return f


def select_item(features: Sequence[Any], aoi_geojson_4326: Mapping[str, Any]) -> tuple[Mapping[str, Any], list[str]]:
    """source §3 single-item rule. Returns the chosen item and every candidate ID (items covering the AOI)."""
    items = [_feature(f) for f in features]
    if len(items) > MAX_ITEMS:
        raise _refuse("cv_read_failed", "the catalogue returned more items than the search bound")
    if not items:
        raise _refuse("cv_no_item", "no NAIP item intersects the AOI for that year")
    aoi = shape(aoi_geojson_4326)
    covering = []
    for f in items:
        try:
            if shape(f["geometry"]).covers(aoi):
                covering.append(f)
        except Exception:
            raise _refuse("cv_read_failed", "a STAC item geometry is invalid") from None
    if not covering:
        raise _refuse("cv_aoi_not_within_single_item", "no single NAIP item covers the whole AOI")
    covering.sort(key=lambda f: str(f["id"]))
    return covering[0], [str(f["id"]) for f in covering]


def _band_names(asset: Mapping[str, Any]) -> tuple[str, ...] | None:
    bands = asset.get("eo:bands")
    if bands is None:
        return None
    if not isinstance(bands, list) or not all(isinstance(b, Mapping) for b in bands):
        raise _refuse("cv_bands_unsupported", "asset eo:bands is malformed")
    names = []
    for b in bands:
        n = b.get("common_name") or b.get("name")
        if not isinstance(n, str):
            raise _refuse("cv_bands_unsupported", "asset eo:bands entry has no name")
        names.append(n.lower())
    return tuple(names)


def _item_epsg(props: Mapping[str, Any]) -> int | None:
    code = props.get("proj:code")
    if isinstance(code, str):
        m = _EPSG_CODE.match(code)
        if not m:
            raise _refuse("cv_crs_unsupported", "item proj:code is not an EPSG code")
        return int(m.group(1))
    epsg = props.get("proj:epsg")
    if epsg is None:
        return None
    if isinstance(epsg, bool) or not isinstance(epsg, int):
        raise _refuse("cv_crs_unsupported", "item proj:epsg is not an integer")
    return epsg


class DatasetWindowReader:
    """``source.WindowReader`` over an open rasterio dataset: header now, pixels only for the admitted window."""

    def __init__(self, ds: Any) -> None:
        self._ds = ds

    @property
    def dtype(self) -> np.dtype[Any]:
        kinds = {str(t) for t in self._ds.dtypes}
        return np.dtype(kinds.pop()) if len(kinds) == 1 else np.dtype("float64")  # mixed dtypes → refused as non-uint8

    @property
    def ndim(self) -> int:
        return 3

    @property
    def shape(self) -> tuple[int, int, int]:
        return (int(self._ds.count), int(self._ds.height), int(self._ds.width))

    def read_rgb_window(self, row0: int, row1: int, col0: int, col1: int) -> np.ndarray:
        return np.asarray(self._ds.read([1, 2, 3], window=Window(col0, row0, col1 - col0, row1 - row0)))


def candidate_from(feature: Mapping[str, Any], ds: Any, naip_year: int, catalog: tuple[tuple[str, Any], ...]) -> SourceCandidate:
    """Item metadata + COG header → candidate. Header facts come from the COG itself, never from the item alone."""
    props = feature["properties"]
    asset = feature["assets"][V.NAIP_ASSET_KEY]
    year_raw = props.get("naip:year")
    item_year = int(str(year_raw)) if isinstance(year_raw, (str, int)) and _YEAR.match(str(year_raw)) else None
    if item_year is not None and item_year != naip_year:
        raise _refuse("cv_acquisition_date_invalid", "item naip:year differs from the requested year")
    crs = ds.crs
    epsg = crs.to_epsg() if crs is not None else None
    item_epsg = _item_epsg(props)
    if epsg is None or (item_epsg is not None and item_epsg != epsg):
        raise _refuse("cv_crs_unsupported", "the COG CRS is missing, has no EPSG code, or disagrees with the item")
    gsd = props.get("gsd")
    if gsd is not None and (isinstance(gsd, bool) or not isinstance(gsd, (int, float))):
        raise _refuse("cv_gsd_unsupported", "item gsd is not a number")
    nodata = ds.nodata
    if nodata is not None and not float(nodata).is_integer():
        raise _refuse("cv_dtype_unsupported", "declared nodata is not an integer value")
    dt = props.get("datetime")
    return SourceCandidate(
        source="usda_naip",
        item_id=str(feature["id"]),
        acquisition=dt if isinstance(dt, str) else "",
        crs_epsg=int(epsg),
        transform=tuple(float(v) for v in tuple(ds.transform)[:6]),  # type: ignore[arg-type]
        pixels=DatasetWindowReader(ds),
        band_names=_band_names(asset),
        nodata=None if nodata is None else int(nodata),
        naip_year=item_year,
        gsd_property=None if gsd is None else float(gsd),
        collection=V.NAIP_COLLECTION,
        href=str(asset["href"]),
        naip_state=props.get("naip:state") if isinstance(props.get("naip:state"), str) else None,
        catalog=catalog,
    )


@dataclass(frozen=True)
class NaipRead:
    image: SourceImage
    steps: tuple[dict[str, Any], ...]  # cv_source_search, cv_source_read (no token, no signed URL)


def read_naip(
    aoi: Mapping[str, Any],
    naip_year: int,
    *,
    catalog: NaipCatalog,
    signer: Signer,
    opener: CogOpener,
    sleep: Callable[[float], None] = time.sleep,
) -> NaipRead:
    """Discover, admit and read the NAIP window for ``aoi`` (an AOI record with ``geometry`` in EPSG:4326)."""
    if isinstance(naip_year, bool) or not isinstance(naip_year, int) or not (2003 <= naip_year <= 2100):
        raise _refuse("cv_acquisition_date_invalid", "naip_year must be an integer year")
    geom = aoi["geometry"]
    attempts: list[str] = []

    def transport(fn: Callable[[], Any]) -> Any:
        for i in range(V.SOURCE_READ_ATTEMPTS):
            try:
                return fn()
            except (SourceTransportError, RasterioError, OSError) as exc:
                attempts.append(type(exc).__name__)
                if i < V.SOURCE_READ_ATTEMPTS - 1:
                    sleep(science.ASSET_READ_BACKOFF_S[i])
        raise _refuse("cv_read_failed", "source read failed after the bounded retries", attempts=list(attempts))

    licence = licence_as_supplied(transport(catalog.collection))
    features = transport(lambda: catalog.search(geom, naip_year))
    chosen, candidates = select_item(features, geom)
    asset = chosen["assets"].get(V.NAIP_ASSET_KEY)
    if not isinstance(asset, Mapping) or not isinstance(asset.get("href"), str):
        raise _refuse("cv_asset_missing", f"item has no '{V.NAIP_ASSET_KEY}' asset")
    href = str(asset["href"])
    check_href(href)  # before GDAL sees anything
    record: tuple[tuple[str, Any], ...] = (
        ("stac_api", V.PC_STAC_API),
        ("collection", V.NAIP_COLLECTION),
        ("candidate_item_ids", tuple(candidates)),
        ("licence_as_supplied", licence),
    )
    read_failures_before = len(attempts)

    def read_once() -> SourceImage:
        token = signer.token()
        with opener.open(href, token) as ds:
            return admit_source(candidate_from(chosen, ds, naip_year, record), geom)

    image = transport(read_once)
    bbox = chosen.get("bbox")
    item_bbox = (
        [float(v) for v in bbox]
        if isinstance(bbox, list)
        and len(bbox) == 4
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) for v in bbox)
        else None
    )
    search_step = {
        "kind": "cv_source_search",
        "stac_api": V.PC_STAC_API,
        "collection": V.NAIP_COLLECTION,
        "request": {"naip_year": naip_year, "aoi_geometry_sha256": canonical_sha256(dict(geom))},
        "returned_item_ids": sorted(str(f["id"]) for f in features),
        "candidate_item_ids": candidates,
        "chosen_item_id": image.item_id,
        "chosen_item_bbox_4326": item_bbox,  # the item's STAC bbox as supplied (source bounds); None if malformed
        "rule": "single item covering the AOI; lexicographically smallest id",
        "licence_as_supplied": licence,
    }
    read_step = image.provenance() | {
        "access": "planetary_computer_sas_vsiaz",
        "asset_key": V.NAIP_ASSET_KEY,
        "gdal_version": rasterio.__gdal_version__,
        "failed_attempts": attempts[read_failures_before:],
    }
    return NaipRead(image, (search_step, read_step))
