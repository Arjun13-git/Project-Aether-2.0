"""VHR source admissibility and window reading (``cv.source.v1``).

A candidate's pixels are either an in-memory array (synthetic, Stage C) or a :class:`WindowReader` over an opened
COG (NAIP, Stage D ``naip`` adapter), which reads only the admitted window. Sentinel-2 (any collection, product or
artifact) is refused before anything else is checked. Nothing is resampled. The detector sees RGB ``uint8`` only.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Protocol

import numpy as np
import shapely
from pyproj import CRS, Transformer
from rasterio.features import geometry_mask
from rasterio.transform import Affine
from shapely.geometry import MultiPolygon, Polygon, box, shape

from aether.cv import versions as V
from aether.cv.canonical import sha256_hex
from aether.cv.errors import CvRefused
from aether.geo.aoi import geodesic_area_m2
from aether.geo.grid import areal_scale

_S2_COLLECTION_MARKERS = ("sentinel", "earth-search", "earth_search", "copernicus")
_S2_ITEM_ID = re.compile(r"^S2[A-D]_")  # Sentinel-2 product / Earth Search item naming


class WindowReader(Protocol):
    """Lazy pixel access for a remote COG: metadata up front, pixels only for the admitted window."""

    @property
    def dtype(self) -> np.dtype[Any]: ...

    @property
    def ndim(self) -> int: ...

    @property
    def shape(self) -> tuple[int, int, int]: ...  # (bands, rows, cols)

    def read_rgb_window(self, row0: int, row1: int, col0: int, col1: int) -> np.ndarray: ...


@dataclass(frozen=True)
class SourceCandidate:
    """An item offered to the CV source boundary: its metadata plus its full image (bands, rows, cols)."""

    source: str
    item_id: str
    acquisition: str  # STAC ``datetime`` (single instant) or ISO date
    crs_epsg: int
    transform: tuple[float, float, float, float, float, float]  # affine a, b, c, d, e, f (rasterio order)
    pixels: np.ndarray | WindowReader
    band_names: tuple[str, ...] | None = None
    nodata: int | None = None
    naip_year: int | None = None
    gsd_property: float | None = None
    collection: str | None = None
    href: str | None = None
    naip_state: str | None = None
    # Catalogue record for real sources (stac_api, collection, candidate IDs, licence exactly as supplied). Values
    # are strings or tuples of strings. Empty for synthetic candidates.
    catalog: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class SourceImage:
    """An admitted, read window (``cv.source.v1`` §5). Arrays are read-only copies."""

    source: str
    item_id: str
    acquisition_date: date
    crs_epsg: int
    transform: tuple[float, float, float, float, float, float]  # window geotransform
    rgb: np.ndarray  # (3, H, W) uint8
    inspectable: np.ndarray  # (H, W) bool
    nodata: int | None
    bands_present: str
    band_order_source: str
    window_sha256: str
    href: str | None
    naip_state: str | None
    aoi_item: MultiPolygon  # AOI in the item CRS
    aoi_area_m2: float  # geodesic
    inspectable_area_m2: float
    lonlat_centroid: tuple[float, float]
    limitations: tuple[str, ...] = field(default=())
    catalog: tuple[tuple[str, Any], ...] = field(default=())

    @property
    def width(self) -> int:
        return int(self.rgb.shape[2])

    @property
    def height(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def gsd_x(self) -> float:
        return abs(self.transform[0])

    @property
    def gsd_y(self) -> float:
        return abs(self.transform[4])

    @property
    def synthetic(self) -> bool:
        return self.source == "synthetic"

    @property
    def origin(self) -> str:
        return "synthetic" if self.synthetic else "observation"

    @property
    def attribution(self) -> str:
        return V.SYNTHETIC_ATTRIBUTION if self.synthetic else V.NAIP_ATTRIBUTION

    def window_identity(self) -> list[Any]:
        return [
            self.source,
            self.item_id,
            self.crs_epsg,
            [float(v) for v in self.transform],
            self.width,
            self.height,
            self.window_sha256,
        ]

    def pixel_to_map(self, col: float, row: float) -> tuple[float, float]:
        a, _, c, _, e, f = self.transform
        return c + a * col, f + e * row

    def provenance(self) -> dict[str, Any]:
        return {
            "kind": "cv_source_read",
            "source": self.source,
            "item_id": self.item_id,
            "href": self.href,
            "window_transform": [float(v) for v in self.transform],
            "width": self.width,
            "height": self.height,
            "window_sha256": self.window_sha256,
        }


def _refuse(code: str, msg: str, **details: Any) -> CvRefused:
    return CvRefused(code, msg, details or None)


def _check_source(c: SourceCandidate) -> None:
    tokens = f"{c.source} {c.collection or ''}".lower()
    sentinel = any(m in tokens for m in _S2_COLLECTION_MARKERS) or bool(_S2_ITEM_ID.match(c.item_id))
    if c.source not in V.ACCEPTED_SOURCES or sentinel:
        raise _refuse("cv_source_not_allowed", "only USDA NAIP or explicit synthetic sources reach the detector", source=c.source)
    if c.source == "synthetic" and not c.item_id.startswith(V.SYNTHETIC_ITEM_PREFIX):
        raise _refuse("cv_source_not_allowed", "synthetic item IDs must start with 'synthetic:'")
    if c.source == "usda_naip" and c.item_id.startswith(V.SYNTHETIC_ITEM_PREFIX):
        raise _refuse("cv_source_not_allowed", "a synthetic item cannot be presented as NAIP")


def _acquisition_date(c: SourceCandidate) -> date:
    raw = c.acquisition.strip()
    if "/" in raw or ".." in raw or not raw:
        raise _refuse("cv_acquisition_date_invalid", "acquisition must be a single instant, not a range")
    try:
        d = datetime.fromisoformat(raw.replace("Z", "+00:00")).date() if "T" in raw else date.fromisoformat(raw)
    except ValueError as exc:
        raise _refuse("cv_acquisition_date_invalid", f"unparseable acquisition {raw!r}") from exc
    if c.source == "usda_naip" and c.naip_year is None:
        raise _refuse("cv_acquisition_date_invalid", "NAIP items must state naip:year")
    if c.naip_year is not None and d.year != c.naip_year:
        raise _refuse("cv_acquisition_date_invalid", "acquisition year differs from naip:year")
    return d


def _check_grid(c: SourceCandidate) -> None:
    if not V.accepted_epsg(c.crs_epsg):
        raise _refuse("cv_crs_unsupported", f"EPSG:{c.crs_epsg} is not NAD83/UTM or WGS84/UTM north")
    try:
        crs = CRS.from_epsg(c.crs_epsg)
    except Exception as exc:  # pragma: no cover - pyproj database always has these codes
        raise _refuse("cv_crs_unsupported", f"EPSG:{c.crs_epsg} does not parse") from exc
    if crs.to_epsg() != c.crs_epsg or not crs.is_projected:
        raise _refuse("cv_crs_unsupported", f"EPSG:{c.crs_epsg} is not a projected CRS with that authority code")
    a, b, _, d, e, _ = c.transform
    if not all(math.isfinite(v) for v in c.transform) or b != 0 or d != 0 or a <= 0 or e >= 0:
        raise _refuse("cv_geotransform_unsupported", "geotransform must be north-up with no rotation or shear")
    for g in (a, -e):
        if not (V.GSD_MIN_M <= g <= V.GSD_MAX_M):
            raise _refuse("cv_gsd_unsupported", f"pixel size {g} m is outside [{V.GSD_MIN_M}, {V.GSD_MAX_M}] m")
    if c.gsd_property is not None and (
        abs(c.gsd_property - a) > V.GSD_PROPERTY_TOLERANCE_M or abs(c.gsd_property + e) > V.GSD_PROPERTY_TOLERANCE_M
    ):
        raise _refuse("cv_gsd_unsupported", "item gsd property disagrees with the geotransform")


def _check_bands(c: SourceCandidate) -> tuple[str, str]:
    px = c.pixels
    if px.dtype != np.uint8:
        raise _refuse("cv_dtype_unsupported", f"dtype {px.dtype} is not uint8")
    if px.ndim != 3 or px.shape[0] not in (3, 4):
        raise _refuse("cv_bands_unsupported", "band count must be 3 or 4")
    present = "rgb" if px.shape[0] == 3 else "rgbn"
    if c.band_names is None:
        return present, "naip_convention"
    expected = ("red", "green", "blue", "nir")[: px.shape[0]]
    if tuple(n.lower() for n in c.band_names) != expected:
        raise _refuse("cv_bands_unsupported", f"band order {c.band_names} is not R, G, B(, NIR)")
    return present, "eo_bands"


def _aoi_to_item(aoi_4326: MultiPolygon, epsg: int) -> MultiPolygon:
    t = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    g = shapely.transform(aoi_4326, lambda xy: np.column_stack(t.transform(xy[:, 0], xy[:, 1])))
    return g if isinstance(g, MultiPolygon) else MultiPolygon([g])


def admit_source(candidate: SourceCandidate, aoi_geojson_4326: dict[str, Any]) -> SourceImage:
    """Run every ``cv.source.v1`` §1/§4 check in order, then read the window (§5). Raises :class:`CvRefused`."""
    _check_source(candidate)
    acquired = _acquisition_date(candidate)
    _check_grid(candidate)
    present, order_source = _check_bands(candidate)
    geom = shape(aoi_geojson_4326)
    aoi_4326 = geom if isinstance(geom, MultiPolygon) else MultiPolygon([geom] if isinstance(geom, Polygon) else list(geom.geoms))
    aoi_item = _aoi_to_item(aoi_4326, candidate.crs_epsg)
    a, _, c0, _, e, f0 = candidate.transform
    _, h_img, w_img = candidate.pixels.shape
    footprint = box(c0, f0 + e * h_img, c0 + a * w_img, f0)
    if not footprint.covers(aoi_item):
        raise _refuse("cv_aoi_not_within_single_item", "the AOI is not within the item footprint")
    aoi_area = geodesic_area_m2(aoi_4326)
    if aoi_area > V.MAX_AOI_M2:
        raise _refuse("cv_aoi_too_large", f"AOI area {aoi_area:.0f} m² exceeds {V.MAX_AOI_M2:.0f} m²")
    minx, miny, maxx, maxy = aoi_item.bounds
    m = V.WINDOW_MARGIN_PX
    col0 = max(0, math.floor((minx - c0) / a) - m)
    col1 = min(w_img, math.ceil((maxx - c0) / a) + m)
    row0 = max(0, math.floor((maxy - f0) / e) - m)
    row1 = min(h_img, math.ceil((miny - f0) / e) + m)
    if (col1 - col0) < V.MIN_WINDOW_PX or (row1 - row0) < V.MIN_WINDOW_PX:
        raise _refuse("cv_aoi_too_small", f"AOI window {col1 - col0} × {row1 - row0} px is below {V.MIN_WINDOW_PX} px")
    rgb = _read_rgb(candidate.pixels, row0, row1, col0, col1)
    win_t = (a, 0.0, c0 + a * col0, 0.0, e, f0 + e * row0)
    valid = np.ones(rgb.shape[1:], dtype=bool)
    if candidate.nodata is not None:
        valid = ~np.all(rgb == candidate.nodata, axis=0)
    in_aoi = geometry_mask(
        [aoi_item.__geo_interface__], out_shape=rgb.shape[1:], transform=Affine(*win_t), all_touched=False, invert=True
    )
    inspectable = valid & in_aoi
    centroid = aoi_4326.centroid
    px_area = a * (-e) / areal_scale(candidate.crs_epsg, centroid.x, centroid.y)
    rgb.setflags(write=False)
    inspectable.setflags(write=False)
    href = candidate.href.split("?", 1)[0] if candidate.href else None  # S-L5: never keep a signed query string
    lims = ("cv_synthetic_source",) if candidate.source == "synthetic" else ()
    return SourceImage(
        source=candidate.source,
        item_id=candidate.item_id,
        acquisition_date=acquired,
        crs_epsg=candidate.crs_epsg,
        transform=tuple(float(v) for v in win_t),  # type: ignore[arg-type]
        rgb=rgb,
        inspectable=inspectable,
        nodata=candidate.nodata,
        bands_present=present,
        band_order_source=order_source,
        window_sha256=sha256_hex(rgb.tobytes(order="C")),
        href=href,
        naip_state=candidate.naip_state,
        aoi_item=aoi_item,
        aoi_area_m2=float(aoi_area),
        inspectable_area_m2=float(inspectable.sum()) * px_area,
        lonlat_centroid=(float(centroid.x), float(centroid.y)),
        limitations=lims,
        catalog=candidate.catalog,
    )


def _read_rgb(px: np.ndarray | WindowReader, row0: int, row1: int, col0: int, col1: int) -> np.ndarray:
    """Bands 1–3 of the window, exactly as stored (no resampling, no reordering)."""
    if isinstance(px, np.ndarray):
        return np.ascontiguousarray(px[:3, row0:row1, col0:col1], dtype=np.uint8)
    rgb = px.read_rgb_window(row0, row1, col0, col1)
    if rgb.dtype != np.uint8 or rgb.shape != (3, row1 - row0, col1 - col0):
        raise _refuse("cv_read_failed", "the window read returned an unexpected shape or dtype")
    return np.ascontiguousarray(rgb)


def pixel_area_m2(image: SourceImage) -> float:
    """C3 §7 style true pixel area at the AOI centroid for this window."""
    lon, lat = image.lonlat_centroid
    return image.gsd_x * image.gsd_y / areal_scale(image.crs_epsg, lon, lat)
