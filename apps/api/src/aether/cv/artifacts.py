"""Deterministic CV artifacts: ``cv_detections.gpkg`` and the canonical JSON files (postprocess §6, match §7, fusion §6).

The GeoPackage mirrors the settings proven byte-deterministic for ``change_events.gpkg`` (gate G1):
- pyogrio raw write with fixed ordered fields;
- features in canonical order with FID 1..N;
- ``SPATIAL_INDEX=YES``, ``FID=fid``, ``GEOMETRY_NAME=geom``, and ``OGR_CURRENT_DATE`` pinned;
- a fresh file per write, 2-D little-endian WKB.

It writes a **separate** layer and file. ``change_events.gpkg`` and its writer are untouched; only the process-wide
GDAL-config lock is shared, so the two writers can never interleave their pinned-date window.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pyogrio
import shapely
from pyogrio import raw

from aether.cv import versions as V
from aether.cv.postprocess import DetectionRun, native_polygon
from aether.geo.io.vector import _WRITE_LOCK, PINNED_DATE  # shared process-wide GDAL config lock (read-only use)

LAYER: Final = "cv_detections"
DRIVER: Final = "GPKG"
MEDIA_TYPE: Final = "application/geopackage+sqlite3"
GEOMETRY_TYPE: Final = "Polygon"
FIELDS: Final[tuple[tuple[str, str], ...]] = (
    ("detection_id", "object"),
    ("class", "object"),
    ("tier", "object"),
    ("score_q", "int32"),
    ("flags", "object"),
)
LAYER_OPTIONS: Final[dict[str, str]] = {"SPATIAL_INDEX": "YES", "FID": "fid", "GEOMETRY_NAME": "geom"}
_GDAL_CONFIG_KEY: Final = "OGR_CURRENT_DATE"


@dataclass(frozen=True)
class FileArtifact:
    path: Path
    sha256: str
    bytes: int
    media_type: str
    ext: str


def write_bytes(path: Path, data: bytes, media_type: str = "application/json") -> FileArtifact:
    path = Path(path)
    path.write_bytes(data)
    return FileArtifact(path, hashlib.sha256(data).hexdigest(), len(data), media_type, "json")


def write_detections_gpkg(path: Path, run: DetectionRun) -> FileArtifact:
    """Write every detection (both tiers) in canonical order, in the source CRS."""
    dets = run.detections
    wkb = np.array([shapely.to_wkb(native_polygon(run.image, d), output_dimension=2, byte_order=1) for d in dets], dtype=object)
    columns = {
        "detection_id": np.array([d.detection_id for d in dets], dtype=object),
        "class": np.array([d.cls for d in dets], dtype=object),
        "tier": np.array([d.tier for d in dets], dtype=object),
        "score_q": np.array([d.score_q for d in dets], dtype="int32"),
        "flags": np.array([",".join(d.flags) for d in dets], dtype=object),
    }
    path = Path(path)
    with _WRITE_LOCK:
        previous = pyogrio.get_gdal_config_option(_GDAL_CONFIG_KEY)
        pyogrio.set_gdal_config_options({_GDAL_CONFIG_KEY: PINNED_DATE})
        try:
            path.unlink(missing_ok=True)
            raw.write(
                str(path),
                wkb,
                [columns[name] for name, _ in FIELDS],
                [name for name, _ in FIELDS],
                layer=LAYER,
                driver=DRIVER,
                geometry_type=GEOMETRY_TYPE,
                crs=f"EPSG:{run.image.crs_epsg}",
                encoding="UTF-8",
                layer_options=dict(LAYER_OPTIONS),
            )
        finally:
            pyogrio.set_gdal_config_options({_GDAL_CONFIG_KEY: previous})
    data = path.read_bytes()
    return FileArtifact(path, hashlib.sha256(data).hexdigest(), len(data), MEDIA_TYPE, "gpkg")


def writer_metadata() -> dict[str, str]:
    return {
        "writer_id": V.DETECTIONS_WRITER_ID,
        "pyogrio": pyogrio.__version__,
        "gdal": pyogrio.__gdal_version_string__,
    }
