"""CV-E2 runner: build the full synthetic scenario in a fresh process and print its canonical hashes.

The hashes cover the five CV-E2 surfaces plus one passing and one failing ``cv.register.v2`` registration.

Used by ``tests/unit/test_cv_determinism.py``. Output is one JSON object on stdout. Nothing is written except one
GeoPackage per run, into a temporary directory that is removed afterwards.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path


def scenario() -> dict[str, str]:
    import numpy as np
    from shapely.geometry import box

    from aether.cv import match as M
    from aether.cv import pipeline as P
    from aether.cv.artifacts import write_detections_gpkg
    from aether.cv.canonical import canonical_sha256
    from aether.cv.evidence import bundle_sha256
    from aether.cv.postprocess import map_box_mm
    from tests import cv_world as W

    aoi = W.aoi_record()
    fk = W.fake()
    a = P.detect(aoi, W.candidate("a"), fk.for_item(W.ITEM_A))
    t = a.run.image.transform
    origin = (round((W.Y0 - t[5]) / W.GSD), round((t[2] - W.X0) / W.GSD))
    b = P.detect(aoi, W.candidate("b", nodata_patch=True, window_origin=origin), fk.for_item(W.ITEM_B))
    cmp = P.compare_runs(aoi, a, b)
    d = box(*(v / 1000 for v in map_box_mm(a.run.image, a.run.reported[0])))
    ctx = W.spectral_context([("ev_" + "1" * 32, 1, "veg_loss", "moderate", d.buffer(15, join_style="mitre"))], aoi_id=aoi["id"])
    fus = P.fuse_compared(aoi, a, b, cmp, ctx, "k" * 64)
    # cv.register.v2 failing path: B = 0.3 × shifted A + 0.7 × unrelated texture (agreement_below_threshold)
    mix = np.clip(
        np.rint(0.3 * W._image(7, W.SHIFT_ROWS, W.SHIFT_COLS).astype(float) + 0.7 * W._image(99, 0, 0).astype(float)), 0, 255
    ).astype(np.uint8)
    poor = P.detect(aoi, W.candidate("b", pixels=mix), fk.for_item(W.ITEM_B))
    reg_fail = M.register_pair(a.run.image, poor.run.image)
    with tempfile.TemporaryDirectory() as tmp:
        gp = write_detections_gpkg(Path(tmp) / "cv_detections.gpkg", a.run)
    return {
        "cv_detections_json": a.run.detections_sha256,
        "cv_detections_gpkg": gp.sha256,
        "cv_matches_json": cmp.result.matches_sha256,
        "cv_fusion_json": fus.result.fusion_sha256,
        "registration_pass": canonical_sha256(cmp.result.registration.canonical()),
        "registration_fail": canonical_sha256(reg_fail.canonical()),
        "evidence_bundle": bundle_sha256([*a.evidence, *b.evidence, *cmp.evidence, *fus.evidence]),
        "request_keys": "/".join([a.request_key[:12], b.request_key[:12], cmp.request_key[:12], fus.request_key[:12]]),
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(scenario(), sort_keys=True))
