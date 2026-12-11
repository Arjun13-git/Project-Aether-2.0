"""CV-E2 (Stage D) runner: the synthetic world through the real ONNX Runtime path in a fresh process.

The tiny synthetic ONNX model is generated into a temporary directory, hash-verified and loaded with the pinned
CPU-only runtime. Detection (A and B), ``cv.match.v2`` comparison and ``cv.fusion.v1`` fusion then run unchanged.
Output is one JSON object of canonical hashes on stdout. The temporary directory is removed afterwards.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path


def scenario() -> dict[str, str]:
    from shapely.geometry import box

    from aether.cv import pipeline as P
    from aether.cv.artifacts import write_detections_gpkg
    from aether.cv.canonical import canonical_sha256
    from aether.cv.evidence import bundle_sha256
    from aether.cv.onnx_detector import OnnxDetector
    from aether.cv.postprocess import map_box_mm
    from tests import cv_onnx_fixture as F
    from tests import cv_world as W

    aoi = W.aoi_record()
    with tempfile.TemporaryDirectory() as tmp:
        mp, mo, _ = F.write(Path(tmp))
        det = OnnxDetector.from_files(mp, mo)
        a = P.detect(aoi, W.candidate("a"), det)
        t = a.run.image.transform
        origin = (round((W.Y0 - t[5]) / W.GSD), round((t[2] - W.X0) / W.GSD))
        b = P.detect(aoi, W.candidate("b", nodata_patch=True, window_origin=origin), det)
        cmp = P.compare_runs(aoi, a, b)
        d = box(*(v / 1000 for v in map_box_mm(a.run.image, a.run.reported[0])))
        ctx = W.spectral_context(
            [("ev_" + "2" * 32, 1, "veg_loss", "moderate", d.buffer(15, join_style="mitre"))], aoi_id=aoi["id"]
        )
        fus = P.fuse_compared(aoi, a, b, cmp, ctx, "k" * 64)
        gp = write_detections_gpkg(Path(tmp) / "cv_detections.gpkg", a.run)
    return {
        "model_sha256": det.identity.model_sha256,
        "detector_identity": canonical_sha256(det.identity.as_dict()),
        "input_tensors_a": a.run.inference.input_tensors_sha256,
        "cv_detections_json": a.run.detections_sha256,
        "cv_detections_json_b": b.run.detections_sha256,
        "cv_detections_gpkg": gp.sha256,
        "cv_matches_json": cmp.result.matches_sha256,
        "registration": canonical_sha256(cmp.result.registration.canonical()),
        "cv_fusion_json": fus.result.fusion_sha256,
        "evidence_bundle": bundle_sha256([*a.evidence, *b.evidence, *cmp.evidence, *fus.evidence]),
        "request_keys": "/".join([a.request_key[:12], b.request_key[:12], cmp.request_key[:12], fus.request_key[:12]]),
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(scenario(), sort_keys=True))
