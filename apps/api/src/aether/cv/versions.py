"""Frozen CV contract versions and parameters (ADR-025). Changing any value is a version bump (I-17).

Every threshold here is an **untuned, versioned engineering default**. None is calibrated (I-20).
Integer and rational forms are what the algorithms compare. The float forms are only recorded.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Final

SOURCE_VERSION: Final = "cv.source.v1"
DETECTOR_VERSION: Final = "cv.detector.v2"  # v1 retired 2026-12-12 (no-object slot competed in the §6 argmax)
POSTPROCESS_VERSION: Final = "cv.postprocess.v1"
MATCH_VERSION: Final = "cv.match.v2"  # v1 superseded 2026-12-05 (Stage C.1: registration gate)
REGISTER_VERSION: Final = "cv.register.v2"
FUSION_VERSION: Final = "cv.fusion.v1"
EVAL_VERSION: Final = "cv.eval.v2"  # v1 retired 2026-12-12 (AP@0.5 score domain was unstated)
DETECTIONS_WRITER_ID: Final = "cv.detections.gpkg.det1"

VERSIONS: Final[dict[str, str]] = {
    "source": SOURCE_VERSION,
    "detector": DETECTOR_VERSION,
    "postprocess": POSTPROCESS_VERSION,
    "match": MATCH_VERSION,
    "register": REGISTER_VERSION,
    "fusion": FUSION_VERSION,
    "eval": EVAL_VERSION,
    "detections_writer": DETECTIONS_WRITER_ID,
}

# --- cv.source.v1 §4 -----------------------------------------------------------------------------
GSD_MIN_M: Final = 0.55
GSD_MAX_M: Final = 0.65
GSD_PROPERTY_TOLERANCE_M: Final = 0.01
MIN_WINDOW_PX: Final = 128
MAX_AOI_M2: Final = 10_000_000.0
WINDOW_MARGIN_PX: Final = 32
ACCEPTED_SOURCES: Final = ("usda_naip", "synthetic")
SYNTHETIC_ITEM_PREFIX: Final = "synthetic:"
SYNTHETIC_ATTRIBUTION: Final = "Synthetic test imagery; not an observation"
NAIP_ATTRIBUTION: Final = "NAIP imagery: USDA Farm Production and Conservation Business Center, Geospatial Enterprise Operations"


def accepted_epsg(epsg: int) -> bool:
    """NAD83 / UTM (26901–26923) or WGS84 / UTM north (32601–32660)."""
    return 26901 <= epsg <= 26923 or 32601 <= epsg <= 32660


# --- cv.detector.v2 §5 (unchanged from v1) -----------------------------------------------------------------------------
TILE_SIZE: Final = 512
TILE_STRIDE: Final = 448
TILE_MIN_INSPECTABLE_FRACTION: Final = 0.05
NORM_MEAN: Final = (0.485, 0.456, 0.406)
NORM_STD: Final = (0.229, 0.224, 0.225)

# --- cv.postprocess.v1 §1 --------------------------------------------------------------------------
TAU_DET: Final = 0.50
TAU_FLOOR: Final = 0.25
TAU_DET_Q: Final = 5000
TAU_FLOOR_Q: Final = 2500
NMS_IOU: Final = Fraction(1, 2)
MIN_BOX_SIDE_M: Final = 2.4
MAX_DETECTIONS: Final = 5000
EDGE_PX: Final = 1
COORD_Q: Final = 100  # hundredths of a pixel
SCORE_Q: Final = 10_000

# --- cv.match.v2 §2 --------------------------------------------------------------------------------
REG_MAX_SHIFT_M: Final = 12.0
# v1's ``reg_max_error = 0.30`` gate on the raw phase-correlation error is removed: under scikit-image 0.26
# (normalization="phase") that value is ≈ 1.0 for identical, shifted and unrelated images alike (Stage C.1 audit).
# The raw error is still recorded, as a non-gating diagnostic only (mirrors Phase 2 C-02).
REG_AGREEMENT_METRIC: Final = "pearson_r.green.int_shift.v1"
REG_MIN_AGREEMENT: Final = Fraction(1, 2)  # untuned engineering default; not derived from data (CV-E4 must evaluate)
REG_AGREEMENT_MIN_OVERLAP_PX: Final = 256
REG_AGREEMENT_MIN_SUPPORT: Final = Fraction(4, 5)  # jointly valid fraction of the post-shift overlap
REG_MIN_WINDOW_PX: Final = 256
REG_MIN_VALID_FRACTION: Final = 0.80
REG_UPSAMPLE_FACTOR: Final = 10
TAU_MATCH: Final = Fraction(1, 2)
TAU_POSSIBLE: Final = Fraction(1, 10)
D_REGISTERED_MM: Final = 3_000
D_UNREGISTERED_MM: Final = 12_000

# --- cv.fusion.v1 §3, §5, §6 -----------------------------------------------------------------------
TAU_GEO_M: Final = 10.0
MAX_OFFSET_DAYS: Final = 366
DENSIFY_M: Final = 1.0
MAX_FUSION_RECORDS: Final = 20_000


def postprocess_parameters() -> dict[str, object]:
    return {
        "tau_det": TAU_DET,
        "tau_floor": TAU_FLOOR,
        "nms_iou": str(NMS_IOU),
        "min_box_side_m": MIN_BOX_SIDE_M,
        "max_detections": MAX_DETECTIONS,
        "edge_px": EDGE_PX,
        "tile_size": TILE_SIZE,
        "tile_stride": TILE_STRIDE,
        "tile_min_inspectable_fraction": TILE_MIN_INSPECTABLE_FRACTION,
        "norm_mean": list(NORM_MEAN),
        "norm_std": list(NORM_STD),
        "untuned": True,
    }


def match_parameters() -> dict[str, object]:
    return {
        "reg_max_shift_m": REG_MAX_SHIFT_M,
        "reg_agreement_metric": REG_AGREEMENT_METRIC,
        "reg_min_agreement": str(REG_MIN_AGREEMENT),
        "reg_agreement_min_overlap_px": REG_AGREEMENT_MIN_OVERLAP_PX,
        "reg_agreement_min_support": str(REG_AGREEMENT_MIN_SUPPORT),
        "reg_min_window_px": REG_MIN_WINDOW_PX,
        "reg_min_valid_fraction": REG_MIN_VALID_FRACTION,
        "reg_upsample_factor": REG_UPSAMPLE_FACTOR,
        "tau_match": str(TAU_MATCH),
        "tau_possible": str(TAU_POSSIBLE),
        "d_registered_m": D_REGISTERED_MM / 1000,
        "d_unregistered_m": D_UNREGISTERED_MM / 1000,
        "untuned": True,
    }


def fusion_parameters() -> dict[str, object]:
    return {
        "tau_geo_m": TAU_GEO_M,
        "max_offset_days": MAX_OFFSET_DAYS,
        "densify_m": DENSIFY_M,
        "max_records": MAX_FUSION_RECORDS,
        "untuned": True,
    }


# --- Stage D infrastructure (ADR-025 Stage D) --------------------------------------------------------------
# None of these enters ``VERSIONS``: they identify a detector or a source read and travel in the detector identity
# (manifest) and the source record, so Stage C request keys and hashes are unchanged.

# cv.detector.v2 §2.2 / §4: model manifest and serving runtime.
MODEL_MANIFEST_VERSION: Final = "cv.model_manifest.v1"
ORT_VERSION: Final = "1.32.0"  # licence verified from the bundled wheel LICENSE (MIT), wheel sha256 pinned in uv.lock
ORT_PROVIDER: Final = "CPUExecutionProvider"  # the only provider ever passed to a session
ORT_SESSION_OPTIONS: Final[dict[str, str]] = {
    "intra_op_num_threads": "1",
    "inter_op_num_threads": "1",
    "execution_mode": "ORT_SEQUENTIAL",
    "graph_optimization_level": "ORT_ENABLE_BASIC",
    "use_deterministic_compute": "true",
}
# The §5 input tensor as implemented by ``detector.tile_tensor``. PROVISIONAL for RF-DETR: Stage E must confirm the
# constants against the verified export; a difference is a cv.detector version bump (detector §5).
PREPROCESS_ID: Final = "cv.preprocess.rgb8_div255_imagenet_nchw512.v1"
# The cv.detector.v2 §6 decoding: per query, the argmax over the logits of the *mapped* class indices only (ties to the
# lower index), sigmoid score of that logit; unmapped slots (RF-DETR's trailing no-object slot) are never read; a
# non-finite mapped logit gives a NaN score; normalised cx/cy/w/h → tile px. Historical: v1 took the argmax over every
# logit ("cv.decode.cxcywh_sigmoid_argmax.v1"), which let the no-object slot hide a building (CV-DETECTOR-CONTRACT-v1).
DECODER_ID: Final = "cv.decode.cxcywh_sigmoid_mapped_argmax.v2"
RETIRED_DECODER_IDS: Final = ("cv.decode.cxcywh_sigmoid_argmax.v1",)
MODEL_ARTIFACT_CLASSES: Final = ("synthetic_test", "production")
SYNTHETIC_TEST_MODEL_PREFIX: Final = "aether.cv.synthetic_test."
PRODUCTION_MODEL_ID: Final = "aether.cv.building.rfdetr_s"
ONNX_OPSET: Final = 17

# cv.source.v1 §2–§3: NAIP via Planetary Computer. Host observed in a live STAC response on 2026-12-08.
PC_STAC_API: Final = "https://planetarycomputer.microsoft.com/api/stac/v1"
NAIP_COLLECTION: Final = "naip"
NAIP_ASSET_KEY: Final = "image"
NAIP_HREF_HOST: Final = "naipeuwest.blob.core.windows.net"
NAIP_HREF_PATH_PREFIX: Final = "/naip/"
PC_SAS_TOKEN_URL: Final = "https://planetarycomputer.microsoft.com/api/sas/v1/token/naip"
SOURCE_READ_ATTEMPTS: Final = 3  # source §7: at most 3 attempts with the C1 back-off policy
