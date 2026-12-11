"""CV refusal and failure codes. Every refusal path has exactly one stable code (CV-E1, CV-E3)."""

from __future__ import annotations

from typing import Any, Final

from aether.domain.errors import AetherError

SOURCE_CODES: Final = frozenset(
    {
        "cv_source_not_allowed",
        "cv_aoi_not_within_single_item",
        "cv_acquisition_date_invalid",
        "cv_gsd_unsupported",
        "cv_crs_unsupported",
        "cv_geotransform_unsupported",
        "cv_dtype_unsupported",
        "cv_bands_unsupported",
        "cv_aoi_too_small",
        "cv_aoi_too_large",
        # source §7 outcomes reachable from the Stage D NAIP adapter
        "cv_no_item",
        "cv_asset_missing",
        "cv_href_not_allowed",
        "cv_read_failed",
    }
)
DETECTOR_CODES: Final = frozenset({"cv_model_vocabulary_invalid", "cv_model_unavailable", "cv_inference_failed"})
POSTPROCESS_CODES: Final = frozenset({"cv_identity_collision", "cv_detection_cap_exceeded"})
COMPARE_CODES: Final = frozenset(
    {"cv_compare_aoi_mismatch", "cv_compare_order_invalid", "cv_compare_model_mismatch", "cv_compare_input_not_ok"}
)
FUSION_CODES: Final = frozenset(
    {
        "cv_fusion_change_run_invalid",
        "cv_fusion_cv_run_invalid",
        "cv_fusion_aoi_mismatch",
        "cv_fusion_temporal_offset_exceeded",
        "cv_fusion_cap_exceeded",
        "cv_fusion_period_invalid",
    }
)
SYSTEM_CODES: Final = frozenset({"cv_disabled"})
ALL_CODES: Final = SOURCE_CODES | DETECTOR_CODES | POSTPROCESS_CODES | COMPARE_CODES | FUSION_CODES | SYSTEM_CODES


class CvRefused(AetherError):
    """A contract refusal: the input is outside what a CV contract accepts. Never retryable."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        if code not in ALL_CODES:
            raise ValueError(f"unregistered CV code {code!r}")
        super().__init__(code, message, http_status=422, retryable=False, details=details)
