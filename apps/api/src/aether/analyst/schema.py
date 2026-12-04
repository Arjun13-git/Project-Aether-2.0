"""``analyst.v2`` structured output contract (C8A §5): Pydantic models, vocabularies and the exported JSON Schema.

The model output contains **no free text**: every string is an enumerated value, an evidence ID or the
packet hash. All keys are required (nullable where C8A §5.1 shows ``| null``) and no other key is
allowed. The vocabularies below are the single source for both the Pydantic models and the
validator's staged checks (``aether.analyst.validator``).

The exported JSON Schema is the normative production schema (C8A §9.6). It is not adapted to any
provider; a provider projection, if ever needed, is a separate pinned artifact (Stage 8).
"""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Any, Final, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from aether.analyst.versions import CONTRACT_VERSION
from aether.domain.registries import LIMITATIONS

# --- vocabularies (C8A §5.1, §5.3, §5.4) -------------------------------------------------------------

ClaimType = Literal[
    "run_outcome",
    "run_not_compared",
    "periods_compared",
    "observations_usable",
    "joint_coverage",
    "coregistration_result",
    "reference_mode",
    "change_event_count",
    "change_extent_total",
    "change_extent_category",
    "largest_category",
    "index_delta_statistic",
    "index_period_statistic",
    "event_summary",
    "event_correlate",
    "event_index_change",
    "event_boundary",
]
Section = Literal["summary", "finding", "event"]
Category = Literal["water_increase", "water_decrease", "built_bare_increase", "veg_loss", "veg_gain", "other_significant"]
Index = Literal["ndvi", "ndwi", "mndwi", "ndbi"]
Statistic = Literal["mean", "median", "p10", "p90"]
Period = Literal["a", "b"]
Topic = Literal[
    "cause_of_change",
    "object_or_feature_identity",
    "activity_or_intent",
    "land_cover_or_land_use",
    "events_not_in_packet",
    "scene_or_acquisition_details",
    "accuracy_or_calibration",
    "spatial_location_or_relationships",
    "prediction_or_forecast",
    "other_out_of_scope",
]
ReasonCode = Literal[
    "no_analysis_run",
    "analysis_pending",
    "insufficient_observations",
    "insufficient_coverage",
    "coregistration_failed",
    "not_computed",
    "resolution_insufficient",
    "out_of_scope",
    "requires_human_judgement",
    "not_in_packet",
    "events_truncated",
    "blocked_by_limitation",
]
# Registered limitation codes (frozen Phase 1/2 registry), sorted for a deterministic schema.
CAVEAT_CODES: Final[tuple[str, ...]] = tuple(sorted(LIMITATIONS))
CaveatCode = Literal[
    "coregistration_not_verified",
    "event_truncated_by_aoi",
    "index_resolution_20m",
    "ndbi_not_builtup_detector",
    "partial_coverage",
    "robust_reference_unavailable",
    "scl_bright_surface_confusion",
    "scl_thin_cloud_omission",
    "thresholds_untuned",
    "widespread_change",
]

CLAIM_TYPES: Final = get_args(ClaimType)
SECTIONS: Final = get_args(Section)
CATEGORIES: Final = get_args(Category)
INDICES: Final = get_args(Index)
STATISTICS: Final = get_args(Statistic)
PERIODS: Final = get_args(Period)
TOPICS: Final = get_args(Topic)
REASON_CODES: Final = get_args(ReasonCode)

EVIDENCE_ID_PATTERN: Final = r"^ev_[0-9a-f]{32}$"
PACKET_SHA256_PATTERN: Final = r"^[0-9a-f]{64}$"

MAX_RAW_BYTES: Final = 32 * 1024  # C8A §5.1 / S1 (model raw response; not the 256 KiB packet cap)
MAX_CLAIMS: Final = 40
MAX_EVIDENCE_PER_CLAIM: Final = 4
MAX_CAVEATS: Final = 16
MAX_UNANSWERED: Final = 10

TOP_LEVEL_KEYS: Final = ("contract", "packet_sha256", "claims", "caveat_codes", "unanswered")
CLAIM_KEYS: Final = ("claim_type", "section", "evidence_ids", "event_evidence_id", "category", "index", "statistic", "period")
UNANSWERED_KEYS: Final = ("topic", "reason_code")

EvidenceId = Annotated[str, StringConstraints(pattern=EVIDENCE_ID_PATTERN)]
PacketSha256 = Annotated[str, StringConstraints(pattern=PACKET_SHA256_PATTERN)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Claim(_Strict):
    claim_type: ClaimType
    section: Section
    evidence_ids: Annotated[
        list[EvidenceId],
        Field(min_length=1, max_length=MAX_EVIDENCE_PER_CLAIM, json_schema_extra={"uniqueItems": True}),
    ]
    event_evidence_id: EvidenceId | None
    category: Category | None
    index: Index | None
    statistic: Statistic | None
    period: Period | None


class Unanswered(_Strict):
    topic: Topic
    reason_code: ReasonCode


class AnalystAnswer(_Strict):
    """``analyst.v2`` (C8A §5.1). Uniqueness rules (``uniqueItems``) are enforced by the validator (S3)."""

    contract: Literal["analyst.v2"]
    packet_sha256: PacketSha256
    claims: Annotated[list[Claim], Field(min_length=1, max_length=MAX_CLAIMS)]
    caveat_codes: Annotated[list[CaveatCode], Field(max_length=MAX_CAVEATS, json_schema_extra={"uniqueItems": True})]
    unanswered: Annotated[list[Unanswered], Field(max_length=MAX_UNANSWERED)]


def response_json_schema() -> dict[str, Any]:
    """The production ``analyst.v2`` JSON Schema, exported from :class:`AnalystAnswer`."""
    return AnalystAnswer.model_json_schema(mode="validation")


def response_json_schema_bytes() -> bytes:
    """Canonical bytes of the production schema (sorted keys, compact, ASCII). Their sha256 is pinned."""
    return json.dumps(response_json_schema(), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def response_json_schema_sha256() -> str:
    return hashlib.sha256(response_json_schema_bytes()).hexdigest()


assert CONTRACT_VERSION == "analyst.v2"
assert get_args(CaveatCode) == CAVEAT_CODES, "CaveatCode must list exactly the registered limitation codes"
