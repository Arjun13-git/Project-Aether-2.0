"""Deterministic analyst evidence packet ``analyst.packet.v2`` (C8A §2–§3).

Pure transformation: typed source records (loaded by :mod:`aether.analyst.packet_source`) → packet
dict → canonical bytes → sha256. No database, clock, randomness or environment is consulted.

The packet is an **allow-list** boundary. Every field is copied explicitly from a source record
field or a fact key named in :data:`FACT_ALLOW_LIST`; nothing is serialised wholesale and then
filtered. A violated grounding, eligibility, numeric or text-hygiene rule fails closed with an
:class:`PacketError`; the builder never drops a violation and returns a packet that looks valid.
"""

from __future__ import annotations

import math
import unicodedata
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any, Final

from aether.analyst import canonical
from aether.analyst.versions import CONTRACT_VERSION, PACKET_VERSION, TASK, VOCABULARY_VERSION
from aether.domain.errors import AetherError
from aether.domain.registries import LIMITATIONS

# --- frozen packet constants (C8A §3) -------------------------------------------------------------

EVENT_CAP: Final = 20  # C8A §3.4 (C8 §3 cap, unchanged)
EVENT_ORDER: Final = "event_area_desc_then_event_label_asc"
MAX_PACKET_BYTES: Final = 256 * 1024  # C8A §2
MAX_STRING_CHARS: Final = 500  # C8A §3.3 text hygiene
DELTA_CONVENTION: Final = "B - A"
PARAMETERS_CALIBRATION: Final = "untuned engineering defaults (C5 §9), not calibrated values"

ELIGIBLE_OUTCOMES: Final = ("completed", "insufficient_observations", "insufficient_coverage", "coregistration_failed")

# Run-bound evidence kinds included in the packet (C8A §3.2 item 1), in the §3.6 array order after
# aoi_measurement (item 2).
RUN_KINDS: Final = ("coverage_statistic", "coregistration_check", "change_summary", "index_statistic", "change_event")
KIND_ORDER: Final = {k: i for i, k in enumerate(("aoi_measurement", *RUN_KINDS))}
# Explicitly excluded by C8A §3.2 (not run-bound in C7; STAC-derived strings). Anything else fails closed.
EXCLUDED_KINDS: Final = frozenset({"scene_metadata", "catalog_query"})
PERIOD_ORDER: Final = {None: 0, "a": 1, "b": 2, "delta": 3}
INDEX_ORDER: Final = {None: 0, "ndvi": 1, "ndwi": 2, "mndwi": 3, "ndbi": 4}

# C8A §3.3 fact allow-list (analyst.packet.v2: coregistration_check.facts.gate is NOT included).
FACT_ALLOW_LIST: Final[Mapping[str, tuple[str, ...]]] = {
    "aoi_measurement": ("aoi_id", "crs"),
    "coverage_statistic": ("outcome", "run_type", "coverage_index", "period_a", "period_b", "mask_profile", "composite"),
    "index_statistic": ("index", "period", "formula", "grid", "typical_correlate", "composite_strategy", "outcome"),
    "coregistration_check": ("method", "status", "support_reason", "outcome"),
    "change_summary": (
        "mode",
        "coregistration_status",
        "outcome",
        "change_version",
        "parameters_calibration",
        "changed_area_semantics",
    ),
    "change_event": (
        "event_label",
        "category",
        "index_flags",
        "mode",
        "touches_aoi_boundary",
        "category_note",
        "confidence_band_note",
    ),
}
# The only allow-listed facts that may hold a non-string scalar (C7: facts are non-numeric except IDs).
_INT_FACTS: Final = frozenset({("change_event", "event_label")})
_BOOL_FACTS: Final = frozenset({("change_event", "touches_aoi_boundary")})

# C8A §3.5, static (analyst.vocab.v1). Categories are C5 §6; index correlates are C4 §4 / science.INDICES.
VOCABULARY: Final[Mapping[str, Any]] = {
    "version": VOCABULARY_VERSION,
    "categories": {
        "veg_loss": {"index_change": "significant NDVI decrease", "typical_correlate": "vegetation loss"},
        "veg_gain": {"index_change": "significant NDVI increase", "typical_correlate": "vegetation gain"},
        "water_increase": {"index_change": "significant MNDWI increase", "typical_correlate": "an increase in open water"},
        "water_decrease": {"index_change": "significant MNDWI decrease", "typical_correlate": "a decrease in open water"},
        "built_bare_increase": {
            "index_change": "significant NDBI increase without an NDVI increase",
            "typical_correlate": "more built-up or bare surface (NDBI is a weak proxy, not a built-up detector)",
        },
        "other_significant": {"index_change": "significant index change outside the named categories", "typical_correlate": None},
    },
    "indices": {
        "ndvi": "vegetation",
        "ndwi": "open water (McFeeters)",
        "mndwi": "open water",
        "ndbi": "built-up/bare surfaces (weak proxy)",
    },
    "confidence_band": {
        "meaning": "rule-based data-quality indicator (C5 §8), not a calibrated probability",
        "values": ["higher", "moderate", "lower"],
    },
}
EVENT_BANDS: Final = frozenset({"higher", "moderate", "lower"})
_FORBIDDEN_SUBSTRINGS: Final = ("<", ">", "`", "{{", "}}")


class PacketError(AetherError):
    """Packet construction failed closed (C8A §2, §3.3). No provider call may follow.

    Eligibility codes are the C8A §2/§12 API codes. Grounding, numeric and text-hygiene violations are
    ``packet_build_rejected`` with a ``reason`` in ``details``: they mean the stored evidence or the
    builder disagrees with the contract, which is a defect, not a user error.
    """


def _rejected(reason: str, message: str, **details: Any) -> PacketError:
    return PacketError("packet_build_rejected", message, http_status=500, details={"reason": reason, **details})


# --- typed source records (the only inputs; the loader selects exactly these columns) ------------


@dataclass(frozen=True)
class RunSource:
    id: uuid.UUID
    project_id: uuid.UUID
    aoi_id: uuid.UUID
    type: str
    status: str
    outcome: str | None
    period_a_start: date
    period_a_end: date  # inclusive (upper(daterange) − 1, as the API reports it)
    period_b_start: date | None
    period_b_end: date | None
    algorithm_versions: Mapping[str, Any]  # as recorded on the run


@dataclass(frozen=True)
class EvidenceSource:
    evidence_id: str
    project_id: uuid.UUID
    analysis_run_id: uuid.UUID | None
    kind: str
    facts: Mapping[str, Any]
    limitations: Sequence[Mapping[str, Any]]
    confidence_band: str
    content_sha256: str


@dataclass(frozen=True)
class MeasurementSource:
    measurement_id: str
    evidence_id: str
    quantity: str
    statistic: str
    status: str
    value: float | None
    unavailable_reason: str | None
    unit: str
    denominator_quantity: str | None
    denominator_measurement_id: str | None
    n_samples: int | None


@dataclass(frozen=True)
class AnalystPacket:
    """The built packet. ``canonical_json`` is the persisted/sent byte string; ``packet_sha256`` its hash."""

    packet_version: str
    analysis_run_id: str
    aoi_id: str
    packet: Mapping[str, Any]
    canonical_json: bytes
    packet_sha256: str


# --- eligibility (C8A §2, D7) ----------------------------------------------------------------------


def check_eligibility(run: RunSource) -> None:
    """Raise unless the run may produce a packet. Provider configuration is not the builder's concern."""
    if run.type != "change":
        raise PacketError("analysis_type_not_supported", f"{run.type} runs are not assessed in Phase 3.0", http_status=422)
    if run.status in ("queued", "running"):
        raise PacketError("analysis_not_completed", f"run is {run.status}", http_status=409)
    if run.status != "succeeded" or run.outcome not in ELIGIBLE_OUTCOMES:
        raise PacketError(
            "analysis_not_eligible",
            f"run status {run.status!r} / outcome {run.outcome!r} carries no assessable evidence",
            http_status=409,
        )
    if run.period_b_start is None or run.period_b_end is None:
        raise _rejected("run_periods_invalid", "change run without period B")


# --- builder ----------------------------------------------------------------------------------------


def build_packet(
    run: RunSource,
    run_evidence: Iterable[EvidenceSource],
    aoi_evidence: Iterable[EvidenceSource],
    measurements: Iterable[MeasurementSource],
) -> AnalystPacket:
    """Build ``analyst.packet.v2`` for one change run.

    ``run_evidence`` = every evidence row whose ``analysis_run_id`` is the run; ``aoi_evidence`` = the
    ``aoi_measurement`` rows whose ``facts.aoi_id`` is the run's AOI; ``measurements`` = the measurements
    of those rows. Input order is irrelevant: every array is ordered by the contract.
    """
    check_eligibility(run)
    run_id = str(run.id)
    completed = run.outcome == "completed"

    included: list[EvidenceSource] = []
    for ev in run_evidence:
        if ev.analysis_run_id != run.id:
            raise _rejected("evidence_out_of_run", "evidence of another run", evidence_id=ev.evidence_id)
        if ev.project_id != run.project_id:
            raise _rejected("evidence_out_of_project", "run evidence of another project", evidence_id=ev.evidence_id)
        if ev.kind in RUN_KINDS:
            included.append(ev)
        elif ev.kind not in EXCLUDED_KINDS:
            raise _rejected("unexpected_evidence_kind", f"run-bound evidence kind {ev.kind!r}", evidence_id=ev.evidence_id)

    aoi_rows = sorted(aoi_evidence, key=lambda e: e.evidence_id)
    if not aoi_rows:
        raise _rejected("aoi_evidence_missing", "no aoi_measurement evidence for the run's AOI")
    for ev in aoi_rows:
        if ev.kind != "aoi_measurement" or ev.analysis_run_id is not None:
            raise _rejected(
                "aoi_evidence_invalid", "AOI evidence must be run-independent aoi_measurement", evidence_id=ev.evidence_id
            )
        if ev.facts.get("aoi_id") != str(run.aoi_id):
            raise _rejected("evidence_out_of_aoi", "aoi_measurement of another AOI", evidence_id=ev.evidence_id)
        if ev.project_id != run.project_id:
            raise _rejected("evidence_out_of_project", "aoi_measurement of another project", evidence_id=ev.evidence_id)

    all_ev = [*aoi_rows, *included]
    by_id: dict[str, EvidenceSource] = {}
    for ev in all_ev:
        if ev.evidence_id in by_id:
            raise _rejected("duplicate_evidence", "evidence listed twice", evidence_id=ev.evidence_id)
        by_id[ev.evidence_id] = ev

    ms_by_ev: dict[str, list[MeasurementSource]] = {eid: [] for eid in by_id}
    seen_ms: set[str] = set()
    for m in measurements:
        if m.evidence_id not in ms_by_ev:
            raise _rejected(
                "measurement_out_of_packet", "measurement of evidence outside the packet", measurement_id=m.measurement_id
            )
        if m.measurement_id in seen_ms:
            raise _rejected("duplicate_measurement", "measurement listed twice", measurement_id=m.measurement_id)
        seen_ms.add(m.measurement_id)
        ms_by_ev[m.evidence_id].append(m)

    _check_run_structure(run, included)

    # Event selection (C8A §3.4).
    events = [e for e in included if e.kind == "change_event"]
    events_total = _events_total(included, ms_by_ev) if completed else 0
    if len(events) != events_total:
        raise _rejected("event_count_mismatch", f"{len(events)} change_event evidence rows, summary reports {events_total}")
    ranked = sorted(events, key=lambda e: _event_rank_key(e, ms_by_ev[e.evidence_id]))
    selected = ranked[:EVENT_CAP]
    rank = {e.evidence_id: i for i, e in enumerate(selected)}
    packet_ev = [e for e in all_ev if e.kind != "change_event" or e.evidence_id in rank]

    entries = [_entry(run, ev, ms_by_ev[ev.evidence_id]) for ev in packet_ev]
    entries.sort(
        key=lambda x: (
            KIND_ORDER[x["kind"]],
            PERIOD_ORDER[x["period"]],
            INDEX_ORDER[x["index"]],
            rank.get(x["evidence_id"], -1),
            x["evidence_id"],
        )
    )

    packet: dict[str, Any] = {
        "packet_version": PACKET_VERSION,
        "contract": CONTRACT_VERSION,
        "task": TASK,
        "run": {
            "analysis_run_id": run_id,
            "aoi_id": str(run.aoi_id),
            "type": run.type,
            "status": run.status,
            "outcome": run.outcome,
            "period_a": {"start": run.period_a_start.isoformat(), "end": run.period_a_end.isoformat()},
            "period_b": {"start": run.period_b_start.isoformat(), "end": run.period_b_end.isoformat()},  # type: ignore[union-attr]
            "delta_convention": DELTA_CONVENTION,
            "algorithm_versions": _plain_str_map(run.algorithm_versions, "run.algorithm_versions"),
            "parameters_calibration": PARAMETERS_CALIBRATION,
        },
        "evidence": entries,
        "events": {
            "selection": {
                "order": EVENT_ORDER,
                "cap": EVENT_CAP,
                "events_total": events_total,
                "events_returned": len(selected),
                "events_truncated": events_total > len(selected),
            },
            "evidence_ids": [e.evidence_id for e in selected],
        },
        "limitations": _combined_limitations(entries),
        "vocabulary": _copy_json(VOCABULARY),
        "untrusted": {},
    }
    check_text_hygiene(packet)
    try:
        data = canonical.canonical_bytes(packet)
    except canonical.CanonicalJSONError as exc:
        raise _rejected("non_canonical_value", str(exc)) from exc
    if len(data) > MAX_PACKET_BYTES:
        raise PacketError("packet_too_large", f"canonical packet is {len(data)} bytes (cap {MAX_PACKET_BYTES})", http_status=422)
    return AnalystPacket(PACKET_VERSION, run_id, str(run.aoi_id), packet, data, canonical.sha256_hex(data))


# --- structure / grounding checks -------------------------------------------------------------------


def _check_run_structure(run: RunSource, included: list[EvidenceSource]) -> None:
    counts = {k: sum(e.kind == k for e in included) for k in RUN_KINDS}
    for kind in ("coverage_statistic", "coregistration_check"):  # written for every change run (all outcomes)
        if counts[kind] != 1:
            raise _rejected("evidence_structure_invalid", f"expected exactly one {kind}, found {counts[kind]}")
    if run.outcome == "completed":
        if counts["change_summary"] != 1:
            raise _rejected(
                "evidence_structure_invalid", f"completed run needs one change_summary, found {counts['change_summary']}"
            )
    elif counts["change_summary"] or counts["change_event"]:
        raise _rejected("evidence_structure_invalid", "a run without a comparison cannot carry change evidence")
    for ev in included:
        outcome = ev.facts.get("outcome")
        if outcome is not None and outcome != run.outcome:
            raise _rejected(
                "evidence_outcome_mismatch", "evidence outcome differs from the run outcome", evidence_id=ev.evidence_id
            )


def _measurement(ms: list[MeasurementSource], quantity: str, statistic: str) -> MeasurementSource | None:
    hits = [m for m in ms if m.quantity == quantity and m.statistic == statistic]
    if len(hits) > 1:
        raise _rejected("duplicate_quantity", f"{quantity}/{statistic} appears more than once", evidence_id=hits[0].evidence_id)
    return hits[0] if hits else None


def _events_total(included: list[EvidenceSource], ms_by_ev: dict[str, list[MeasurementSource]]) -> int:
    summary = next(e for e in included if e.kind == "change_summary")
    m = _measurement(ms_by_ev[summary.evidence_id], "change_event_count", "count")
    if m is None or m.status != "available" or m.value is None or not float(m.value).is_integer() or m.value < 0:
        raise _rejected("event_count_unavailable", "the change summary has no available change_event_count")
    return int(m.value)


def _event_rank_key(ev: EvidenceSource, ms: list[MeasurementSource]) -> tuple[int, float, int]:
    label = ev.facts.get("event_label")
    if not isinstance(label, int) or isinstance(label, bool):
        raise _rejected("event_label_invalid", "change_event without an integer event_label", evidence_id=ev.evidence_id)
    area = _measurement(ms, "event_area", "value")
    if area is None or area.status != "available" or area.value is None:
        return (1, 0.0, label)  # unavailable area sorts last, by label (C8A §3.4)
    return (0, -float(area.value), label)


# --- entries -----------------------------------------------------------------------------------------


def _entry(run: RunSource, ev: EvidenceSource, ms: list[MeasurementSource]) -> dict[str, Any]:
    facts = _allowed_facts(ev)
    period = index = None
    if ev.kind == "index_statistic":
        period, index = facts.get("period"), facts.get("index")
        if period not in ("a", "b", "delta") or index not in ("ndvi", "ndwi", "mndwi", "ndbi"):
            raise _rejected("index_statistic_invalid", "index_statistic without a valid period/index", evidence_id=ev.evidence_id)
    if ev.kind == "change_event":
        if facts.get("category") not in VOCABULARY["categories"]:
            raise _rejected("category_not_in_vocabulary", "event category outside C5 §6", evidence_id=ev.evidence_id)
        if ev.confidence_band not in EVENT_BANDS:
            raise _rejected(
                "confidence_band_invalid", "change_event band must be higher/moderate/lower", evidence_id=ev.evidence_id
            )
    elif ev.confidence_band != "n/a":
        raise _rejected(
            "confidence_band_invalid", "only change_event evidence carries a band (C5 §8)", evidence_id=ev.evidence_id
        )
    ids = {m.measurement_id for m in ms}
    return {
        "evidence_id": ev.evidence_id,
        "kind": ev.kind,
        "content_sha256": ev.content_sha256,
        "period": period,
        "index": index,
        "facts": facts,
        "measurements": [
            _measurement_entry(m, ids) for m in sorted(ms, key=lambda m: (m.quantity, m.statistic, m.measurement_id))
        ],
        "limitations": _evidence_limitations(ev),
        "confidence_band": ev.confidence_band,
    }


def _allowed_facts(ev: EvidenceSource) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in FACT_ALLOW_LIST[ev.kind]:
        if key not in ev.facts:
            continue
        value = ev.facts[key]
        if (ev.kind, key) in _INT_FACTS:
            if not isinstance(value, int) or isinstance(value, bool):
                raise _rejected("fact_type_invalid", f"fact {key} must be an integer", evidence_id=ev.evidence_id)
        elif (ev.kind, key) in _BOOL_FACTS:
            if not isinstance(value, bool):
                raise _rejected("fact_type_invalid", f"fact {key} must be a boolean", evidence_id=ev.evidence_id)
        else:
            _require_textual(value, f"{ev.evidence_id}.facts.{key}")
        out[key] = _copy_json(value)
    return out


def _require_textual(value: Any, path: str) -> None:
    """Allow-listed facts other than _INT_FACTS/_BOOL_FACTS hold strings (or lists/maps of strings) only."""
    if value is None or isinstance(value, str):
        return
    if isinstance(value, list):
        for i, v in enumerate(value):
            _require_textual(v, f"{path}[{i}]")
        return
    if isinstance(value, dict):
        for k, v in value.items():
            _require_textual(v, f"{path}.{k}")
        return
    raise _rejected("fact_type_invalid", f"non-textual value at {path} (numbers belong in measurements)")


def _measurement_entry(m: MeasurementSource, evidence_ms: set[str]) -> dict[str, Any]:
    value = m.value
    if m.status == "available":
        if value is None or m.unavailable_reason is not None:
            raise _rejected(
                "measurement_status_invalid", "available measurement without a value", measurement_id=m.measurement_id
            )
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise _rejected(
                "non_finite_measurement", "measurement value must be a finite number", measurement_id=m.measurement_id
            )
        value = float(value)
    elif m.status == "unavailable":
        if value is not None or not m.unavailable_reason:
            raise _rejected(
                "measurement_status_invalid",
                "unavailable measurement must be null with a reason",
                measurement_id=m.measurement_id,
            )
    else:
        raise _rejected("measurement_status_invalid", f"unknown status {m.status!r}", measurement_id=m.measurement_id)
    if m.denominator_measurement_id is not None and m.denominator_measurement_id not in evidence_ms:
        raise _rejected(
            "denominator_out_of_evidence", "denominator measurement outside its evidence", measurement_id=m.measurement_id
        )
    if m.n_samples is not None and (isinstance(m.n_samples, bool) or not isinstance(m.n_samples, int)):
        raise _rejected("measurement_status_invalid", "n_samples must be an integer", measurement_id=m.measurement_id)
    return {
        "measurement_id": m.measurement_id,
        "quantity": m.quantity,
        "statistic": m.statistic,
        "status": m.status,
        "value": value,
        "unit": m.unit,
        "unavailable_reason": m.unavailable_reason,
        "denominator_quantity": m.denominator_quantity,
        "denominator_measurement_id": m.denominator_measurement_id,
        "n_samples": m.n_samples,
    }


def _evidence_limitations(ev: EvidenceSource) -> list[dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for lim in ev.limitations:
        code, blocking = lim.get("code"), lim.get("blocking")
        if code not in LIMITATIONS:
            raise _rejected("unknown_limitation", f"limitation {code!r} is not registered", evidence_id=ev.evidence_id)
        if blocking is not LIMITATIONS[code].blocking:
            raise _rejected(
                "limitation_blocking_mismatch",
                f"limitation {code} blocking flag differs from the registry",
                evidence_id=ev.evidence_id,
            )
        out[str(code)] = {"code": code, "blocking": blocking}
    return [out[c] for c in sorted(out)]


def _combined_limitations(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every limitation on packet evidence, once, with the registry text and the evidence carrying it."""
    holders: dict[str, list[str]] = {}
    for e in entries:
        for lim in e["limitations"]:
            holders.setdefault(lim["code"], []).append(e["evidence_id"])
    return [
        {"code": c, "blocking": LIMITATIONS[c].blocking, "text": LIMITATIONS[c].text, "evidence_ids": sorted(holders[c])}
        for c in sorted(holders)
    ]


# --- text hygiene and helpers --------------------------------------------------------------------------


def check_text_hygiene(obj: Any, path: str = "$") -> None:
    """C8A §3.3: every string (keys included) ≤ 500 chars, no control characters, ``<``, ``>``, backticks,
    ``{{`` or ``}}``. Applied to the whole packet; no field is exempt."""
    if isinstance(obj, str):
        _check_string(obj, path)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                _check_string(k, f"{path}.<key>")
            check_text_hygiene(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            check_text_hygiene(v, f"{path}[{i}]")


def _check_string(s: str, path: str) -> None:
    if len(s) > MAX_STRING_CHARS:
        raise _rejected("text_hygiene", "string longer than 500 characters", path=path)
    if any(unicodedata.category(ch) == "Cc" for ch in s):
        raise _rejected("text_hygiene", "control character in packet string", path=path)
    for bad in _FORBIDDEN_SUBSTRINGS:
        if bad in s:
            raise _rejected("text_hygiene", f"forbidden sequence {bad!r} in packet string", path=path)


def _plain_str_map(m: Mapping[str, Any], path: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in m.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise _rejected("version_map_invalid", f"non-string entry in {path}")
        out[k] = v
    return out


def _copy_json(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {k: _copy_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_copy_json(v) for v in obj]
    return obj
