# ruff: noqa: E501  (frozen C8A sentences are kept on one line each so they can be compared with the contract verbatim)
"""Deterministic server renderer ``analyst.render.v2`` with precision ``analyst.precision.v1`` (C8A §5.3, §7).

Input: a :class:`~aether.analyst.validator.ValidationResult` that **passed** (``analyst.validator.v2``)
and the session packet it was validated against. Output: :class:`RenderedAssessment`, the only
human-readable form of an analyst answer.

Every sentence comes from a frozen template (C8A §5.3) or phrase table (C8A §7.5); every number comes
from a packet measurement formatted by the frozen precision rules (C8A §7.2). The renderer never
infers, computes, summarises or adds content, and it fails closed (:class:`RenderError`) on any state
without an explicit table entry instead of falling back to other wording.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from decimal import ROUND_HALF_EVEN, Decimal
from typing import Any, Final

from aether.analyst.packet import AnalystPacket
from aether.analyst.schema import AnalystAnswer, Claim
from aether.analyst.validator import CATALOGUE, ValidationResult
from aether.analyst.versions import VOCABULARY_VERSION
from aether.domain.errors import InvariantViolation
from aether.domain.registries import LIMITATIONS

# analyst.render.v2 (Stage 10, 2026-11-30): the §7.4 banner is provider-neutral. v1 named Gemini in the banner;
# it is superseded (its stored assessments stay valid and are served verbatim with their recorded version).
RENDERER_VERSION: Final = "analyst.render.v2"
PRECISION_VERSION: Final = "analyst.precision.v1"


class RenderError(InvariantViolation):
    """The renderer met a state the frozen tables do not cover (C8A §7.5 fail-closed rule)."""

    def __init__(self, message: str) -> None:
        super().__init__("render_unsupported_state", message)


# --- frozen phrase tables (C8A §5.3, §7.4, §7.5) ---------------------------------------------------------

BANNER: Final = (
    "AI interpretation of Aether's deterministic evidence. The AI analyst performed no measurements; "
    "every number is inserted by Aether from cited evidence, and this interpretation is not a new measurement."
)
CONFIDENCE_DISCLAIMER: Final = "Confidence bands are rule-based data-quality indicators, not calibrated probabilities."
THRESHOLDS_DISCLOSURE: Final = LIMITATIONS["thresholds_untuned"].text
TRUNCATION_NOTICE: Final = "The AI interpretation covers the {returned} largest of {total} change events; the remaining events were not sent to the model."
RUN_STATUS_COMPLETED: Final = "Run status: completed."
RUN_STATUS_NOT_COMPARED: Final = "Run status: no change comparison ({outcome})."
UNANSWERED_LINE: Final = "Not answered — {topic}: {reason}."

OUTCOME_TEXT: Final[Mapping[str, str]] = {
    "insufficient_observations": "too few usable observations in Period A or Period B",
    "insufficient_coverage": "too little of the AOI had valid observations in both periods",
    "coregistration_failed": "the co-registration check failed",
}
UNAVAILABLE_TEXT: Final[Mapping[str, str]] = {
    "insufficient_observations": "too few usable observations",
    "insufficient_coverage": "too little valid coverage",
    "insufficient_support": "too little of the region had a defined value",
    "coregistration_failed": "co-registration failed",
    "robust_reference_unavailable": "robust reference unavailable",
    "not_applicable": "not applicable",
}
SUPPORT_REASON_TEXT: Final[Mapping[str, str]] = {
    "insufficient_grid_support": "too little jointly valid area on the analysis grid",
    "insufficient_window": "the jointly valid window was too small",
}
STATISTIC_LABEL: Final[Mapping[str, str]] = {"mean": "Mean", "median": "Median", "p10": "Lower-decile", "p90": "Upper-decile"}
MODE_TEXT: Final[Mapping[str, str]] = {
    "robust": "the robust reference",
    "absolute_only": "absolute thresholds only (robust reference unavailable)",
}
BANDS: Final = frozenset({"higher", "moderate", "lower"})
PERIOD_LABEL: Final[Mapping[str, str]] = {"a": "A", "b": "B"}
TOPIC_TEXT: Final[Mapping[str, str]] = {
    "cause_of_change": "the cause of the change",
    "object_or_feature_identity": "the identity of objects or features",
    "activity_or_intent": "activities or intent",
    "land_cover_or_land_use": "land cover or land use",
    "events_not_in_packet": "change events not sent to the model",
    "scene_or_acquisition_details": "scene or acquisition details",
    "accuracy_or_calibration": "accuracy or calibration",
    "spatial_location_or_relationships": "locations or spatial relationships",
    "prediction_or_forecast": "predictions or forecasts",
    "other_out_of_scope": "other matters outside this assessment",
}
REASON_TEXT: Final[Mapping[str, str]] = {
    "requires_human_judgement": "requires human judgement",
    "out_of_scope": "outside the scope of Aether's evidence",
    "not_in_packet": "not in the evidence sent to the model",
    "events_truncated": "the event list was truncated",
    "blocked_by_limitation": "blocked by a limitation",
    "not_computed": "not computed by Aether",
    "resolution_insufficient": "the imagery resolution is insufficient",
    "no_analysis_run": "no analysis run",
    "analysis_pending": "the analysis is pending",
    "insufficient_observations": "too few usable observations",
    "insufficient_coverage": "too little valid coverage",
    "coregistration_failed": "co-registration failed",
}

# C8A §5.3 templates. Slots are {name}; everything outside the braces is frozen wording.
TEMPLATES: Final[Mapping[str, str]] = {
    "run_outcome.completed": "The change analysis completed.",
    "run_outcome.stopped": "The change analysis stopped: {outcome}.",
    "run_not_compared": "No change comparison was produced because {outcome}. No change events or change areas exist for this run.",
    "periods_compared": "Period A ({a_start} to {a_end}) was compared with Period B ({b_start} to {b_end}); Δ = B − A.",
    "observations_usable": "Usable observations: {a} in Period A and {b} in Period B.",
    "joint_coverage": "Both periods had valid observations over {pct} of the AOI grid area.",
    "coregistration_result.ok": "The co-registration check passed (residual shift {r} px, within the frozen, untuned gate).",
    "coregistration_result.failed": "The co-registration check failed (residual shift {r} px exceeded the frozen, untuned gate).",
    "coregistration_result.not_assessable": "Co-registration could not be assessed ({support_reason}); limitation coregistration_not_verified applies.",
    "coregistration_result.not_run": "Co-registration was not run for this analysis; no co-registration result exists.",
    "reference_mode": "Change significance used {mode}.",
    "change_event_count.zero": "No change events were retained above the frozen, untuned thresholds.",
    "change_event_count.one": "{n} change event was retained above the frozen, untuned thresholds.",
    "change_event_count.many": "{n} change events were retained above the frozen, untuned thresholds.",
    "change_extent_total": "Change events cover {area}, {pct} of the compared (jointly valid) area.",
    "change_extent_category": "{Category_change} events: {count}, covering {area} ({pct} of the compared area).",
    "largest_category": "Of the change categories, {category_change} covers the largest area ({area}).",
    "index_delta_statistic": "{Statistic} Δ{INDEX} (B − A) over the compared area: {value} index units (support {pct} of AOI grid pixels).",
    "index_period_statistic": "{Statistic} {INDEX} in Period {P}: {value} index units (support {pct} of the AOI index region).",
    "event_summary": "Event #{label}: {category_change}, {area}, {band} confidence band (rule-based data-quality indicator, not a probability).",
    "event_correlate": "Event #{label} is a {index_change}, consistent with {typical_correlate}.",
    "event_correlate.no_correlate": "Event #{label} is a significant index change outside the named categories; no typical correlate is assigned.",
    "event_index_change": "Within event #{label}, the median Δ{INDEX} was {value} index units.",
    "event_boundary": "Event #{label} touches the AOI boundary and may be truncated by it.",
}
EVENT_TYPE_ORDER: Final = ("event_summary", "event_correlate", "event_index_change", "event_boundary")
EVENT_INDEX_ORDER: Final = {"ndvi": 0, "mndwi": 1, "ndbi": 2}
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# --- output ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RenderedClaim:
    ordinal: int  # position in the model's claims array
    claim_type: str
    kind: str  # C7 §7, derived from the claim type (C8A §5.2)
    section: str
    template: str  # "<claim_type>@<RENDERER_VERSION>"
    rendered_text: str
    evidence_ids: tuple[str, ...]
    measurement_ids: tuple[str, ...]
    event_evidence_id: str | None


@dataclass(frozen=True)
class RenderedEvent:
    event_evidence_id: str
    event_label: int
    claims: tuple[RenderedClaim, ...]


@dataclass(frozen=True)
class RenderedLimitation:
    code: str
    blocking: bool
    text: str


@dataclass(frozen=True)
class RenderedUnanswered:
    topic: str
    reason_code: str
    text: str


@dataclass(frozen=True)
class RenderedAssessment:
    renderer_version: str
    precision_version: str
    packet_sha256: str
    banner: str
    run_status: str
    blocking_limitations: tuple[RenderedLimitation, ...]
    truncation_notice: str | None
    summary: tuple[RenderedClaim, ...]
    findings: tuple[RenderedClaim, ...]
    events: tuple[RenderedEvent, ...]
    limitations: tuple[RenderedLimitation, ...]
    unanswered: tuple[RenderedUnanswered, ...]
    disclaimers: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def canonical_bytes(self) -> bytes:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


# --- precision (C8A §7.2) ------------------------------------------------------------------------------------


def _dec(value: float) -> Decimal:
    return Decimal(repr(value))


def _q(d: Decimal, places: int) -> Decimal:
    return d.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_EVEN)


def _fixed(d: Decimal, places: int, *, signed: bool) -> str:
    q = _q(d, places)
    if q == 0:
        return f"{abs(q):,.{places}f}"  # R-7: zero (incl. negative zero) has no sign
    body = f"{abs(q):,.{places}f}"
    if q < 0:
        return "−" + body  # U+2212
    return ("+" + body) if signed else body


def fmt_area_ha(m2: float) -> str:
    ha = _dec(m2) / Decimal(10_000)
    if ha > 0 and _q(ha, 2) == 0:
        return "< 0.01 ha"
    return f"{_fixed(ha, 2, signed=False)} ha"


def fmt_pct(fraction: float) -> str:
    pct = _dec(fraction) * 100
    if pct > 0 and _q(pct, 1) == 0:
        return "< 0.1 %"
    return f"{_fixed(pct, 1, signed=False)} %"


def fmt_count(value: float) -> str:
    d = _dec(value)
    if d != d.to_integral_value():
        raise RenderError(f"count {value!r} is not an integer")
    return f"{int(d):,}"


def fmt_index(value: float, *, signed: bool) -> str:
    return _fixed(_dec(value), 3, signed=signed)


def fmt_px(value: float) -> str:
    return _fixed(_dec(value), 2, signed=False)


# --- packet access -------------------------------------------------------------------------------------------


class _Ctx:
    def __init__(self, packet: AnalystPacket) -> None:
        body = packet.packet
        self.body = body
        self.evidence: dict[str, Mapping[str, Any]] = {e["evidence_id"]: e for e in body["evidence"]}
        vocab = body["vocabulary"]
        if vocab.get("version") != VOCABULARY_VERSION:
            raise RenderError(f"packet vocabulary {vocab.get('version')!r} is not {VOCABULARY_VERSION}")
        self.categories: Mapping[str, Mapping[str, Any]] = vocab["categories"]
        self.outcome: str | None = body["run"]["outcome"]

    def entry(self, ev_id: str) -> Mapping[str, Any]:
        e = self.evidence.get(ev_id)
        if e is None:
            raise RenderError(f"evidence {ev_id} is not in the packet")
        return e

    def first(self, c: Claim, *, kind: str | None = None, quantities: Sequence[tuple[str, str]] = ()) -> Mapping[str, Any]:
        """The first cited evidence (citation order) of ``kind`` holding every quantity (deterministic)."""
        for ev_id in c.evidence_ids:
            e = self.entry(ev_id)
            if (kind is None or e["kind"] == kind) and all(_measurement(e, q, s) is not None for q, s in quantities):
                return e
        raise RenderError(f"{c.claim_type}: no cited evidence holds {list(quantities)} of kind {kind}")

    def category(self, name: str | None) -> Mapping[str, Any]:
        if name is None or name not in self.categories:
            raise RenderError(f"category {name!r} has no vocabulary entry")
        return self.categories[name]

    def outcome_text(self) -> str:
        outcome = self.outcome
        if outcome is None or outcome not in OUTCOME_TEXT:
            raise RenderError(f"outcome {outcome!r} has no outcome text")
        return OUTCOME_TEXT[outcome]


def _measurement(entry: Mapping[str, Any], quantity: str, statistic: str) -> Mapping[str, Any] | None:
    for m in entry["measurements"]:
        if m["quantity"] == quantity and m["statistic"] == statistic:
            return m  # type: ignore[no-any-return]
    return None


class _Slots:
    """Collects the measurement IDs a claim renders, and renders each value or its unavailability."""

    def __init__(self) -> None:
        self.measurement_ids: list[str] = []

    def value(self, entry: Mapping[str, Any], quantity: str, statistic: str, fmt: Any) -> str:
        m = _measurement(entry, quantity, statistic)
        if m is None:
            raise RenderError(f"measurement {quantity}/{statistic} missing on {entry['evidence_id']}")
        self.measurement_ids.append(str(m["measurement_id"]))
        if m["status"] == "unavailable":
            reason = m["unavailable_reason"]
            if reason not in UNAVAILABLE_TEXT:
                raise RenderError(f"unavailable reason {reason!r} has no text")
            return f"unavailable ({UNAVAILABLE_TEXT[reason]})"
        if m["status"] != "available" or m["value"] is None:
            raise RenderError(f"measurement {m['measurement_id']} has status {m['status']!r}")
        return str(fmt(m["value"]))


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _label(entry: Mapping[str, Any]) -> int:
    label = entry["facts"].get("event_label")
    if not isinstance(label, int) or isinstance(label, bool):
        raise RenderError(f"event {entry['evidence_id']} has no integer event_label")
    return label


def _fact_date(entry: Mapping[str, Any], key: str) -> tuple[str, str]:
    v = entry["facts"].get(key)
    if not (isinstance(v, list) and len(v) == 2 and all(isinstance(x, str) and _DATE.fullmatch(x) for x in v)):
        raise RenderError(f"{entry['evidence_id']}.facts.{key} is not an ISO date pair")
    return v[0], v[1]


# --- claim rendering --------------------------------------------------------------------------------------------


def _render_claim(c: Claim, ordinal: int, ctx: _Ctx) -> RenderedClaim:
    s = _Slots()
    t = c.claim_type
    text: str
    if t == "run_outcome":
        text = (
            TEMPLATES["run_outcome.completed"]
            if ctx.outcome == "completed"
            else TEMPLATES["run_outcome.stopped"].format(outcome=ctx.outcome_text())
        )
    elif t == "run_not_compared":
        text = TEMPLATES["run_not_compared"].format(outcome=ctx.outcome_text())
    elif t == "periods_compared":
        e = ctx.first(c, kind="coverage_statistic")
        (a0, a1), (b0, b1) = _fact_date(e, "period_a"), _fact_date(e, "period_b")
        text = TEMPLATES["periods_compared"].format(a_start=a0, a_end=a1, b_start=b0, b_end=b1)
    elif t == "observations_usable":
        e = ctx.first(c, quantities=(("observations_usable.a", "count"), ("observations_usable.b", "count")))
        text = TEMPLATES["observations_usable"].format(
            a=s.value(e, "observations_usable.a", "count", fmt_count), b=s.value(e, "observations_usable.b", "count", fmt_count)
        )
    elif t == "joint_coverage":
        e = ctx.first(c, quantities=(("joint_coverage", "fraction"),))
        text = TEMPLATES["joint_coverage"].format(pct=s.value(e, "joint_coverage", "fraction", fmt_pct))
    elif t == "coregistration_result":
        text = _coregistration(c, ctx, s)
    elif t == "reference_mode":
        mode = ctx.first(c, kind="change_summary")["facts"].get("mode")
        if mode not in MODE_TEXT:
            raise RenderError(f"reference mode {mode!r} has no text")
        text = TEMPLATES["reference_mode"].format(mode=MODE_TEXT[mode])
    elif t == "change_event_count":
        e = ctx.first(c, kind="change_summary")
        n = s.value(e, "change_event_count", "count", fmt_count)
        key = "zero" if n == "0" else "one" if n == "1" else "many"
        text = TEMPLATES[f"change_event_count.{key}"].format(n=n)
    elif t == "change_extent_total":
        e = ctx.first(c, kind="change_summary")
        text = TEMPLATES["change_extent_total"].format(
            area=s.value(e, "changed_area", "value", fmt_area_ha), pct=s.value(e, "changed_fraction", "fraction", fmt_pct)
        )
    elif t == "change_extent_category":
        e = ctx.first(c, kind="change_summary")
        cat = ctx.category(c.category)
        text = TEMPLATES["change_extent_category"].format(
            Category_change=_cap(cat["index_change"]),
            count=s.value(e, f"change_event_count.{c.category}", "count", fmt_count),
            area=s.value(e, f"changed_area.{c.category}", "value", fmt_area_ha),
            pct=s.value(e, f"changed_fraction.{c.category}", "fraction", fmt_pct),
        )
    elif t == "largest_category":
        e = ctx.first(c, kind="change_summary")
        cat = ctx.category(c.category)
        text = TEMPLATES["largest_category"].format(
            category_change=cat["index_change"], area=s.value(e, f"changed_area.{c.category}", "value", fmt_area_ha)
        )
    elif t in ("index_delta_statistic", "index_period_statistic"):
        text = _index_statistic(c, ctx, s)
    else:
        text = _event_claim(c, ctx, s)
    return RenderedClaim(
        ordinal=ordinal,
        claim_type=t,
        kind=CATALOGUE[t].kind,
        section=c.section,
        template=f"{t}@{RENDERER_VERSION}",
        rendered_text=text,
        evidence_ids=tuple(c.evidence_ids),
        measurement_ids=tuple(s.measurement_ids),
        event_evidence_id=c.event_evidence_id,
    )


def _coregistration(c: Claim, ctx: _Ctx, s: _Slots) -> str:
    e = ctx.first(c, kind="coregistration_check")
    status = e["facts"].get("status")
    if status in ("ok", "failed"):
        return TEMPLATES[f"coregistration_result.{status}"].format(r=s.value(e, "coreg_residual", "value", fmt_px))
    if status == "not_assessable":
        reason = e["facts"].get("support_reason")
        if reason not in SUPPORT_REASON_TEXT:
            raise RenderError(f"support reason {reason!r} has no text")
        return TEMPLATES["coregistration_result.not_assessable"].format(support_reason=SUPPORT_REASON_TEXT[reason])
    if status == "not_run":
        return TEMPLATES["coregistration_result.not_run"]
    raise RenderError(f"co-registration status {status!r} has no template")


def _index_statistic(c: Claim, ctx: _Ctx, s: _Slots) -> str:
    if c.index is None or c.statistic not in STATISTIC_LABEL:
        raise RenderError(f"{c.claim_type} without a known index/statistic")
    stat = c.statistic
    label = STATISTIC_LABEL[stat]
    if c.claim_type == "index_delta_statistic":
        e = next(
            (ctx.entry(x) for x in c.evidence_ids if ctx.entry(x)["period"] == "delta" and ctx.entry(x)["index"] == c.index), None
        )
        if e is None:
            raise RenderError("index_delta_statistic without its delta statistic")
        return TEMPLATES["index_delta_statistic"].format(
            Statistic=label,
            INDEX=c.index.upper(),
            value=s.value(e, f"index_delta.{c.index}", stat, lambda v: fmt_index(v, signed=True)),
            pct=s.value(e, f"index_delta_support.{c.index}", "fraction", fmt_pct),
        )
    if c.period not in PERIOD_LABEL:
        raise RenderError(f"period {c.period!r} has no label")
    e = next(
        (ctx.entry(x) for x in c.evidence_ids if ctx.entry(x)["period"] == c.period and ctx.entry(x)["index"] == c.index), None
    )
    if e is None:
        raise RenderError("index_period_statistic without its period statistic")
    return TEMPLATES["index_period_statistic"].format(
        Statistic=label,
        INDEX=c.index.upper(),
        P=PERIOD_LABEL[c.period],
        value=s.value(e, f"index.{c.index}", stat, lambda v: fmt_index(v, signed=False)),
        pct=s.value(e, f"index_support.{c.index}", "fraction", fmt_pct),
    )


def _event_claim(c: Claim, ctx: _Ctx, s: _Slots) -> str:
    if c.claim_type not in EVENT_TYPE_ORDER or c.event_evidence_id is None:
        raise RenderError(f"claim type {c.claim_type!r} has no template")
    e = ctx.entry(c.event_evidence_id)
    if e["kind"] != "change_event":
        raise RenderError(f"{c.event_evidence_id} is not a change_event")
    label = _label(e)
    cat = ctx.category(e["facts"].get("category"))
    if c.claim_type == "event_summary":
        band = e["confidence_band"]
        if band not in BANDS:
            raise RenderError(f"confidence band {band!r} has no text")
        return TEMPLATES["event_summary"].format(
            label=label, category_change=cat["index_change"], area=s.value(e, "event_area", "value", fmt_area_ha), band=band
        )
    if c.claim_type == "event_correlate":
        if cat["typical_correlate"] is None:
            return TEMPLATES["event_correlate.no_correlate"].format(label=label)
        return TEMPLATES["event_correlate"].format(
            label=label, index_change=cat["index_change"], typical_correlate=cat["typical_correlate"]
        )
    if c.claim_type == "event_index_change":
        if c.index not in EVENT_INDEX_ORDER:
            raise RenderError(f"event index {c.index!r} has no median delta")
        return TEMPLATES["event_index_change"].format(
            label=label,
            INDEX=c.index.upper(),
            value=s.value(e, f"event_median_delta.{c.index}", "median", lambda v: fmt_index(v, signed=True)),
        )
    if e["facts"].get("touches_aoi_boundary") is not True:
        raise RenderError(f"event {label} does not touch the AOI boundary")
    return TEMPLATES["event_boundary"].format(label=label)


# --- assessment ----------------------------------------------------------------------------------------------------


def render(packet: AnalystPacket, result: ValidationResult) -> RenderedAssessment:
    """Render a passed ``analyst.validator.v2`` result. Raises :class:`RenderError` for anything else."""
    answer: AnalystAnswer | None = result.answer
    if not result.passed or answer is None:
        raise RenderError("only a validated answer can be rendered")
    if answer.packet_sha256 != packet.packet_sha256:
        raise RenderError("answer was validated against another packet")
    ctx = _Ctx(packet)
    claims = [_render_claim(c, i, ctx) for i, c in enumerate(answer.claims)]

    selection = ctx.body["events"]
    order = {ev_id: n for n, ev_id in enumerate(selection["evidence_ids"])}
    events: list[RenderedEvent] = []
    for ev_id in selection["evidence_ids"]:
        mine = [rc for rc, c in zip(claims, answer.claims, strict=True) if c.section == "event" and c.event_evidence_id == ev_id]
        if not mine:
            continue
        mine.sort(
            key=lambda rc: (EVENT_TYPE_ORDER.index(rc.claim_type), _event_index_rank(answer.claims[rc.ordinal]), rc.ordinal)
        )
        events.append(RenderedEvent(ev_id, _label(ctx.entry(ev_id)), tuple(mine)))
    stray = [rc for rc, c in zip(claims, answer.claims, strict=True) if c.section == "event" and c.event_evidence_id not in order]
    if stray:
        raise RenderError("event claims reference events outside the packet selection")

    limitations = sorted(
        (
            RenderedLimitation(lim["code"], bool(lim["blocking"]), _limitation_text(lim["code"]))
            for lim in ctx.body["limitations"]
        ),
        key=lambda x: (not x.blocking, x.code),
    )
    sel = selection["selection"]
    truncation = (
        TRUNCATION_NOTICE.format(returned=fmt_count(sel["events_returned"]), total=fmt_count(sel["events_total"]))
        if sel["events_truncated"]
        else None
    )
    return RenderedAssessment(
        renderer_version=RENDERER_VERSION,
        precision_version=PRECISION_VERSION,
        packet_sha256=packet.packet_sha256,
        banner=BANNER,
        run_status=RUN_STATUS_COMPLETED
        if ctx.outcome == "completed"
        else RUN_STATUS_NOT_COMPARED.format(outcome=ctx.outcome_text()),
        blocking_limitations=tuple(x for x in limitations if x.blocking),
        truncation_notice=truncation,
        summary=tuple(rc for rc in claims if rc.section == "summary"),
        findings=tuple(rc for rc in claims if rc.section == "finding"),
        events=tuple(events),
        limitations=tuple(limitations),
        unanswered=tuple(_unanswered(u.topic, u.reason_code) for u in answer.unanswered),
        disclaimers=(CONFIDENCE_DISCLAIMER, THRESHOLDS_DISCLOSURE),
    )


def _event_index_rank(c: Claim) -> int:
    return EVENT_INDEX_ORDER.get(c.index, -1) if c.index is not None else -1


def _limitation_text(code: str) -> str:
    if code not in LIMITATIONS:
        raise RenderError(f"limitation {code!r} is not registered")
    return LIMITATIONS[code].text


def _unanswered(topic: str, reason: str) -> RenderedUnanswered:
    if topic not in TOPIC_TEXT or reason not in REASON_TEXT:
        raise RenderError(f"unanswered {topic!r}/{reason!r} has no text")
    return RenderedUnanswered(topic, reason, UNANSWERED_LINE.format(topic=TOPIC_TEXT[topic], reason=REASON_TEXT[reason]))
