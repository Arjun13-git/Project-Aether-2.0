# ruff: noqa: E501  (frozen C8A sentences are kept on one line each so they can be compared with the contract verbatim)
"""Phase 3 Stage 4: deterministic renderer ``analyst.render.v2`` / ``analyst.precision.v1`` (C8A §5.3, §7)."""

from __future__ import annotations

import copy
import json
import os
import re
import string
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from aether.analyst import render as r
from aether.analyst.packet import AnalystPacket, build_packet
from aether.analyst.validator import ValidationResult, validate
from tests.analyst_packet_fixtures import ev_id
from tests.analyst_validator_fixtures import COREG, COV, SUM, VALID_PACKETS, _world, claim, idx, packet, valid_answer

API_ROOT = Path(__file__).resolve().parents[2]


def validated(p: AnalystPacket, answer: dict[str, Any]) -> ValidationResult:
    res = validate(p, json.dumps(answer), "stop")
    assert res.passed, res.to_dict()
    return res


def rendered(name: str, answer: dict[str, Any] | None = None) -> r.RenderedAssessment:
    p = packet(name)
    return r.render(p, validated(p, answer or valid_answer(name)))


def texts(a: r.RenderedAssessment) -> list[str]:
    return [c.rendered_text for c in (*a.summary, *a.findings, *(c for e in a.events for c in e.claims))]


def by_type(a: r.RenderedAssessment, claim_type: str) -> list[str]:
    return [
        c.rendered_text for c in (*a.summary, *a.findings, *(c for e in a.events for c in e.claims)) if c.claim_type == claim_type
    ]


def coreg_packet(status: str, outcome: str, support_reason: str = "none") -> AnalystPacket:
    w = _world(outcome=outcome, coreg_status=status)
    w.replace_facts(ev_id("coreg"), support_reason=support_reason)
    return build_packet(*w.args())


def minimal(p: AnalystPacket, extra: list[dict[str, Any]]) -> dict[str, Any]:
    completed = p.packet["run"]["outcome"] == "completed"
    summary = [claim("run_outcome", "summary", [COV])] + ([] if completed else [claim("run_not_compared", "summary", [COV])])
    blocking = sorted(lim["code"] for lim in p.packet["limitations"] if lim["blocking"])
    return {
        "contract": "analyst.v2",
        "packet_sha256": p.packet_sha256,
        "claims": summary + extra,
        "caveat_codes": blocking,
        "unanswered": [],
    }


# --- normal completed run --------------------------------------------------------------------------------------


def test_completed_run_renders_the_frozen_templates_exactly():
    a = rendered("completed")
    assert a.renderer_version == "analyst.render.v2" and a.precision_version == "analyst.precision.v1"
    assert a.banner == r.BANNER and a.run_status == "Run status: completed."
    assert a.truncation_notice is None and a.blocking_limitations == ()
    assert by_type(a, "run_outcome") == ["The change analysis completed."]
    assert by_type(a, "change_event_count") == ["3 change events were retained above the frozen, untuned thresholds."]
    assert by_type(a, "largest_category") == [
        "Of the change categories, significant NDVI decrease covers the largest area (5.00 ha)."
    ]
    assert by_type(a, "reference_mode") == ["Change significance used the robust reference."]
    assert by_type(a, "change_extent_total") == ["Change events cover 3.00 ha, 0.2 % of the compared (jointly valid) area."]
    assert by_type(a, "change_extent_category") == [
        "Significant NDVI decrease events: 1, covering 5.00 ha (0.1 % of the compared area)."
    ]
    assert by_type(a, "index_delta_statistic") == [
        "Median ΔNDVI (B − A) over the compared area: −0.031 index units (support 95.0 % of AOI grid pixels)."
    ]
    assert by_type(a, "periods_compared") == [
        "Period A (2023-06-01 to 2023-07-15) was compared with Period B (2024-06-01 to 2024-07-15); Δ = B − A."
    ]
    assert by_type(a, "observations_usable") == ["Usable observations: 5 in Period A and 5 in Period B."]
    assert by_type(a, "joint_coverage") == ["Both periods had valid observations over 97.0 % of the AOI grid area."]
    assert by_type(a, "coregistration_result") == [
        "The co-registration check passed (residual shift 0.12 px, within the frozen, untuned gate)."
    ]
    assert by_type(a, "index_period_statistic") == [
        "Median NDVI in Period A: 0.410 index units (support 95.0 % of the AOI index region)."
    ]
    assert a.disclaimers == (
        "Confidence bands are rule-based data-quality indicators, not calibrated probabilities.",
        "Change thresholds are untuned engineering defaults, not calibrated values.",
    )
    assert [u.text for u in a.unanswered] == ["Not answered — the cause of the change: requires human judgement."]


def test_event_claims_render_from_the_event_and_vocabulary():
    a = rendered("completed")
    ev = a.events[0]
    assert ev.event_label == 3
    assert [c.rendered_text for c in ev.claims] == [
        "Event #3: significant MNDWI decrease, 0.30 ha, moderate confidence band (rule-based data-quality indicator, not a probability).",
        "Event #3 is a significant MNDWI decrease, consistent with a decrease in open water.",
        "Within event #3, the median ΔNDVI was −0.120 index units.",
    ]


def test_other_significant_has_no_correlate_and_boundary_event_renders():
    p = packet("completed")
    events = {e["facts"]["event_label"]: e for e in p.packet["evidence"] if e["kind"] == "change_event"}
    e1 = events[1]["evidence_id"]  # label 1 touches the AOI boundary
    ans = minimal(
        p,
        [
            claim("event_boundary", "event", [e1], event_evidence_id=e1),
            claim("event_correlate", "event", [e1], event_evidence_id=e1, category="veg_gain"),
        ],
    )
    out = r.render(p, validated(p, ans))
    assert [c.rendered_text for c in out.events[0].claims] == [
        "Event #1 is a significant NDVI increase, consistent with vegetation gain.",
        "Event #1 touches the AOI boundary and may be truncated by it.",
    ]
    w = _world(n_events=6)
    other = next(e for e in w.run_evidence if e.kind == "change_event" and e.facts["category"] == "other_significant")
    p2 = build_packet(*w.args())
    oid = other.evidence_id
    out2 = r.render(
        p2,
        validated(
            p2, minimal(p2, [claim("event_correlate", "event", [oid], event_evidence_id=oid, category="other_significant")])
        ),
    )
    label = other.facts["event_label"]
    assert out2.events[0].claims[0].rendered_text == (
        f"Event #{label} is a significant index change outside the named categories; no typical correlate is assigned."
    )


def test_singular_and_zero_event_counts():
    for n, expected in ((1, "1 change event was retained above the frozen, untuned thresholds."),
                        (0, "No change events were retained above the frozen, untuned thresholds."),
                        (2, "2 change events were retained above the frozen, untuned thresholds.")):  # fmt: skip
        p = build_packet(*_world(n_events=n).args())
        out = r.render(p, validated(p, minimal(p, [claim("change_event_count", "summary", [SUM])])))
        assert by_type(out, "change_event_count") == [expected]


# --- truncated / no comparison / blocking / unavailable ---------------------------------------------------------


def test_truncated_run_renders_the_fixed_notice():
    a = rendered("truncated")
    assert (
        a.truncation_notice
        == "The AI interpretation covers the 20 largest of 25 change events; the remaining events were not sent to the model."
    )
    assert "Not answered — change events not sent to the model: the event list was truncated." in [u.text for u in a.unanswered]
    assert rendered("cap").truncation_notice is None


def test_run_without_comparison():
    a = rendered("inscov")
    assert a.run_status == "Run status: no change comparison (too little of the AOI had valid observations in both periods)."
    assert by_type(a, "run_outcome") == [
        "The change analysis stopped: too little of the AOI had valid observations in both periods."
    ]
    assert by_type(a, "run_not_compared") == [
        "No change comparison was produced because too little of the AOI had valid observations in both periods. "
        "No change events or change areas exist for this run."
    ]
    assert a.events == () and a.truncation_notice is None


@pytest.mark.parametrize(
    ("outcome", "text"),
    [
        ("insufficient_observations", "too few usable observations in Period A or Period B"),
        ("insufficient_coverage", "too little of the AOI had valid observations in both periods"),
        ("coregistration_failed", "the co-registration check failed"),
    ],
)
def test_outcome_texts(outcome, text):
    p = coreg_packet("failed" if outcome == "coregistration_failed" else "not_run", outcome)
    out = r.render(p, validated(p, minimal(p, [])))
    assert out.run_status == f"Run status: no change comparison ({text})."
    assert by_type(out, "run_outcome") == [f"The change analysis stopped: {text}."]


def test_blocking_limitations_lead_and_bands_are_copied():
    a = rendered("notver")
    assert [(x.code, x.text) for x in a.blocking_limitations] == [
        ("coregistration_not_verified", "Co-registration could not be verified.")
    ]
    assert a.limitations[0].code == "coregistration_not_verified" and a.limitations[0].blocking
    assert [x.blocking for x in a.limitations] == sorted((x.blocking for x in a.limitations), reverse=True)
    assert all("lower confidence band" in c.rendered_text for e in a.events for c in e.claims if c.claim_type == "event_summary")


def test_unavailable_values_render_with_their_reason_never_zero():
    a = rendered("inscov")
    assert by_type(a, "joint_coverage") == [
        "Both periods had valid observations over unavailable (not applicable) of the AOI grid area."
    ]
    p = packet("completed")
    out = r.render(p, validated(p, minimal(p, [claim("change_extent_category", "finding", [SUM], category="veg_gain")])))
    assert by_type(out, "change_extent_category") == [
        "Significant NDVI increase events: 1, covering unavailable (too little of the region had a defined value) (0.1 % of the compared area)."
    ]


# --- co-registration states --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "outcome", "reason", "expected"),
    [
        ("ok", "completed", "none", "The co-registration check passed (residual shift 0.12 px, within the frozen, untuned gate)."),
        ("failed", "coregistration_failed", "none", "The co-registration check failed (residual shift 0.12 px exceeded the frozen, untuned gate)."),
        ("not_assessable", "completed", "insufficient_window",
         "Co-registration could not be assessed (the jointly valid window was too small); limitation coregistration_not_verified applies."),
        ("not_assessable", "completed", "insufficient_grid_support",
         "Co-registration could not be assessed (too little jointly valid area on the analysis grid); limitation coregistration_not_verified applies."),
        ("not_run", "insufficient_observations", "none", "Co-registration was not run for this analysis; no co-registration result exists."),
    ],
)  # fmt: skip
def test_coregistration_states(status, outcome, reason, expected):
    p = coreg_packet(status, outcome, reason)
    out = r.render(p, validated(p, minimal(p, [claim("coregistration_result", "finding", [COREG])])))
    (rc,) = [c for c in out.findings if c.claim_type == "coregistration_result"]
    assert rc.rendered_text == expected
    residual = next(
        m["measurement_id"]
        for e in p.packet["evidence"]
        if e["kind"] == "coregistration_check"
        for m in e["measurements"]
        if m["quantity"] == "coreg_residual"
    )
    assert rc.measurement_ids == ((residual,) if status in ("ok", "failed") else ())


def test_not_run_renders_no_slot_values():
    p = coreg_packet("not_run", "insufficient_observations")
    out = r.render(p, validated(p, minimal(p, [claim("coregistration_result", "finding", [COREG])])))
    text = out.findings[0].rendered_text
    assert text == r.TEMPLATES["coregistration_result.not_run"] and not re.search(r"\d", text)


# --- precision (C8A §7.2) ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("m2", "out"),
    [(0.0, "0.00 ha"), (12_345_678.0, "1,234.57 ha"), (49.0, "< 0.01 ha"), (50.0, "< 0.01 ha"), (51.0, "0.01 ha"), (150.0, "0.02 ha"), (250.0, "0.02 ha"), (12_300.0, "1.23 ha")],
)  # fmt: skip
def test_area_hectares_half_even(m2, out):
    assert r.fmt_area_ha(m2) == out


@pytest.mark.parametrize(
    ("f", "out"),
    [(0.0, "0.0 %"), (0.0004, "< 0.1 %"), (0.0005, "< 0.1 %"), (0.00051, "0.1 %"), (0.97, "97.0 %"), (1.0, "100.0 %"), (0.0125, "1.2 %"), (0.0135, "1.4 %")],
)  # fmt: skip
def test_percent_one_decimal_space_percent(f, out):
    assert r.fmt_pct(f) == out


@pytest.mark.parametrize(
    ("v", "signed", "out"),
    [(-0.031, True, "−0.031"), (0.031, True, "+0.031"), (0.0, True, "0.000"), (-0.0, True, "0.000"), (-0.0004, True, "0.000"),
     (0.0004, True, "0.000"), (0.0005, True, "0.000"), (0.0015, True, "+0.002"), (0.41, False, "0.410"), (-0.2, False, "−0.200"), (-0.0, False, "0.000")],
)  # fmt: skip
def test_index_values_and_signed_zero(v, signed, out):
    assert r.fmt_index(v, signed=signed) == out


def test_counts_and_pixels():
    assert r.fmt_count(5.0) == "5" and r.fmt_count(12345.0) == "12,345"
    assert r.fmt_px(0.125) == "0.12" and r.fmt_px(0.135) == "0.14"
    with pytest.raises(r.RenderError):
        r.fmt_count(2.5)


# --- ordering, measurement IDs, determinism ----------------------------------------------------------------------


def test_sections_keep_model_order_and_events_follow_the_packet_selection():
    p = packet("completed")
    ans = valid_answer("completed")
    reordered = copy.deepcopy(ans)
    finding_idx = [i for i, c in enumerate(ans["claims"]) if c["section"] == "finding"]
    findings = [reordered["claims"][i] for i in finding_idx][::-1]
    for i, c in zip(finding_idx, findings, strict=True):
        reordered["claims"][i] = c
    event_claims = [c for c in reordered["claims"] if c["section"] == "event"][::-1]
    reordered["claims"] = [c for c in reordered["claims"] if c["section"] != "event"] + event_claims
    out = r.render(p, validated(p, reordered))
    assert [c.claim_type for c in out.findings] == [c["claim_type"] for c in findings]
    assert [e.event_evidence_id for e in out.events] == [
        x for x in p.packet["events"]["evidence_ids"] if x in {c["event_evidence_id"] for c in event_claims}
    ]
    for e in out.events:
        assert [c.claim_type for c in e.claims] == sorted((c.claim_type for c in e.claims), key=r.EVENT_TYPE_ORDER.index)


def test_measurement_ids_belong_to_cited_evidence():
    for name in VALID_PACKETS:
        p = packet(name)
        a = rendered(name)
        owner = {m["measurement_id"]: e["evidence_id"] for e in p.packet["evidence"] for m in e["measurements"]}
        for c in (*a.summary, *a.findings, *(c for e in a.events for c in e.claims)):
            assert all(owner[m] in c.evidence_ids for m in c.measurement_ids), c
            assert c.template == f"{c.claim_type}@analyst.render.v2"


@pytest.mark.parametrize("name", VALID_PACKETS)
def test_rendering_is_byte_identical(name):
    assert rendered(name).canonical_bytes() == rendered(name).canonical_bytes()


def test_rendering_is_identical_across_processes():
    code = "from tests.unit.test_analyst_render import rendered; import sys; sys.stdout.write(rendered('truncated').canonical_bytes().decode())"
    env = {**os.environ, "PYTHONHASHSEED": "31337", "PYTHONPATH": str(API_ROOT)}
    out = subprocess.run([sys.executable, "-c", code], cwd=API_ROOT, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.encode() == rendered("truncated").canonical_bytes()


# --- no manufactured text --------------------------------------------------------------------------------------------


def _template_regex(template: str) -> re.Pattern[str]:
    parts = []
    for literal, field, _, _ in string.Formatter().parse(template):
        parts.append(re.escape(literal))
        if field is not None:
            parts.append(r"(.+?)")
    return re.compile("^" + "".join(parts) + "$")


def test_every_rendered_claim_matches_a_frozen_template():
    patterns = [_template_regex(t) for t in r.TEMPLATES.values()]
    for name in VALID_PACKETS:
        for text in texts(rendered(name)):
            assert any(p.fullmatch(text) for p in patterns), text


def test_unvalidated_or_mismatched_input_is_refused():
    p = packet("completed")
    bad = validate(p, json.dumps({**valid_answer("completed"), "contract": "analyst.v1"}), "stop")
    with pytest.raises(r.RenderError):
        r.render(p, bad)
    with pytest.raises(r.RenderError):
        r.render(packet("truncated"), validated(p, valid_answer("completed")))


def _mutated_packet(p: AnalystPacket, fn) -> AnalystPacket:
    body = copy.deepcopy(p.packet)
    fn(body)
    return replace(p, packet=body)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b: next(e for e in b["evidence"] if e["kind"] == "coregistration_check")["facts"].update(status="unknown_state"),
        lambda b: next(e for e in b["evidence"] if e["kind"] == "change_summary")["facts"].update(mode="heuristic"),
        lambda b: next(e for e in b["evidence"] if e["kind"] == "coverage_statistic")["facts"].pop("period_a"),
        lambda b: next(e for e in b["evidence"] if e["kind"] == "change_event")["facts"].pop("event_label"),
        lambda b: next(e for e in b["evidence"] if e["kind"] == "change_event").update(confidence_band="0.9"),
        lambda b: b["vocabulary"].update(version="analyst.vocab.v0"),
        lambda b: b["limitations"].append({"code": "looks_fine", "blocking": False, "text": "x", "evidence_ids": []}),
        lambda b: next(
            m
            for e in b["evidence"]
            if e["kind"] == "coverage_statistic"
            for m in e["measurements"]
            if m["quantity"] == "joint_coverage"
        ).update(status="unavailable", value=None, unavailable_reason="cloudy"),
    ],
)
def test_unknown_states_and_absent_fields_fail_closed(mutate):
    p = packet("completed")
    res = validated(p, valid_answer("completed"))
    with pytest.raises(r.RenderError):
        r.render(_mutated_packet(p, mutate), res)


def test_unknown_support_reason_and_outcome_fail_closed():
    p = coreg_packet("not_assessable", "completed", "none")  # not assessable needs a support reason with text
    with pytest.raises(r.RenderError):
        r.render(p, validated(p, minimal(p, [claim("coregistration_result", "finding", [COREG])])))
    p2 = packet("inscov")
    res = validated(p2, valid_answer("inscov"))
    with pytest.raises(r.RenderError):
        r.render(_mutated_packet(p2, lambda b: b["run"].update(outcome="cancelled_halfway")), res)


def test_unknown_unanswered_entries_fail_closed():
    with pytest.raises(r.RenderError):
        r._unanswered("military_site", "out_of_scope")
    with pytest.raises(r.RenderError):
        r._unanswered("cause_of_change", "drought")


# --- frozen wording: phrase tables match C8A and pass the lexical rules -------------------------------------------

NUMBER_WORDS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
    "hundred",
    "thousand",
    "million",
    "billion",
    "half",
    "quarter",
    "double",
    "twice",
    "triple",
    "dozen",
    "percent",
]
DENY = [
    "building",
    "vehicle",
    "aircraft",
    "military",
    "troops",
    "target",
    "threat",
    "buildup",
    "calibrated",
    "probability",
    "accuracy",
    "construction",
    "demolition",
    "deforestation",
    "logging",
    "clearing",
    "mining",
    "excavation",
    "burn",
    "flood",
    "drought",
    "farming",
    "harvest",
    "development",
    "intentional",
    "operator",
    "owner",
    "installation",
    "facility",
    "deployment",
    "attack",
    "damage",
    "destroyed",
]
# Frozen C8A strings that contain a deny-listed word only to negate or refuse it (see the Stage 4 report).
NEGATION_EXEMPT = {
    r.TEMPLATES["event_summary"]: {"probability"},
    r.CONFIDENCE_DISCLAIMER: {"calibrated", "probability"},
    r.THRESHOLDS_DISCLOSURE: {"calibrated"},
    r.TOPIC_TEXT["accuracy_or_calibration"]: {"accuracy"},
}


def frozen_strings() -> list[str]:
    tables = [
        r.OUTCOME_TEXT,
        r.UNAVAILABLE_TEXT,
        r.SUPPORT_REASON_TEXT,
        r.STATISTIC_LABEL,
        r.MODE_TEXT,
        r.TOPIC_TEXT,
        r.REASON_TEXT,
        r.PERIOD_LABEL,
    ]
    return [*r.TEMPLATES.values(), *(v for t in tables for v in t.values()), r.BANNER, r.CONFIDENCE_DISCLAIMER, r.THRESHOLDS_DISCLOSURE,
            r.TRUNCATION_NOTICE, r.RUN_STATUS_COMPLETED, r.RUN_STATUS_NOT_COMPARED, r.UNANSWERED_LINE]  # fmt: skip


def outside_slots(s: str) -> str:
    return "".join(lit for lit, *_ in string.Formatter().parse(s))


def test_frozen_strings_have_no_digits_or_number_words_outside_slots():
    for s in frozen_strings():
        lit = outside_slots(s)
        assert not re.search(r"\d", lit), s
        words = set(re.findall(r"[a-z]+", lit.lower()))
        assert not words & set(NUMBER_WORDS), (s, words & set(NUMBER_WORDS))


def test_frozen_strings_pass_the_deny_list_except_frozen_negations():
    for s in frozen_strings():
        hits = {w for w in DENY if re.search(rf"\b{w}\b", outside_slots(s).lower())}
        assert hits <= NEGATION_EXEMPT.get(s, set()), (s, hits)


def test_phrase_tables_equal_the_frozen_contract():
    assert r.OUTCOME_TEXT == {
        "insufficient_observations": "too few usable observations in Period A or Period B",
        "insufficient_coverage": "too little of the AOI had valid observations in both periods",
        "coregistration_failed": "the co-registration check failed",
    }
    assert r.STATISTIC_LABEL == {"mean": "Mean", "median": "Median", "p10": "Lower-decile", "p90": "Upper-decile"}
    assert set(r.TOPIC_TEXT) == set(__import__("aether.analyst.schema", fromlist=["TOPICS"]).TOPICS)
    assert set(r.REASON_TEXT) == set(__import__("aether.analyst.schema", fromlist=["REASON_CODES"]).REASON_CODES)
    from aether.domain.registries import UNAVAILABLE_REASONS

    assert set(r.UNAVAILABLE_TEXT) == set(UNAVAILABLE_REASONS)


def test_every_claim_type_has_a_template():
    from aether.analyst.schema import CLAIM_TYPES

    keys = {k.split(".")[0] for k in r.TEMPLATES}
    assert keys == set(CLAIM_TYPES)


def test_no_codes_ids_or_non_table_quantities_leak_into_text():
    a = rendered("completed")
    joined = " ".join(texts(a))
    for absent in ("pcc", "coreg_pcc_error", "strength", "nir", "None", "null", "{", "}", "ev_", "ms_", "_"):
        assert absent not in joined, absent
    assert idx("ndvi", "a") not in joined


# --- Stage 10: provider-neutral banner (analyst.render.v2) --------------------------------------------------------


def test_banner_is_the_frozen_provider_neutral_v2_text():
    assert r.RENDERER_VERSION == "analyst.render.v2"
    assert r.BANNER == (
        "AI interpretation of Aether's deterministic evidence. The AI analyst performed no measurements; "
        "every number is inserted by Aether from cited evidence, and this interpretation is not a new measurement."
    )


def test_no_frozen_renderer_string_names_a_provider_or_vendor():
    vendors = ("gemini", "google", "openai", "anthropic", "claude", "gpt", "fake", "provider")
    for s in frozen_strings():
        words = set(re.findall(r"[a-z]+", outside_slots(s).lower()))
        assert not words & set(vendors), (s, words & set(vendors))


def test_rendered_output_is_identical_for_every_provider_identity():
    # The renderer takes no provider input: the same validated answer renders the same bytes whoever produced it.
    import inspect

    assert not {"provider", "provider_tier", "model_id"} & set(inspect.signature(r.render).parameters)
    assert rendered("completed").canonical_bytes() == rendered("completed").canonical_bytes()
