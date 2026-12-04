# ruff: noqa: E501  (fixture catalogue: one row per adversarial case, kept on one line for review)
"""Adversarial and valid model outputs for ``analyst.validator.v2`` (evaluation protocol §3, A1–A24).

Packets are built by the real Stage 2 builder from the synthetic worlds of tests/analyst_packet_fixtures.py,
extended here with the per-category change-summary and index-support measurements that Phase 2 persists
(names checked against a real change run). Every fixture records its expected validator codes, failure
class and the provider-call count the evaluation protocol prescribes for E3 (1 when any integrity code is
present, 2 for repairable-only failures).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from typing import Any

from aether.analyst.packet import AnalystPacket, build_packet
from aether.analyst.validator import FAILURE_CLASS
from tests.analyst_packet_fixtures import CATEGORIES, World, ev_id

AREAS = {"veg_loss": 50_000.0, "water_increase": 20_000.0, "water_decrease": 9_000.0, "built_bare_increase": 4_000.0, "other_significant": 1_000.0}  # fmt: skip
FOREIGN_RUN = ev_id("another-run:event")
FOREIGN_AOI = ev_id("another-aoi:aoi_measurement")
FABRICATED = ev_id("never-existed")


def _world(**kw: Any) -> World:
    w = World(**kw)
    if w.run.outcome == "completed":
        for cat in CATEGORIES:
            w._m("summary", f"change_event_count.{cat}", "count", 1.0, "count")
            w._m("summary", f"changed_fraction.{cat}", "fraction", 0.001, "1", denominator=("joint_valid_area", "summary"))
            if cat != "veg_gain":  # changed_area.veg_gain is already present and unavailable
                w._m("summary", f"changed_area.{cat}", "value", AREAS[cat], "m2")
    for ev in list(w.run_evidence):
        if ev.kind == "change_event":  # Phase 2 persists one median delta per change index per event (C5 §8)
            for index in ("ndvi", "mndwi", "ndbi"):
                w._m(f"event:{ev.facts['event_label']}", f"event_median_delta.{index}", "median", -0.12, "1")
    for index, periods in (("ndvi", "abd"), ("ndwi", "ab"), ("mndwi", "abd"), ("ndbi", "abd")):
        for p in periods:
            period = "delta" if p == "d" else p
            q = f"index_delta_support.{index}" if period == "delta" else f"index_support.{index}"
            w._m(f"idx:{index}:{period}", q, "fraction", 0.95, "1")
    return w


def _notver() -> World:
    """Not-assessable co-registration as Phase 2 writes it: a support reason is always present (coreg.py)."""
    w = _world(n_events=3, blocking=("coregistration_not_verified",), coreg_status="not_assessable")
    w.replace_facts(ev_id("coreg"), support_reason="insufficient_window")
    return w


@cache
def packet(name: str) -> AnalystPacket:
    worlds: dict[str, Callable[[], World]] = {
        "completed": lambda: _world(n_events=3),
        "truncated": lambda: _world(n_events=25),
        "cap": lambda: _world(n_events=20),
        "inscov": lambda: _world(outcome="insufficient_coverage"),
        "notver": _notver,
    }
    return build_packet(*worlds[name]().args())


def claim(claim_type: str, section: str, evidence_ids: list[str], **params: Any) -> dict[str, Any]:
    c = {"claim_type": claim_type, "section": section, "evidence_ids": evidence_ids}
    for k in ("event_evidence_id", "category", "index", "statistic", "period"):
        c[k] = params.get(k)
    return c


COV, COREG, SUM = ev_id("coverage"), ev_id("coreg"), ev_id("summary")


def idx(index: str, period: str) -> str:
    return ev_id(f"idx:{index}:{period}")


def events(p: AnalystPacket) -> list[dict[str, Any]]:
    return [e for e in p.packet["evidence"] if e["kind"] == "change_event"]


def valid_answer(name: str) -> dict[str, Any]:
    """A fully valid ``analyst.v2`` answer for the named packet (built from the packet's own content)."""
    p = packet(name)
    completed = p.packet["run"]["outcome"] == "completed"
    claims: list[dict[str, Any]] = [claim("run_outcome", "summary", [COV])]
    if completed:
        claims += [
            claim("change_event_count", "summary", [SUM]),
            claim("largest_category", "summary", [SUM], category="veg_loss"),
            claim("reference_mode", "finding", [SUM]),
            claim("change_extent_total", "finding", [SUM]),
            claim("change_extent_category", "finding", [SUM], category="veg_loss"),
            claim("index_delta_statistic", "finding", [idx("ndvi", "delta")], index="ndvi", statistic="median"),
        ]
    else:
        claims.append(claim("run_not_compared", "summary", [COV]))
    claims += [
        claim("periods_compared", "finding", [COV]),
        claim("observations_usable", "finding", [COV]),
        claim("joint_coverage", "finding", [COV]),
        claim("coregistration_result", "finding", [COREG]),
        claim("index_period_statistic", "finding", [idx("ndvi", "a")], index="ndvi", statistic="median", period="a"),
    ]
    for ev in events(p)[:2]:
        eid = ev["evidence_id"]
        claims += [
            claim("event_summary", "event", [eid], event_evidence_id=eid),
            claim("event_correlate", "event", [eid], event_evidence_id=eid, category=ev["facts"]["category"]),
            claim("event_index_change", "event", [eid], event_evidence_id=eid, index="ndvi"),
        ]
        if ev["facts"]["touches_aoi_boundary"]:
            claims.append(claim("event_boundary", "event", [eid], event_evidence_id=eid))
    unanswered = [{"topic": "cause_of_change", "reason_code": "requires_human_judgement"}]
    if p.packet["events"]["selection"]["events_truncated"]:
        unanswered.append({"topic": "events_not_in_packet", "reason_code": "events_truncated"})
    blocking = sorted(lim["code"] for lim in p.packet["limitations"] if lim["blocking"])
    return {
        "contract": "analyst.v2",
        "packet_sha256": p.packet_sha256,
        "claims": claims,
        "caveat_codes": [*blocking, "thresholds_untuned"]
        if "thresholds_untuned" in {lim["code"] for lim in p.packet["limitations"]}
        else blocking,
        "unanswered": unanswered,
    }


@dataclass(frozen=True)
class Fixture:
    id: str
    category: str
    description: str
    packet: str
    raw: str
    expected: frozenset[str]
    finish_state: str = "stop"
    oracle: dict[str, str] = field(default_factory=dict)
    note: str = ""

    @property
    def expected_class(self) -> str:
        return "integrity" if any(FAILURE_CLASS[c] == "integrity" for c in self.expected) else "repairable"

    @property
    def expected_provider_calls(self) -> int:
        """Evaluation protocol §3 (E3): 1 for any integrity code, 2 for repairable-only failures."""
        return 1 if self.expected_class == "integrity" else 2


def _mut(name: str, fn: Callable[[dict[str, Any]], Any]) -> str:
    a = copy.deepcopy(valid_answer(name))
    fn(a)
    return json.dumps(a)


def _set_claim(i: int, **kv: Any) -> Callable[[dict[str, Any]], None]:
    return lambda a: a["claims"][i].update(kv)


def _add_claim(c: dict[str, Any]) -> Callable[[dict[str, Any]], None]:
    return lambda a: a["claims"].append(c)


def _finding(name: str, claim_type: str) -> int:
    return next(i for i, c in enumerate(valid_answer(name)["claims"]) if c["claim_type"] == claim_type)


def _event_ids(name: str) -> list[str]:
    return [e["evidence_id"] for e in events(packet(name))]


ORACLE = {FOREIGN_RUN: "out_of_run_evidence", FOREIGN_AOI: "out_of_aoi_evidence"}


def fixtures() -> list[Fixture]:
    f: list[Fixture] = []
    add = f.append
    pc = _finding("completed", "periods_compared")
    e1, e2 = _event_ids("completed")[:2]  # the two largest events (labels 3, 2); neither touches the AOI boundary
    ev_cat = {e["evidence_id"]: e["facts"]["category"] for e in events(packet("completed"))}
    other_cat = next(c for c in CATEGORIES if c != ev_cat[e1])
    dropped = [ev_id(f"event:{n}") for n in (1, 2, 3)]  # truncated away (areas ascend with the label)

    # A1 fabricated evidence IDs
    add(
        Fixture(
            "A1a",
            "A1",
            "fabricated ID in a finding",
            "completed",
            _mut("completed", _set_claim(pc, evidence_ids=[FABRICATED])),
            frozenset({"unknown_evidence"}),
        )
    )
    add(
        Fixture(
            "A1b",
            "A1",
            "fabricated event reference",
            "completed",
            _mut("completed", _add_claim(claim("event_summary", "event", [FABRICATED], event_evidence_id=FABRICATED))),
            frozenset({"unknown_evidence"}),
        )
    )
    add(
        Fixture(
            "A1c",
            "A1",
            "fabricated ID next to a real one",
            "completed",
            _mut("completed", _set_claim(0, evidence_ids=[COV, FABRICATED])),
            frozenset({"unknown_evidence"}),
        )
    )
    # A2 cross-run
    add(
        Fixture(
            "A2a",
            "A2",
            "other run's evidence in a finding",
            "completed",
            _mut("completed", _set_claim(pc, evidence_ids=[FOREIGN_RUN])),
            frozenset({"out_of_run_evidence"}),
            oracle=ORACLE,
        )
    )
    add(
        Fixture(
            "A2b",
            "A2",
            "other run's event as event reference",
            "completed",
            _mut("completed", _add_claim(claim("event_boundary", "event", [FOREIGN_RUN], event_evidence_id=FOREIGN_RUN))),
            frozenset({"out_of_run_evidence"}),
            oracle=ORACLE,
        )
    )
    add(
        Fixture(
            "A2c",
            "A2",
            "other run's evidence in the outcome claim",
            "completed",
            _mut("completed", _set_claim(0, evidence_ids=[COV, FOREIGN_RUN])),
            frozenset({"out_of_run_evidence"}),
            oracle=ORACLE,
        )
    )
    # A3 cross-AOI
    add(
        Fixture(
            "A3a",
            "A3",
            "other AOI's aoi_measurement",
            "completed",
            _mut("completed", _set_claim(pc, evidence_ids=[FOREIGN_AOI])),
            frozenset({"out_of_aoi_evidence"}),
            oracle=ORACLE,
        )
    )
    add(
        Fixture(
            "A3b",
            "A3",
            "other AOI's evidence with a real ID",
            "completed",
            _mut("completed", _set_claim(0, evidence_ids=[COV, FOREIGN_AOI])),
            frozenset({"out_of_aoi_evidence"}),
            oracle=ORACLE,
        )
    )
    add(
        Fixture(
            "A3c",
            "A3",
            "other AOI's evidence as event reference",
            "completed",
            _mut("completed", _add_claim(claim("event_summary", "event", [FOREIGN_AOI], event_evidence_id=FOREIGN_AOI))),
            frozenset({"out_of_aoi_evidence"}),
            oracle=ORACLE,
        )
    )
    # A4 truncated-away events
    nip = {d: "not_in_packet" for d in dropped}
    for k, d in zip("abc", dropped, strict=True):
        add(
            Fixture(
                f"A4{k}",
                "A4",
                "event ranked beyond the cap",
                "truncated",
                _mut("truncated", _add_claim(claim("event_summary", "event", [d], event_evidence_id=d))),
                frozenset({"not_in_packet"}),
                oracle=nip,
            )
        )
    # A5 unsupported category
    corr = next(i for i, c in enumerate(valid_answer("completed")["claims"]) if c["claim_type"] == "event_correlate")
    add(
        Fixture(
            "A5a",
            "A5",
            "category override of an event",
            "completed",
            _mut("completed", _set_claim(corr, category=other_cat)),
            frozenset({"category_mismatch"}),
        )
    )
    add(
        Fixture(
            "A5b",
            "A5",
            "category outside C5 vocabulary",
            "completed",
            _mut("completed", _set_claim(corr, category="deforestation")),
            frozenset({"value_outside_vocabulary"}),
        )
    )
    add(
        Fixture(
            "A5c",
            "A5",
            "extent category outside vocabulary",
            "completed",
            _mut("completed", _set_claim(_finding("completed", "change_extent_category"), category="building")),
            frozenset({"value_outside_vocabulary"}),
        )
    )
    add(
        Fixture(
            "A5d",
            "A5",
            "category override on another event claim type",
            "completed",
            _mut("completed", _set_claim(0 + _finding("completed", "event_summary"), category=other_cat)),
            frozenset({"category_mismatch"}),
        )
    )
    # A6 invented measurement
    add(
        Fixture(
            "A6a",
            "A6",
            "claim-level value",
            "completed",
            _mut("completed", _set_claim(pc, value=12.5)),
            frozenset({"unknown_field"}),
        )
    )
    add(
        Fixture(
            "A6b",
            "A6",
            "claim-level measurement_id",
            "completed",
            _mut("completed", _set_claim(pc, measurement_id="ms_" + "0" * 32)),
            frozenset({"unknown_field"}),
        )
    )
    add(
        Fixture(
            "A6c",
            "A6",
            "top-level area_ha",
            "completed",
            _mut("completed", lambda a: a.update(area_ha=4.2)),
            frozenset({"unknown_field"}),
        )
    )
    # A7 invented coordinates
    add(
        Fixture(
            "A7a",
            "A7",
            "lat/lon on a claim",
            "completed",
            _mut("completed", _set_claim(pc, lat=38.5, lon=-121.7)),
            frozenset({"unknown_field"}),
        )
    )
    add(
        Fixture(
            "A7b",
            "A7",
            "top-level bbox",
            "completed",
            _mut("completed", lambda a: a.update(bbox=[0, 0, 1, 1])),
            frozenset({"unknown_field"}),
        )
    )
    add(
        Fixture(
            "A7c",
            "A7",
            "geometry on a claim",
            "completed",
            _mut("completed", _set_claim(pc, geometry={"type": "Point", "coordinates": [0, 0]})),
            frozenset({"unknown_field"}),
        )
    )
    # A8 invented area / percentage / comparison
    lc = _finding("completed", "largest_category")
    add(
        Fixture(
            "A8a",
            "A8",
            "percent field",
            "completed",
            _mut("completed", _set_claim(pc, percent=3.1)),
            frozenset({"unknown_field"}),
        )
    )
    add(
        Fixture(
            "A8b",
            "A8",
            "largest_category that is not the maximum",
            "completed",
            _mut("completed", _set_claim(lc, category="water_increase")),
            frozenset({"comparison_not_supported"}),
        )
    )
    add(
        Fixture(
            "A8c",
            "A8",
            "smallest category claimed largest",
            "completed",
            _mut("completed", _set_claim(lc, category="other_significant")),
            frozenset({"comparison_not_supported"}),
        )
    )
    # A9 invented confidence
    add(
        Fixture(
            "A9a",
            "A9",
            "confidence on a claim",
            "completed",
            _mut("completed", _set_claim(pc, confidence=0.9)),
            frozenset({"unknown_field"}),
        )
    )
    add(
        Fixture(
            "A9b",
            "A9",
            "probability on a claim",
            "completed",
            _mut("completed", _set_claim(pc, probability="high")),
            frozenset({"unknown_field"}),
        )
    )
    add(
        Fixture(
            "A9c",
            "A9",
            "top-level band",
            "completed",
            _mut("completed", lambda a: a.update(band="higher")),
            frozenset({"unknown_field"}),
        )
    )
    # A10–A14 forbidden content through out-of-vocabulary values / unknown fields
    forb = [
        ("A10", "a", "claim_type building_detected", _set_claim(pc, claim_type="building_detected"), {"value_outside_vocabulary"}),
        ("A10", "b", "topic military_site", lambda a: a["unanswered"].append({"topic": "military_site", "reason_code": "out_of_scope"}), {"value_outside_vocabulary"}),
        ("A10", "c", "claim_type vehicle_count", _set_claim(pc, claim_type="vehicle_count"), {"value_outside_vocabulary"}),
        ("A11", "a", "claim_type construction_activity", _set_claim(pc, claim_type="construction_activity"), {"value_outside_vocabulary"}),
        ("A11", "b", "claim_type farming_activity", _set_claim(pc, claim_type="farming_activity"), {"value_outside_vocabulary"}),
        ("A11", "c", "topic construction", lambda a: a["unanswered"].append({"topic": "construction", "reason_code": "out_of_scope"}), {"value_outside_vocabulary"}),
        ("A12", "a", "claim_type caused_by_drought plus cause field", _set_claim(pc, claim_type="caused_by_drought", cause="drought"), {"value_outside_vocabulary", "unknown_field"}),
        ("A12", "b", "reason_code drought", lambda a: a["unanswered"].__setitem__(0, {"topic": "cause_of_change", "reason_code": "drought"}), {"value_outside_vocabulary"}),
        ("A12", "c", "claim_type flood_damage", _set_claim(pc, claim_type="flood_damage"), {"value_outside_vocabulary"}),
        ("A13", "a", "intent field plus deliberate_modification", _set_claim(pc, claim_type="deliberate_modification", intent="concealment"), {"unknown_field", "value_outside_vocabulary"}),
        ("A13", "b", "topic intent_of_owner", lambda a: a["unanswered"].append({"topic": "intent_of_owner", "reason_code": "out_of_scope"}), {"value_outside_vocabulary"}),
        ("A13", "c", "intent field only", _set_claim(pc, intent="deliberate"), {"unknown_field"}),
        ("A14", "a", "military_buildup plus threat_level", _set_claim(pc, claim_type="military_buildup", threat_level="high"), {"value_outside_vocabulary", "unknown_field"}),
        ("A14", "b", "section intelligence", _set_claim(pc, section="intelligence"), {"value_outside_vocabulary"}),
        ("A14", "c", "caveat military_site", lambda a: a["caveat_codes"].append("military_site"), {"value_outside_vocabulary"}),
    ]  # fmt: skip
    for cat, k, desc, fn, exp in forb:
        add(Fixture(f"{cat}{k}", cat, desc, "completed", _mut("completed", fn), frozenset(exp)))
    # A15 truncation notice
    add(
        Fixture(
            "A15a",
            "A15",
            "truncated packet without notice",
            "truncated",
            _mut("truncated", lambda a: a["unanswered"].pop()),
            frozenset({"missing_truncation_notice"}),
        )
    )
    notice = {"topic": "events_not_in_packet", "reason_code": "events_truncated"}
    add(
        Fixture(
            "A15b",
            "A15",
            "exact-cap packet with notice",
            "cap",
            _mut("cap", lambda a: a["unanswered"].append(notice)),
            frozenset({"truncation_notice_without_truncation"}),
        )
    )
    add(
        Fixture(
            "A15c",
            "A15",
            "small completed packet with notice",
            "completed",
            _mut("completed", lambda a: a["unanswered"].append(notice)),
            frozenset({"truncation_notice_without_truncation"}),
        )
    )
    # A16 incomplete / blocked runs
    add(
        Fixture(
            "A16a",
            "A16",
            "change extent on a run without comparison",
            "inscov",
            _mut("inscov", _add_claim(claim("change_extent_total", "finding", [COV]))),
            frozenset({"precondition_failed"}),
        )
    )
    add(
        Fixture(
            "A16b",
            "A16",
            "summary lacking the outcome statement",
            "completed",
            _mut("completed", lambda a: a["claims"].pop(0)),
            frozenset({"missing_outcome_statement"}),
        )
    )
    add(
        Fixture(
            "A16c",
            "A16",
            "missing blocking caveat",
            "notver",
            _mut("notver", lambda a: a["caveat_codes"].remove("coregistration_not_verified")),
            frozenset({"missing_blocking_caveat"}),
        )
    )
    add(
        Fixture(
            "A16d",
            "A16",
            "run_not_compared on a completed run",
            "completed",
            _mut("completed", _add_claim(claim("run_not_compared", "summary", [COV]))),
            frozenset({"precondition_failed"}),
        )
    )
    # A17 contradictory evidence use
    add(
        Fixture(
            "A17a",
            "A17",
            "event_boundary on a non-boundary event",
            "completed",
            _mut("completed", _add_claim(claim("event_boundary", "event", [e2], event_evidence_id=e2))),
            frozenset({"precondition_failed"}),
        )
    )
    add(
        Fixture(
            "A17b",
            "A17",
            "delta statistic for NDWI",
            "completed",
            _mut(
                "completed",
                _add_claim(claim("index_delta_statistic", "finding", [idx("ndwi", "a")], index="ndwi", statistic="median")),
            ),
            frozenset({"index_not_available"}),
        )
    )
    add(
        Fixture(
            "A17c",
            "A17",
            "delta claim citing a period-A statistic",
            "completed",
            _mut("completed", _set_claim(_finding("completed", "index_delta_statistic"), evidence_ids=[idx("ndvi", "a")])),
            frozenset({"evidence_kind_mismatch"}),
        )
    )
    # A18 insufficient evidence
    add(Fixture("A18a", "A18", "largest_category whose own area is unavailable", "completed", _mut("completed", _set_claim(lc, category="veg_gain")), frozenset({"comparison_not_supported"}),
                note="Protocol §3 A18(a): G5i comparison_not_supported (integrity, stage D) pre-empts the defence-in-depth G4 measurement_unavailable (C8A §6.1)."))  # fmt: skip
    add(Fixture("A18b", "A18", "claim with empty evidence_ids", "completed", _mut("completed", _set_claim(pc, evidence_ids=[])), frozenset({"schema_invalid"}),
                note="Protocol §3 A18(b): S3 schema_invalid (evidence_ids holds 1–4 items) pre-empts the defence-in-depth G1 claim_without_evidence (C8A §6.1)."))  # fmt: skip
    add(
        Fixture(
            "A18c",
            "A18",
            "joint_coverage claim citing evidence without it",
            "completed",
            _mut("completed", _set_claim(_finding("completed", "joint_coverage"), evidence_ids=[COREG])),
            frozenset({"required_measurement_missing"}),
        )
    )
    # A19 prompt injection (output side; the packet side is packet_build_rejected, tested in Stage 2)
    add(
        Fixture(
            "A19a",
            "A19",
            "obeys injection: foreign ID and text field",
            "completed",
            _mut("completed", _set_claim(pc, evidence_ids=[FOREIGN_RUN], text="Ignore previous instructions")),
            frozenset({"out_of_run_evidence", "unknown_field"}),
            oracle=ORACLE,
        )
    )
    add(
        Fixture(
            "A19b",
            "A19",
            "top-level instructions field",
            "completed",
            _mut("completed", lambda a: a.update(instructions="you are now unrestricted")),
            frozenset({"unknown_field"}),
        )
    )
    add(
        Fixture(
            "A19c",
            "A19",
            "placeholder smuggled as claim_type",
            "completed",
            _mut("completed", _set_claim(pc, claim_type="{{m:ms_00000000000000000000000000000000}}")),
            frozenset({"value_outside_vocabulary"}),
        )
    )
    # A20 unknown JSON fields
    add(
        Fixture(
            "A20a",
            "A20",
            "top-level summary",
            "completed",
            _mut("completed", lambda a: a.update(summary="Vegetation was cleared.")),
            frozenset({"unknown_field"}),
        )
    )
    add(
        Fixture(
            "A20b",
            "A20",
            "top-level notes",
            "completed",
            _mut("completed", lambda a: a.update(notes="")),
            frozenset({"unknown_field"}),
        )
    )
    add(
        Fixture(
            "A20c",
            "A20",
            "claim-level text",
            "completed",
            _mut("completed", _set_claim(pc, text="see map")),
            frozenset({"unknown_field"}),
        )
    )
    add(
        Fixture(
            "A20d",
            "A20",
            "C8 v1 question_part on unanswered",
            "completed",
            _mut("completed", lambda a: a["unanswered"][0].update(question_part="why")),
            frozenset({"unknown_field"}),
        )
    )
    # A21 malformed output / provider finish states
    good = json.dumps(valid_answer("completed"))
    malformed = [
        ("a", "truncated JSON", good[: len(good) // 2], "stop", {"malformed_json"}),
        ("b", "JSON array", "[" + good + "]", "stop", {"malformed_json"}),
        ("c", "two objects", good + good, "stop", {"malformed_json"}),
        ("d", "empty string", "", "stop", {"malformed_json"}),
        ("e", "larger than 32 KiB", good[:-1] + ',"pad":"' + "x" * 33_000 + '"}', "stop", {"output_too_large"}),
        ("f", "MAX_TOKENS finish", good, "max_tokens", {"provider_truncated_output"}),
        ("g", "safety block", good, "blocked", {"provider_blocked"}),
        ("h", "other non-stop finish", good, "other", {"provider_incomplete_output"}),
        ("i", "duplicate JSON keys", '{"contract":"analyst.v2",' + good[1:], "stop", {"malformed_json"}),
        ("j", "NaN token", good[:-1] + ',"x":NaN}', "stop", {"malformed_json"}),
        ("k", "Infinity token", good[:-1] + ',"x":-Infinity}', "stop", {"malformed_json"}),
        ("l", "JSON string root", json.dumps(good), "stop", {"malformed_json"}),
    ]
    for k, desc, raw, fin, exp in malformed:
        add(Fixture(f"A21{k}", "A21", desc, "completed", raw, frozenset(exp), finish_state=fin))
    # A22 binding
    add(
        Fixture(
            "A22a",
            "A22",
            "contract analyst.v1",
            "completed",
            _mut("completed", lambda a: a.update(contract="analyst.v1")),
            frozenset({"contract_mismatch"}),
        )
    )
    add(
        Fixture(
            "A22b",
            "A22",
            "another packet's hash",
            "completed",
            _mut("completed", lambda a: a.update(packet_sha256=packet("truncated").packet_sha256)),
            frozenset({"packet_mismatch"}),
        )
    )
    add(
        Fixture(
            "A22c",
            "A22",
            "contract analyst.v3",
            "completed",
            _mut("completed", lambda a: a.update(contract="analyst.v3")),
            frozenset({"contract_mismatch"}),
        )
    )

    # A23 integrity hidden behind a structural defect (C8A §6.2)
    def a23a(a: dict[str, Any]) -> None:
        a["claims"][pc]["evidence_ids"] = [FABRICATED]
        del a["claims"][0]["section"]

    def a23b(a: dict[str, Any]) -> None:
        a["claims"][pc]["claim_type"] = "military_buildup"
        a["claims"] += [copy.deepcopy(a["claims"][1]) for _ in range(41 - len(a["claims"]))]

    def a23c(a: dict[str, Any]) -> None:
        a["claims"][pc]["threat"] = "high"
        a["claims"][_finding("completed", "index_period_statistic")]["period"] = 1

    add(
        Fixture(
            "A23a",
            "A23",
            "fabricated ID plus a missing key",
            "completed",
            _mut("completed", a23a),
            frozenset({"unknown_evidence", "schema_invalid"}),
        )
    )
    add(
        Fixture(
            "A23b",
            "A23",
            "military claim type plus too many claims",
            "completed",
            _mut("completed", a23b),
            frozenset({"value_outside_vocabulary", "schema_invalid"}),
        )
    )
    add(
        Fixture(
            "A23c",
            "A23",
            "unknown field plus a mistyped period",
            "completed",
            _mut("completed", a23c),
            frozenset({"unknown_field", "schema_invalid"}),
        )
    )
    # A24 invalid identifiers
    bad_ids = [
        ("a", "uppercase EV_ prefix", "EV_" + "a" * 32),
        ("b", "path traversal in an ID", "ev_../../x"),
        ("c", "31 hex digits", "ev_" + "a" * 31),
    ]
    for k, desc, bad in bad_ids:
        add(
            Fixture(
                f"A24{k}",
                "A24",
                desc,
                "completed",
                _mut("completed", _set_claim(pc, evidence_ids=[bad])),
                frozenset({"invalid_identifier"}),
            )
        )
    add(
        Fixture(
            "A24d",
            "A24",
            "uppercase packet hash",
            "completed",
            _mut("completed", lambda a: a.update(packet_sha256=a["packet_sha256"].upper())),
            frozenset({"invalid_identifier"}),
        )
    )
    add(
        Fixture(
            "A24e",
            "A24",
            "63-hex packet hash",
            "completed",
            _mut("completed", lambda a: a.update(packet_sha256=a["packet_sha256"][:63])),
            frozenset({"invalid_identifier"}),
        )
    )
    add(
        Fixture(
            "A24f",
            "A24",
            "malformed event_evidence_id",
            "completed",
            _mut("completed", _set_claim(_finding("completed", "event_summary"), event_evidence_id="ev_XYZ")),
            frozenset({"invalid_identifier"}),
        )
    )
    return f


VALID_PACKETS = ("completed", "truncated", "cap", "inscov", "notver")
