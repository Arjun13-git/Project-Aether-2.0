"""Phase 3 Stage 2: the deterministic analyst evidence packet ``analyst.packet.v2`` (C8A §2–§3).

Pure tests over synthetic source records (tests/analyst_packet_fixtures.py); no database, network or LLM.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from aether import science
from aether.analyst import canonical
from aether.analyst.packet import (
    EVENT_CAP,
    FACT_ALLOW_LIST,
    VOCABULARY,
    PacketError,
    build_packet,
    check_text_hygiene,
)
from aether.analyst.versions import CONTRACT_VERSION, PACKET_VERSION
from aether.domain.registries import QUANTITIES
from tests.analyst_packet_fixtures import (
    AOI_ID,
    AOI_NAME,
    GATE,
    OTHER_AOI_ID,
    OTHER_RUN_ID,
    PROJECT_ID,
    RUN_ID,
    STAC_ID,
    World,
    ev_id,
    ms_id,
)

API_ROOT = Path(__file__).resolve().parents[2]


def build(w: World):
    return build_packet(*w.args())


def rejected(w: World, reason: str) -> PacketError:
    with pytest.raises(PacketError) as exc:
        build(w)
    assert exc.value.code == "packet_build_rejected", exc.value.to_dict()
    assert exc.value.details["reason"] == reason, exc.value.to_dict()
    return exc.value


def strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from strings(v)


def entry(packet, evidence_id):
    return next(e for e in packet.packet["evidence"] if e["evidence_id"] == evidence_id)


# --- versioning -------------------------------------------------------------------------------------


def test_active_packet_version_is_v2_and_bound_into_the_hash():
    p = build(World())
    assert PACKET_VERSION == "analyst.packet.v2"
    assert p.packet_version == p.packet["packet_version"] == "analyst.packet.v2"
    assert p.packet["contract"] == CONTRACT_VERSION == "analyst.v2"
    assert p.packet["task"] == "run_assessment"
    assert b'"packet_version":"analyst.packet.v2"' in p.canonical_json
    assert b"analyst.packet.v1" not in p.canonical_json


def test_packet_top_level_fields_are_exactly_the_contract_fields():
    p = build(World()).packet
    assert set(p) == {"packet_version", "contract", "task", "run", "evidence", "events", "limitations", "vocabulary", "untrusted"}
    assert p["untrusted"] == {}
    assert set(p["run"]) == {
        "analysis_run_id",
        "aoi_id",
        "type",
        "status",
        "outcome",
        "period_a",
        "period_b",
        "delta_convention",
        "algorithm_versions",
        "parameters_calibration",
    }
    assert p["run"]["period_a"] == {"start": "2023-06-01", "end": "2023-07-15"}
    assert p["run"]["period_b"] == {"start": "2024-06-01", "end": "2024-07-15"}
    assert p["run"]["delta_convention"] == "B - A"
    for e in p["evidence"]:
        assert set(e) == {
            "evidence_id",
            "kind",
            "content_sha256",
            "period",
            "index",
            "facts",
            "measurements",
            "limitations",
            "confidence_band",
        }
        for m in e["measurements"]:
            assert set(m) == {
                "measurement_id",
                "quantity",
                "statistic",
                "status",
                "value",
                "unit",
                "unavailable_reason",
                "denominator_quantity",
                "denominator_measurement_id",
                "n_samples",
            }


def test_recorded_run_versions_are_used_verbatim():
    w = World()
    w.run = replace(w.run, algorithm_versions={"change": "change.index_diff.v0-recorded"})
    p = build(w)
    assert p.packet["run"]["algorithm_versions"] == {"change": "change.index_diff.v0-recorded"}
    assert science.CHANGE_ALGORITHM_VERSIONS.get("change") != "change.index_diff.v0-recorded"


# --- determinism / canonicalisation ------------------------------------------------------------------


def test_same_state_gives_identical_packet_bytes_and_hash():
    a, b = build(World(n_events=25)), build(World(n_events=25))
    assert a.packet == b.packet
    assert a.canonical_json == b.canonical_json
    assert a.packet_sha256 == b.packet_sha256 == canonical.sha256_hex(a.canonical_json)
    assert len(a.packet_sha256) == 64


def test_input_order_does_not_change_the_packet():
    w = World(n_events=25)
    run, run_ev, aoi_ev, ms = w.args()
    a = build_packet(run, run_ev, aoi_ev, ms)
    b = build_packet(run, list(reversed(run_ev)), aoi_ev, list(reversed(ms)))
    assert a.canonical_json == b.canonical_json


def test_canonical_bytes_are_sorted_compact_ascii():
    p = build(World())
    expected = json.dumps(p.packet, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()
    assert p.canonical_json == expected
    assert p.canonical_json.isascii()
    assert b"\n" not in p.canonical_json and not p.canonical_json.startswith(b"{ ")
    assert canonical.canonical_bytes({"a": [1, 2], "b": {"c": 1}}) == b'{"a":[1,2],"b":{"c":1}}'
    assert b"\\u00a7" in p.canonical_json  # '§' escaped, never raw UTF-8


def test_floats_use_shortest_round_trip_repr():
    assert canonical.canonical_bytes({"v": 0.1}) == b'{"v":0.1}'
    assert canonical.canonical_bytes({"v": 1e-17}) == b'{"v":1e-17}'
    assert canonical.canonical_bytes({"b": 1, "a": [2.5, None, True]}) == b'{"a":[2.5,null,true],"b":1}'


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_canonical_json_rejects_non_finite_numbers(bad):
    with pytest.raises(canonical.CanonicalJSONError):
        canonical.canonical_bytes({"v": bad})


@pytest.mark.parametrize("bad", [{1: "x"}, {"t": (1, 2)}, {"s": {1, 2}}, {"o": object()}])
def test_canonical_json_rejects_non_json_types(bad):
    with pytest.raises(canonical.CanonicalJSONError):
        canonical.canonical_bytes(bad)


def test_meaningful_evidence_changes_alter_the_hash():
    base = build(World()).packet_sha256
    w = World()
    w.measurements = [replace(m, value=0.98) if m.quantity == "joint_coverage" else m for m in w.measurements]
    assert build(w).packet_sha256 != base
    w = World()
    w.replace_facts(ev_id("coreg"), status="not_assessable")
    assert build(w).packet_sha256 != base
    w = World()
    w.replace_evidence(ev_id("event:2"), confidence_band="higher")
    assert build(w).packet_sha256 != base


def test_non_allow_listed_source_changes_do_not_alter_the_packet():
    base = build(World())
    w = World()
    w.replace_facts(ev_id("coverage"), item_ids_used={"a": ["OTHER"]}, grid_hash="b" * 64)
    w.replace_facts(ev_id("coreg"), gate="changed gate text")
    assert build(w).canonical_json == base.canonical_json


def test_no_timestamps_uuids_or_environment_values_are_generated():
    p = build(World(n_events=2))
    text = p.canonical_json.decode()
    uuids = set(re.findall(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", text))
    assert uuids == {str(RUN_ID), str(AOI_ID)}  # only source identities, nothing generated
    assert not re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", text)  # no timestamps
    dates = set(re.findall(r"\d{4}-\d{2}-\d{2}", text))
    assert dates <= {"2023-06-01", "2023-07-15", "2024-06-01", "2024-07-15"}
    for env_value in (str(os.getpid()), os.environ.get("HOME", "/home"), os.getcwd()):
        assert env_value not in text


@pytest.mark.parametrize("seed", ["0", "1", "4242"])
def test_separate_processes_build_identical_bytes(seed):
    here = build(World(n_events=25))
    code = "from tests.analyst_packet_fixtures import build_world_packet_hex as f; print(f(25))"
    env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(API_ROOT)}
    out = subprocess.run([sys.executable, "-c", code], cwd=API_ROOT, env=env, capture_output=True, text=True, check=True)
    sha, hexbytes = out.stdout.strip().split(":")
    assert sha == here.packet_sha256
    assert bytes.fromhex(hexbytes) == here.canonical_json


def test_evidence_array_order_follows_the_contract():
    p = build(World(n_events=4)).packet
    kinds = [e["kind"] for e in p["evidence"]]
    order = ["aoi_measurement", "coverage_statistic", "coregistration_check", "change_summary", "index_statistic", "change_event"]
    assert kinds == sorted(kinds, key=order.index)
    idx = [(e["period"], e["index"]) for e in p["evidence"] if e["kind"] == "index_statistic"]
    expected = [
        (p_, i) for p_ in ("a", "b", "delta") for i in ("ndvi", "ndwi", "mndwi", "ndbi") if not (p_ == "delta" and i == "ndwi")
    ]
    assert idx == expected
    events = [e["evidence_id"] for e in p["evidence"] if e["kind"] == "change_event"]
    assert events == p["events"]["evidence_ids"]
    for e in p["evidence"]:
        keys = [(m["quantity"], m["statistic"], m["measurement_id"]) for m in e["measurements"]]
        assert keys == sorted(keys)
        assert [lim["code"] for lim in e["limitations"]] == sorted(lim["code"] for lim in e["limitations"])


# --- eligibility (D7) ---------------------------------------------------------------------------------


@pytest.mark.parametrize("outcome", ["completed", "insufficient_observations", "insufficient_coverage", "coregistration_failed"])
def test_succeeded_change_runs_are_eligible_for_every_outcome(outcome):
    p = build(World(outcome=outcome, coreg_status="failed" if outcome == "coregistration_failed" else "ok"))
    assert p.packet["run"]["outcome"] == outcome
    assert p.packet["run"]["status"] == "succeeded"


@pytest.mark.parametrize(
    ("status", "code", "http"),
    [
        ("queued", "analysis_not_completed", 409),
        ("running", "analysis_not_completed", 409),
        ("failed", "analysis_not_eligible", 409),
        ("cancelled", "analysis_not_eligible", 409),
    ],
)
def test_non_succeeded_runs_are_rejected(status, code, http):
    with pytest.raises(PacketError) as exc:
        build(World(status=status))
    assert (exc.value.code, exc.value.http_status) == (code, http)


def test_succeeded_run_without_outcome_is_not_eligible():
    w = World()
    w.run = replace(w.run, outcome=None)
    with pytest.raises(PacketError) as exc:
        build(w)
    assert exc.value.code == "analysis_not_eligible"


def test_snapshot_runs_are_not_supported_in_phase_3_0():
    with pytest.raises(PacketError) as exc:
        build(World(run_type="snapshot", n_events=0))
    assert (exc.value.code, exc.value.http_status) == ("analysis_type_not_supported", 422)


def test_blocking_limitation_is_preserved_on_evidence_and_combined():
    p = build(World(blocking=("coregistration_not_verified",), coreg_status="not_assessable")).packet
    combined = {lim["code"]: lim for lim in p["limitations"]}
    lim = combined["coregistration_not_verified"]
    assert lim["blocking"] is True
    assert lim["text"] == "Co-registration could not be verified."
    assert ev_id("coverage") in lim["evidence_ids"] and ev_id("summary") in lim["evidence_ids"]
    assert all(e["confidence_band"] == "lower" for e in p["evidence"] if e["kind"] == "change_event")


def test_not_compared_run_has_no_change_evidence_and_no_fabricated_values():
    p = build(World(outcome="insufficient_coverage")).packet
    kinds = {e["kind"] for e in p["evidence"]}
    assert "change_summary" not in kinds and "change_event" not in kinds
    assert p["run"]["outcome"] == "insufficient_coverage"
    assert p["events"] == {
        "selection": {
            "order": "event_area_desc_then_event_label_asc",
            "cap": 20,
            "events_total": 0,
            "events_returned": 0,
            "events_truncated": False,
        },
        "evidence_ids": [],
    }
    jc = next(
        m
        for m in entry(build(World(outcome="insufficient_coverage")), ev_id("coverage"))["measurements"]
        if m["quantity"] == "joint_coverage"
    )
    assert (jc["status"], jc["value"], jc["unavailable_reason"]) == ("unavailable", None, "not_applicable")


def test_not_compared_run_with_change_evidence_is_rejected():
    w = World(outcome="completed")
    w.run = replace(w.run, outcome="insufficient_coverage")
    for e in w.run_evidence:
        if "outcome" in e.facts:
            w.replace_facts(e.evidence_id, outcome="insufficient_coverage")
    rejected(w, "evidence_structure_invalid")


# --- grounding -------------------------------------------------------------------------------------------


def test_cross_run_evidence_is_rejected():
    w = World()
    w.replace_evidence(ev_id("event:1"), analysis_run_id=OTHER_RUN_ID)
    rejected(w, "evidence_out_of_run")


def test_cross_aoi_evidence_is_rejected():
    w = World()
    other = replace(w.aoi_evidence[0], evidence_id=ev_id("other-aoi"), facts={"aoi_id": str(OTHER_AOI_ID), "crs": "EPSG:4326"})
    w.aoi_evidence.append(other)
    rejected(w, "evidence_out_of_aoi")


def test_cross_project_evidence_is_rejected():
    import uuid

    w = World()
    w.replace_evidence(ev_id("coverage"), project_id=uuid.uuid5(PROJECT_ID, "other"))
    rejected(w, "evidence_out_of_project")


def test_unknown_run_bound_evidence_kind_is_rejected():
    w = World()
    w.replace_evidence(ev_id("coreg"), kind="detection_result")
    rejected(w, "unexpected_evidence_kind")


def test_run_bound_aoi_measurement_is_rejected():
    w = World()
    w.run_evidence.append(replace(w.aoi_evidence[0], evidence_id=ev_id("aoi2"), analysis_run_id=RUN_ID))
    rejected(w, "unexpected_evidence_kind")


def test_scene_and_catalog_evidence_never_enter_the_packet():
    w = World()
    w.run_evidence.append(
        replace(w.run_evidence[0], evidence_id=ev_id("scene"), kind="scene_metadata", facts={"item_id": STAC_ID})
    )
    w.run_evidence.append(replace(w.run_evidence[0], evidence_id=ev_id("query"), kind="catalog_query", facts={"q": "x"}))
    p = build(w)
    ids = {e["evidence_id"] for e in p.packet["evidence"]}
    assert ev_id("scene") not in ids and ev_id("query") not in ids
    assert STAC_ID.encode() not in p.canonical_json


def test_missing_aoi_evidence_is_rejected():
    w = World()
    w.aoi_evidence = []
    rejected(w, "aoi_evidence_missing")


def test_orphan_measurement_is_rejected():
    w = World()
    w.measurements.append(replace(w.measurements[0], measurement_id=ms_id("orphan"), evidence_id=ev_id("elsewhere")))
    rejected(w, "measurement_out_of_packet")


def test_denominator_outside_its_evidence_is_rejected():
    w = World()
    w.measurements = [
        replace(m, denominator_measurement_id=ms_id("x")) if m.quantity == "changed_fraction" else m for m in w.measurements
    ]
    rejected(w, "denominator_out_of_evidence")


def test_duplicate_evidence_is_rejected():
    w = World()
    w.run_evidence.append(w.run_evidence[1])
    rejected(w, "duplicate_evidence")


def test_stale_evidence_with_another_outcome_is_rejected():
    w = World()
    w.replace_facts(ev_id("coreg"), outcome="coregistration_failed")
    rejected(w, "evidence_outcome_mismatch")


def test_every_packet_evidence_id_is_run_or_aoi_scoped():
    w = World(n_events=25)
    p = build(w)
    scoped = {e.evidence_id for e in w.run_evidence} | {e.evidence_id for e in w.aoi_evidence}
    assert {e["evidence_id"] for e in p.packet["evidence"]} <= scoped


# --- events (D8) -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "returned", "truncated"), [(0, 0, False), (7, 7, False), (20, 20, False), (21, 20, True), (28, 20, True)]
)
def test_event_selection_counts(n, returned, truncated):
    p = build(World(n_events=n)).packet
    sel = p["events"]["selection"]
    assert sel == {
        "order": "event_area_desc_then_event_label_asc",
        "cap": EVENT_CAP,
        "events_total": n,
        "events_returned": returned,
        "events_truncated": truncated,
    }
    assert len(p["events"]["evidence_ids"]) == returned
    assert sum(e["kind"] == "change_event" for e in p["evidence"]) == returned


def test_largest_area_first_with_label_tie_break_and_unavailable_last():
    areas = [500.0, 900.0, 900.0, 100.0, 900.0]  # labels 1..5
    w = World(n_events=5, areas=areas)
    w.measurements = [
        replace(m, value=None, status="unavailable", unavailable_reason="not_applicable")
        if m.evidence_id == ev_id("event:4") and m.quantity == "event_area"
        else m
        for m in w.measurements
    ]
    p = build(w).packet
    labels = [entry_facts["facts"]["event_label"] for entry_facts in p["evidence"] if entry_facts["kind"] == "change_event"]
    assert labels == [2, 3, 5, 1, 4]


def test_truncation_keeps_the_twenty_largest_events():
    n = 28
    w = World(n_events=n, areas=[float(10 * ((i * 7) % n) + 1) for i in range(n)])
    p = build(w).packet
    by_label = {lab + 1: a for lab, a in enumerate(float(10 * ((i * 7) % n) + 1) for i in range(n))}
    kept = [e["facts"]["event_label"] for e in p["evidence"] if e["kind"] == "change_event"]
    assert kept == sorted(by_label, key=lambda lab: (-by_label[lab], lab))[:20]
    dropped = set(by_label) - set(kept)
    assert len(dropped) == 8
    for lab in dropped:
        assert ev_id(f"event:{lab}").encode() not in p_bytes(w)


def p_bytes(w: World) -> bytes:
    return build(w).canonical_json


def test_repeated_construction_gives_the_same_event_order():
    orders = {tuple(build(World(n_events=28, areas=[100.0] * 28)).packet["events"]["evidence_ids"]) for _ in range(5)}
    assert len(orders) == 1
    assert list(next(iter(orders))) == [ev_id(f"event:{i}") for i in range(1, 21)]


def test_event_count_mismatch_with_summary_is_rejected():
    w = World(n_events=5)
    w.run_evidence = [e for e in w.run_evidence if e.evidence_id != ev_id("event:3")]
    w.measurements = [m for m in w.measurements if m.evidence_id != ev_id("event:3")]
    rejected(w, "event_count_mismatch")


def test_unavailable_event_count_is_rejected():
    w = World(n_events=2)
    w.measurements = [
        replace(m, value=None, status="unavailable", unavailable_reason="not_applicable")
        if m.quantity == "change_event_count"
        else m
        for m in w.measurements
    ]
    rejected(w, "event_count_unavailable")


def test_event_category_outside_the_frozen_vocabulary_is_rejected():
    w = World()
    w.replace_facts(ev_id("event:1"), category="building_construction")
    rejected(w, "category_not_in_vocabulary")


# --- text hygiene (C8A §3.3) -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad", ["a < b", "a > b", "`system`", "{{prompt}}", "x }} y", "line\nbreak", "nul\x00", "del\x7f", "x" * 501]
)
def test_forbidden_text_in_an_allow_listed_field_fails_closed(bad):
    w = World()
    w.replace_facts(ev_id("event:1"), category_note=bad)
    rejected(w, "text_hygiene")


def test_forbidden_text_in_a_version_map_fails_closed():
    w = World()
    w.run = replace(w.run, algorithm_versions={"change": "<v1>"})
    rejected(w, "text_hygiene")


def test_safe_allow_listed_strings_are_accepted():
    check_text_hygiene({"a": "residual ≤ 0.5 px; Δ = B − A (C5 §9)", "b": ["-", "0", "+"], "c": "x" * 500})


def test_hygiene_checks_keys_too():
    with pytest.raises(PacketError):
        check_text_hygiene({"<k>": "v"})


# --- co-registration gate regression (analyst.packet.v2 amendment) ---------------------------------------


def test_gate_fact_exists_in_source_but_never_reaches_the_packet():
    w = World()
    coreg_src = next(e for e in w.run_evidence if e.kind == "coregistration_check")
    assert coreg_src.facts["gate"] == GATE and ">" in GATE
    p = build(w)
    coreg = entry(p, ev_id("coreg"))
    assert "gate" not in coreg["facts"]
    assert "gate" not in FACT_ALLOW_LIST["coregistration_check"]
    assert b"max_residual_px" not in p.canonical_json
    assert not any(">" in s for s in strings(p.packet))


def test_remaining_coregistration_evidence_is_present():
    p = build(World())
    coreg = entry(p, ev_id("coreg"))
    assert coreg["facts"] == {"method": "coreg.phase_corr.v1", "status": "ok", "support_reason": "none", "outcome": "completed"}
    assert {m["quantity"] for m in coreg["measurements"]} == {"coreg_residual", "coreg_pcc_error"}


# --- data minimisation / adversarial ------------------------------------------------------------------------

LEAKS = [AOI_NAME, "Secret", STAC_ID, "obs-1", "API_KEY", "sk-test", "../../../secret", "geometry", "coordinates", "Polygon",
         "gpkg", "a" * 64, "f" * 64, "32610", "estimator", "window", "rows 0:230", "item_ids_used"]  # fmt: skip


def test_adversarial_non_allow_listed_values_never_appear():
    w = World(n_events=3)
    w.replace_facts(
        ev_id("event:1"), notes="<secret>", prompt="{{prompt}}", system="`system`", path="../../../secret", key="API_KEY=xyz"
    )
    w.replace_facts(ev_id("summary"), secret_token="sk-test-zzz", geometry={"type": "Polygon", "coordinates": [[[0, 0]]]})
    p = build(w)
    text = p.canonical_json.decode()
    for leak in [*LEAKS, "<secret>", "{{prompt}}", "`system`", "API_KEY=xyz", "secret_token"]:
        assert leak not in text, leak


def test_facts_are_exactly_the_allow_list_subset():
    w = World(n_events=2)
    p = build(w)
    src = {e.evidence_id: e for e in (*w.run_evidence, *w.aoi_evidence)}
    for e in p.packet["evidence"]:
        allowed = FACT_ALLOW_LIST[e["kind"]]
        assert set(e["facts"]) <= set(allowed)
        assert e["facts"] == {k: src[e["evidence_id"]].facts[k] for k in allowed if k in src[e["evidence_id"]].facts}
    aoi = entry(p, ev_id("aoi"))
    assert aoi["facts"] == {"aoi_id": str(AOI_ID), "crs": "EPSG:4326"}


def test_no_geometry_paths_artifacts_or_provenance_dumps_in_the_packet():
    p = build(World(n_events=3)).packet
    for s in strings(p):
        assert "/" not in s or s in {"built-up/bare surfaces (weak proxy)", "n/a"} or " / " in s, s
    text = json.dumps(p)
    for word in ("steps", "processing_run", "artifact", "tile_url", "href", "s3://", "file://"):
        assert word not in text


def test_numeric_fact_outside_the_allowed_ints_is_rejected():
    w = World()
    w.replace_facts(ev_id("coverage"), coverage_index=3.5)
    rejected(w, "fact_type_invalid")


# --- numeric semantics ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_measurements_are_rejected(bad):
    w = World()
    w.measurements = [replace(m, value=bad) if m.quantity == "coreg_residual" else m for m in w.measurements]
    rejected(w, "non_finite_measurement")


def test_unavailable_stays_unavailable_never_zero():
    p = build(World())
    summary = entry(p, ev_id("summary"))
    veg_gain = next(m for m in summary["measurements"] if m["quantity"] == "changed_area.veg_gain")
    assert veg_gain == {
        "measurement_id": ms_id("summary:changed_area.veg_gain:value"),
        "quantity": "changed_area.veg_gain",
        "statistic": "value",
        "status": "unavailable",
        "value": None,
        "unit": "m2",
        "unavailable_reason": "insufficient_support",
        "denominator_quantity": None,
        "denominator_measurement_id": None,
        "n_samples": None,
    }
    assert b'"value":null' in p.canonical_json


@pytest.mark.parametrize(
    ("status", "value", "reason"),
    [("available", None, None), ("unavailable", 0.0, "not_applicable"), ("unavailable", None, None), ("guessed", 1.0, None)],
)
def test_inconsistent_measurement_status_is_rejected(status, value, reason):
    w = World()
    w.measurements = [
        replace(m, status=status, value=value, unavailable_reason=reason) if m.quantity == "coreg_residual" else m
        for m in w.measurements
    ]
    rejected(w, "measurement_status_invalid")


# --- limitations / vocabulary / bands ----------------------------------------------------------------------------


def test_limitations_are_registry_codes_in_deterministic_order():
    p = build(World(blocking=("partial_coverage", "coregistration_not_verified"))).packet
    codes = [lim["code"] for lim in p["limitations"]]
    assert codes == sorted(codes) == ["coregistration_not_verified", "partial_coverage", "thresholds_untuned"]
    for lim in p["limitations"]:
        assert lim["evidence_ids"] == sorted(lim["evidence_ids"])


def test_unknown_or_misflagged_limitations_are_rejected():
    w = World()
    w.replace_evidence(ev_id("summary"), limitations=[{"code": "looks_like_construction", "blocking": False}])
    rejected(w, "unknown_limitation")
    w = World()
    w.replace_evidence(ev_id("summary"), limitations=[{"code": "thresholds_untuned", "blocking": True}])
    rejected(w, "limitation_blocking_mismatch")


def test_vocabulary_is_the_frozen_c4_c5_vocabulary():
    p = build(World()).packet
    assert p["vocabulary"] == VOCABULARY
    assert p["vocabulary"]["version"] == "analyst.vocab.v1"
    assert set(p["vocabulary"]["categories"]) == set(QUANTITIES["changed_area"].qualifiers or ())
    assert p["vocabulary"]["indices"] == {k: s.correlate for k, s in science.INDICES.items()}
    assert p["vocabulary"]["categories"]["other_significant"]["typical_correlate"] is None


FORBIDDEN_WORDS = r"\b(" + "|".join(
    [
        r"construct\w*", r"demoli\w*", r"deforest\w*", "logging", "mining", r"excavat\w*", r"burn\w*", r"flood\w*",
        "drought", r"farm\w*", r"harvest\w*", "military", "troops?", r"weapon\w*", r"target\w*", r"threat\w*",
        "building", r"vehicle\w*", "aircraft", r"intent\w*", r"deliberate\w*", "caused?", "because", "operator", "owner",
        "facility", "installation", "validated", "accurate", "accuracy",
    ]
) + r")\b"  # fmt: skip


def test_packet_text_contains_no_causal_activity_object_or_intent_vocabulary():
    for s in strings(build(World(n_events=6)).packet):
        hits = re.findall(FORBIDDEN_WORDS, s, flags=re.IGNORECASE)
        assert not hits, (s, hits)


def test_event_bands_are_copied_and_bands_elsewhere_rejected():
    w = World(n_events=2)
    w.replace_evidence(ev_id("event:2"), confidence_band="higher")
    p = build(w)
    assert entry(p, ev_id("event:2"))["confidence_band"] == "higher"
    assert entry(p, ev_id("event:1"))["confidence_band"] == "moderate"
    assert {e["confidence_band"] for e in p.packet["evidence"] if e["kind"] != "change_event"} == {"n/a"}
    w = World()
    w.replace_evidence(ev_id("event:1"), confidence_band="0.93")
    rejected(w, "confidence_band_invalid")
    w = World()
    w.replace_evidence(ev_id("summary"), confidence_band="higher")
    rejected(w, "confidence_band_invalid")


def test_packet_size_cap_is_enforced():
    w = World(n_events=20)
    long_note = "x" * 500
    for i in range(1, 21):
        w.replace_facts(ev_id(f"event:{i}"), category_note=long_note, confidence_band_note=long_note)
    big = [replace(m, measurement_id=ms_id(f"pad{i}"), quantity=f"pad.{i:05d}") for i, m in enumerate(w.measurements * 40)]
    w.measurements = w.measurements + big
    with pytest.raises(PacketError) as exc:
        build(w)
    assert exc.value.code == "packet_too_large"
