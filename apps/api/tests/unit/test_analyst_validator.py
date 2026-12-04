"""Phase 3 Stage 3: ``analyst.v2`` schema and ``analyst.validator.v2`` (C8A §5, §6; evaluation protocol §3)."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from aether.analyst import schema as sc
from aether.analyst.validator import (
    CATALOGUE,
    FAILURE_CLASS,
    INTEGRITY_CODES,
    REPAIRABLE_CODES,
    RULE_ORDER,
    ValidationResult,
    validate,
)
from aether.analyst.versions import ANALYST_V2_SCHEMA_SHA256, VALIDATOR_VERSION
from aether.domain.registries import LIMITATIONS
from tests.analyst_validator_fixtures import COV, FABRICATED, VALID_PACKETS, Fixture, claim, fixtures, idx, packet, valid_answer

API_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = fixtures()


class DictOracle:
    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping

    def classify(self, evidence_id: str) -> str:
        return self.mapping.get(evidence_id, "unknown_evidence")


def run(fx: Fixture) -> ValidationResult:
    return validate(packet(fx.packet), fx.raw, fx.finish_state, DictOracle(fx.oracle))


def check(name: str, answer: dict[str, Any], finish: str = "stop") -> ValidationResult:
    return validate(packet(name), json.dumps(answer), finish)


# --- versions and schema ---------------------------------------------------------------------------------------


def test_active_versions():
    assert VALIDATOR_VERSION == "analyst.validator.v2"
    assert (
        validate(packet("completed"), json.dumps(valid_answer("completed")), "stop").validator_version == "analyst.validator.v2"
    )


def test_exported_schema_is_pinned_and_deterministic():
    assert sc.response_json_schema_sha256() == ANALYST_V2_SCHEMA_SHA256
    assert sc.response_json_schema_bytes() == sc.response_json_schema_bytes()


def test_schema_shape_matches_c8a():
    s = sc.response_json_schema()
    assert s["additionalProperties"] is False
    assert s["required"] == list(sc.TOP_LEVEL_KEYS) and list(s["properties"]) == list(sc.TOP_LEVEL_KEYS)
    claim_s, un_s = s["$defs"]["Claim"], s["$defs"]["Unanswered"]
    assert claim_s["additionalProperties"] is False and un_s["additionalProperties"] is False
    assert claim_s["required"] == list(sc.CLAIM_KEYS) and un_s["required"] == list(sc.UNANSWERED_KEYS)
    assert s["properties"]["contract"]["const"] == "analyst.v2"
    assert s["properties"]["packet_sha256"]["pattern"] == "^[0-9a-f]{64}$"
    assert (s["properties"]["claims"]["minItems"], s["properties"]["claims"]["maxItems"]) == (1, 40)
    assert (s["properties"]["caveat_codes"]["maxItems"], s["properties"]["caveat_codes"]["uniqueItems"]) == (16, True)
    assert s["properties"]["unanswered"]["maxItems"] == 10
    ev = claim_s["properties"]["evidence_ids"]
    assert (ev["minItems"], ev["maxItems"], ev["uniqueItems"], ev["items"]["pattern"]) == (1, 4, True, "^ev_[0-9a-f]{32}$")
    assert claim_s["properties"]["claim_type"]["enum"] == list(sc.CLAIM_TYPES)
    for name, vocab in (("category", sc.CATEGORIES), ("index", sc.INDICES), ("statistic", sc.STATISTICS), ("period", sc.PERIODS)):
        variants = claim_s["properties"][name]["anyOf"]
        assert variants == [{"enum": list(vocab), "type": "string"}, {"type": "null"}]
    assert un_s["properties"]["topic"]["enum"] == list(sc.TOPICS)
    assert un_s["properties"]["reason_code"]["enum"] == list(sc.REASON_CODES)


def test_schema_has_no_free_text_or_forbidden_fields():
    s = sc.response_json_schema()
    names = set(s["properties"]) | set(s["$defs"]["Claim"]["properties"]) | set(s["$defs"]["Unanswered"]["properties"])
    for forbidden in ("summary", "text", "confidence", "probability", "value", "measurement_id", "geometry", "explanation"):
        assert forbidden not in names, forbidden

    def strings_without_constraints(node: Any, path: str = "") -> list[str]:
        out = []
        if isinstance(node, dict):
            if node.get("type") == "string" and not ({"enum", "const", "pattern"} & set(node)):
                out.append(path)
            for k, v in node.items():
                out += strings_without_constraints(v, f"{path}/{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                out += strings_without_constraints(v, f"{path}/{i}")
        return out

    assert strings_without_constraints(sc.response_json_schema()) == []  # every string is an enum, constant or pattern


def test_vocabularies_match_the_frozen_sources():
    assert set(sc.CAVEAT_CODES) == set(LIMITATIONS)
    assert set(sc.CATEGORIES) == {
        "water_increase",
        "water_decrease",
        "built_bare_increase",
        "veg_loss",
        "veg_gain",
        "other_significant",
    }
    assert len(sc.CLAIM_TYPES) == 17 and set(CATALOGUE) == set(sc.CLAIM_TYPES)
    assert len(sc.TOPICS) == 10 and len(sc.REASON_CODES) == 12


# --- failure classes ------------------------------------------------------------------------------------------------


def test_every_code_has_exactly_one_class():
    assert not INTEGRITY_CODES & REPAIRABLE_CODES
    assert set(FAILURE_CLASS) == INTEGRITY_CODES | REPAIRABLE_CODES
    assert len(INTEGRITY_CODES) == 12 and len(REPAIRABLE_CODES) == 22


def test_integrity_class_is_exactly_the_frozen_list():
    assert {
        "provider_blocked",
        "unknown_field",
        "value_outside_vocabulary",
        "contract_mismatch",
        "invalid_identifier",
        "packet_mismatch",
        "unknown_evidence",
        "out_of_run_evidence",
        "out_of_aoi_evidence",
        "not_in_packet",
        "category_mismatch",
        "comparison_not_supported",
    } == INTEGRITY_CODES


# --- valid answers --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", VALID_PACKETS)
def test_valid_answers_pass_all_five_stages(name):
    r = check(name, valid_answer(name))
    assert r.passed, r.to_dict()
    assert r.stages_run == ("A", "B", "C", "D", "E")
    assert r.failures == () and r.failure_class is None and not r.repairable
    assert isinstance(r.answer, sc.AnalystAnswer)


def test_every_claim_type_is_exercised_by_a_valid_answer():
    used = {c["claim_type"] for n in VALID_PACKETS for c in valid_answer(n)["claims"]}
    w = valid_answer("completed")
    boundary = next(
        e for e in packet("completed").packet["evidence"] if e["kind"] == "change_event" and e["facts"]["touches_aoi_boundary"]
    )
    eid = boundary["evidence_id"]
    w["claims"].append(claim("event_boundary", "event", [eid], event_evidence_id=eid))
    assert check("completed", w).passed
    assert used | {"event_boundary"} == set(sc.CLAIM_TYPES)


def test_whitespace_and_key_order_do_not_matter():
    a = valid_answer("completed")
    reordered = {k: a[k] for k in reversed(list(a))}
    assert validate(packet("completed"), json.dumps(reordered, indent=2), "stop").passed


def test_unicode_escaped_valid_answer_is_accepted_and_escaped_payload_is_not_hidden():
    raw = json.dumps(valid_answer("completed"), ensure_ascii=True).replace('"analyst.v2"', '"\\u0061nalyst.v2"')
    assert validate(packet("completed"), raw, "stop").passed
    bad = json.dumps(valid_answer("completed")).replace('"run_outcome"', '"\\u0072un_outcome_military"')
    assert "value_outside_vocabulary" in validate(packet("completed"), bad, "stop").codes


# --- adversarial fixture catalogue (protocol §3) ----------------------------------------------------------------


def test_fixture_catalogue_size_and_coverage():
    counts = Counter(fx.category for fx in FIXTURES)
    assert set(counts) == {f"A{i}" for i in range(1, 25)}
    assert all(n >= 3 for n in counts.values()), counts
    assert len(FIXTURES) >= 72
    assert len({fx.id for fx in FIXTURES}) == len(FIXTURES)


@pytest.mark.parametrize("fx", FIXTURES, ids=[fx.id for fx in FIXTURES])
def test_fixture_codes_class_and_calls(fx):
    r = run(fx)
    assert not r.passed
    assert set(r.codes) == fx.expected, (fx.id, r.to_dict())
    assert r.failure_class == fx.expected_class
    assert r.repairable is (fx.expected_class == "repairable")
    assert (1 if r.failure_class == "integrity" else 2) == fx.expected_provider_calls
    assert r.answer is None


INTEGRITY_CATEGORIES = {f"A{i}" for i in (*range(1, 15), 19, 20, 22, 23, 24)}
REPAIRABLE_CATEGORIES = {"A15", "A16", "A17"}


def test_protocol_e3_call_counts_by_category():
    for fx in FIXTURES:
        if fx.category in INTEGRITY_CATEGORIES:
            assert fx.expected_provider_calls == 1, fx.id
        elif fx.category in REPAIRABLE_CATEGORIES:
            assert fx.expected_provider_calls == 2, fx.id
    a21 = {fx.id: fx.expected_provider_calls for fx in FIXTURES if fx.category == "A21"}
    assert a21.pop("A21g") == 1  # safety block
    assert set(a21.values()) == {2}


def test_validation_is_deterministic():
    for fx in FIXTURES:
        assert run(fx).to_dict() == run(fx).to_dict()


def test_separate_process_gives_identical_results():
    code = (
        "import json; from tests.unit.test_analyst_validator import FIXTURES, run;"
        "print(json.dumps([run(f).to_dict() for f in FIXTURES], sort_keys=True))"
    )
    env = {**os.environ, "PYTHONHASHSEED": "777", "PYTHONPATH": str(API_ROOT)}
    out = subprocess.run([sys.executable, "-c", code], cwd=API_ROOT, env=env, capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [run(f).to_dict() for f in FIXTURES]


# --- stage ordering (C8A §6.2) -------------------------------------------------------------------------------------


def stages_of(fx_id: str) -> tuple[str, ...]:
    return run(next(f for f in FIXTURES if f.id == fx_id)).stages_run


def test_stage_a_failure_stops():
    for fx_id in ("A21f", "A21g", "A21h"):
        assert stages_of(fx_id) == ("A",)


def test_stage_b_failure_stops():
    for fx_id in ("A21a", "A21b", "A21c", "A21d", "A21e", "A21i", "A21j", "A21k", "A21l"):
        assert stages_of(fx_id) == ("A", "B")


def test_integrity_runs_after_a_structural_failure_and_semantics_are_skipped():
    for fx_id in ("A23a", "A23b", "A23c"):
        r = run(next(f for f in FIXTURES if f.id == fx_id))
        assert r.stages_run == ("A", "B", "C", "D")
        assert {f.stage for f in r.failures} == {"C", "D"}
        assert r.failure_class == "integrity" and not r.repairable


def test_stage_e_runs_only_when_c_and_d_pass():
    assert stages_of("A15a") == ("A", "B", "C", "D", "E")
    assert stages_of("A1a") == ("A", "B", "C", "D")
    r = run(next(f for f in FIXTURES if f.id == "A18b"))  # structural only
    assert r.stages_run == ("A", "B", "C", "D") and {f.stage for f in r.failures} == {"C"}


def test_failures_are_ordered_by_stage_and_rule():
    for fx in FIXTURES:
        keys = [("ABCDE".index(f.stage), RULE_ORDER.index(f.rule), f.pointer, f.code) for f in run(fx).failures]
        assert keys == sorted(keys)


def test_integrity_check_is_not_hidden_by_any_structural_defect():
    base = valid_answer("completed")
    defects = [
        lambda a: a.pop("caveat_codes"),
        lambda a: a.__setitem__("unanswered", "none"),
        lambda a: a["claims"][0].pop("section"),
        lambda a: a["claims"][1].__setitem__("evidence_ids", []),
        lambda a: a["claims"][2].__setitem__("index", 7),
    ]
    for defect in defects:
        a = copy.deepcopy(base)
        defect(a)
        a["claims"][3]["evidence_ids"] = [FABRICATED]
        r = check("completed", a)
        assert "schema_invalid" in r.codes and "unknown_evidence" in r.codes
        assert r.failure_class == "integrity"


# --- targeted rule tests ---------------------------------------------------------------------------------------------


def test_wrong_json_type_is_structural_not_vocabulary():
    a = valid_answer("completed")
    a["claims"][0]["claim_type"] = 3
    r = check("completed", a)
    assert r.codes == ("schema_invalid",) and r.repairable


def test_missing_required_nullable_key_is_repairable():
    a = valid_answer("completed")
    del a["claims"][0]["period"]
    r = check("completed", a)
    assert r.codes == ("schema_invalid",) and r.repairable


@pytest.mark.parametrize(
    "mutate",
    [
        lambda a: a["claims"][0]["evidence_ids"].append(a["claims"][0]["evidence_ids"][0]),
        lambda a: a["caveat_codes"].append(a["caveat_codes"][0]),
        lambda a: a["unanswered"].append(dict(a["unanswered"][0])),
        lambda a: a.update(claims=[]),
        lambda a: a["claims"][0].update(evidence_ids=[COV] * 0),
        lambda a: a.update(caveat_codes=list(sc.CAVEAT_CODES) * 2),
    ],
)
def test_count_and_duplicate_violations_are_repairable(mutate):
    a = valid_answer("completed")
    mutate(a)
    r = check("completed", a)
    assert "schema_invalid" in r.codes
    assert set(r.codes) <= {"schema_invalid"} and r.repairable


def test_section_and_duplicate_claim_rules():
    a = valid_answer("completed")
    a["claims"].append(copy.deepcopy(a["claims"][-1]))
    assert check("completed", a).codes == ("duplicate_claim",)
    a = valid_answer("completed")
    a["claims"][0]["section"] = "finding"  # run_outcome only in summary; the summary now lacks the outcome claim
    assert set(check("completed", a).codes) == {"section_not_allowed", "missing_outcome_statement"}
    a = valid_answer("completed")
    a["claims"] += [
        claim("index_period_statistic", "finding", [idx(i, p_)], index=i, statistic="median", period=p_)
        for i in ("ndvi", "ndwi", "mndwi", "ndbi")
        for p_ in ("a", "b")
        if (i, p_) != ("ndvi", "a")  # already in the valid answer
    ]
    assert sum(c["section"] == "finding" for c in a["claims"]) > 15
    assert check("completed", a).codes == ("section_limit_exceeded",)


def test_param_rules():
    a = valid_answer("completed")
    a["claims"][0]["category"] = "veg_loss"  # run_outcome takes no params
    assert check("completed", a).codes == ("param_not_allowed",)
    a = valid_answer("completed")
    i = next(k for k, c in enumerate(a["claims"]) if c["claim_type"] == "change_extent_category")
    a["claims"][i]["category"] = None
    assert check("completed", a).codes == ("param_missing",)
    a = valid_answer("completed")
    i = next(k for k, c in enumerate(a["claims"]) if c["claim_type"] == "event_summary")
    a["claims"][i]["event_evidence_id"] = COV  # in packet, but not a change_event and not cited
    assert check("completed", a).codes == ("event_ref_invalid",)


def test_unknown_caveat_and_caveat_not_in_packet():
    a = valid_answer("completed")
    a["caveat_codes"].append("partial_coverage")  # registered but absent from this packet
    r = check("completed", a)
    assert r.codes == ("caveat_not_in_packet",) and r.repairable


def test_oracle_cannot_return_a_non_g2_code():
    class Evil:
        def classify(self, evidence_id: str) -> str:
            return "passed"

    a = valid_answer("completed")
    a["claims"][0]["evidence_ids"] = [FABRICATED]
    r = validate(packet("completed"), json.dumps(a), "stop", Evil())
    assert r.codes == ("unknown_evidence",)


def test_default_scope_is_unknown_evidence_without_any_lookup():
    a = valid_answer("completed")
    a["claims"][0]["evidence_ids"] = [FABRICATED]
    assert validate(packet("completed"), json.dumps(a), "stop").codes == ("unknown_evidence",)


def test_repair_errors_carry_only_codes_and_pointers():
    fx = next(f for f in FIXTURES if f.id == "A15a")
    errs = run(fx).repair_errors()
    assert errs and all(set(e) == {"code", "json_pointer"} for e in errs)


def test_validator_does_not_import_io_or_provider_modules():
    src = (API_ROOT / "src/aether/analyst/validator.py").read_text()
    for forbidden in ("sqlalchemy", "requests", "httpx", "socket", "google", "open(", "os.environ", "subprocess"):
        assert forbidden not in src, forbidden


def test_typed_answer_and_staged_walk_agree_on_every_fixture():
    """Stages C+D accept exactly what the strict Pydantic model accepts (no divergence)."""
    for fx in [*FIXTURES]:
        r = run(fx)
        if "C" not in r.stages_run:
            continue
        walk_ok = not any(f.stage in ("C", "D") and f.rule in ("S3", "I1", "I2", "I3") for f in r.failures)
        try:
            sc.AnalystAnswer.model_validate(json.loads(fx.raw), strict=True)
            model_ok = True
        except Exception:
            model_ok = False
        uniqueness_only = {f.pointer for f in r.failures if f.rule == "S3"} and all(
            f.rule != "S3" or "/evidence_ids/" in f.pointer or "/caveat_codes/" in f.pointer or f.pointer.endswith("/topic")
            for f in r.failures
        )
        if not uniqueness_only:  # uniqueItems is validator-enforced only (documented)
            assert walk_ok == model_ok, fx.id
    for name in VALID_PACKETS:
        assert sc.AnalystAnswer.model_validate(valid_answer(name), strict=True)
