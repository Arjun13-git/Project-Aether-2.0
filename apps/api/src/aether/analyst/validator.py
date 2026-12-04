"""``analyst.validator.v2`` (C8A §6): staged, deterministic validation of one model response.

Inputs: the session's :class:`~aether.analyst.packet.AnalystPacket`, the provider ``finish_state`` and
the raw response text, plus an optional :class:`ScopeOracle` that only chooses among the four G2
diagnostic codes for an evidence ID that is not in the packet (all four are integrity failures, so the
oracle never changes the outcome or the class). The validator itself performs no database, network
or filesystem access and holds no state.

Execution order (C8A §6.2, normative):

====== ============================== ============================== ======================================
Stage  Rules                          Runs when                      After a failure in the stage
====== ============================== ============================== ======================================
A      P0                             always                         stop
B      S1, then S2                    A passed                       stop
C      S3                             B passed                       continue to D; skip E
D      I1, I2, I3, S4, G2, G5i        B passed (regardless of C)     continue to E only if C and D passed
E      G1, G3–G9 (G5 semantic part)   C and D passed                 —
====== ============================== ============================== ======================================

Stages C and D walk the parsed object together against the frozen field specification
(:mod:`aether.analyst.schema`): a value is inspected for integrity only if it is present and has the
JSON type its position requires; nothing is coerced. Every code belongs to exactly one class
(:data:`FAILURE_CLASS`); any integrity code makes the answer non-repairable (C8A §6.3).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Literal, Protocol

from pydantic import ValidationError

from aether.analyst import schema as sc
from aether.analyst.packet import AnalystPacket
from aether.analyst.versions import CONTRACT_VERSION, VALIDATOR_VERSION
from aether.domain.errors import InvariantViolation

FailureClass = Literal["integrity", "repairable"]

# C8A §6.3: every validator code belongs to exactly one class. No other code exists.
INTEGRITY_CODES: Final = frozenset(
    {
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
    }
)
REPAIRABLE_CODES: Final = frozenset(
    {
        "provider_truncated_output",
        "provider_incomplete_output",
        "output_too_large",
        "malformed_json",
        "schema_invalid",
        "claim_without_evidence",
        "evidence_kind_mismatch",
        "required_measurement_missing",
        "measurement_unavailable",
        "param_missing",
        "param_not_allowed",
        "index_not_available",
        "event_ref_invalid",
        "precondition_failed",
        "section_not_allowed",
        "section_limit_exceeded",
        "duplicate_claim",
        "missing_blocking_caveat",
        "caveat_not_in_packet",
        "missing_outcome_statement",
        "missing_truncation_notice",
        "truncation_notice_without_truncation",
    }
)
FAILURE_CLASS: Final[Mapping[str, FailureClass]] = {
    **{c: "integrity" for c in INTEGRITY_CODES},
    **{c: "repairable" for c in REPAIRABLE_CODES},
}
STAGES: Final = ("A", "B", "C", "D", "E")
RULE_ORDER: Final = ("P0", "S1", "S2", "S3", "I1", "I2", "I3", "S4", "G2", "G5i", "G1", "G3", "G4", "G5", "G6", "G7", "G8", "G9")
G2_CODES: Final = frozenset({"unknown_evidence", "out_of_run_evidence", "out_of_aoi_evidence", "not_in_packet"})

_EV_RE = re.compile(sc.EVIDENCE_ID_PATTERN)
_SHA_RE = re.compile(sc.PACKET_SHA256_PATTERN)


class ScopeOracle(Protocol):
    """Chooses the G2 diagnostic for an evidence ID that is well-formed but not in the packet.

    The orchestration layer supplies a read-only implementation; the validator never queries anything.
    Any return value outside the four G2 codes is treated as ``unknown_evidence`` (fail closed)."""

    def classify(self, evidence_id: str) -> str: ...


class _NoOracle:
    def classify(self, evidence_id: str) -> str:
        return "unknown_evidence"


@dataclass(frozen=True, order=True)
class Failure:
    stage: str
    rule: str
    code: str
    pointer: str  # RFC 6901 JSON pointer into the model output ("" = whole response)

    @property
    def failure_class(self) -> FailureClass:
        return FAILURE_CLASS[self.code]

    def to_dict(self) -> dict[str, str]:
        return {
            "stage": self.stage,
            "rule": self.rule,
            "code": self.code,
            "json_pointer": self.pointer,
            "class": self.failure_class,
        }


@dataclass(frozen=True)
class ValidationResult:
    validator_version: str
    passed: bool
    stages_run: tuple[str, ...]
    failures: tuple[Failure, ...]
    answer: sc.AnalystAnswer | None = field(default=None, compare=False)

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(sorted({f.code for f in self.failures}))

    @property
    def failure_class(self) -> FailureClass | None:
        if self.passed:
            return None
        return "integrity" if any(f.failure_class == "integrity" for f in self.failures) else "repairable"

    @property
    def repairable(self) -> bool:
        """C8A §6.3: eligible for the single repair attempt (the caller also checks the deadline and attempt)."""
        return self.failure_class == "repairable"

    def repair_errors(self) -> list[dict[str, str]]:
        """The only error information a repair prompt may carry: ``{code, json_pointer}`` (C8A §6.3 step 3)."""
        return [{"code": f.code, "json_pointer": f.pointer} for f in self.failures]

    def to_dict(self) -> dict[str, Any]:
        return {
            "validator_version": self.validator_version,
            "passed": self.passed,
            "failure_class": self.failure_class,
            "stages_run": list(self.stages_run),
            "failures": [f.to_dict() for f in self.failures],
        }


# --- packet view ------------------------------------------------------------------------------------------


class _Packet:
    def __init__(self, packet: AnalystPacket) -> None:
        body = packet.packet
        self.sha256 = packet.packet_sha256
        self.outcome: str | None = body["run"]["outcome"]
        self.completed = self.outcome == "completed"
        self.evidence: dict[str, Mapping[str, Any]] = {e["evidence_id"]: e for e in body["evidence"]}
        self.truncated: bool = body["events"]["selection"]["events_truncated"]
        self.limitation_codes = {lim["code"] for lim in body["limitations"]}
        self.blocking_codes = {lim["code"] for lim in body["limitations"] if lim["blocking"]}
        summaries = [e for e in body["evidence"] if e["kind"] == "change_summary"]
        self.summary: Mapping[str, Any] | None = summaries[0] if summaries else None

    def kind(self, ev_id: str) -> str | None:
        e = self.evidence.get(ev_id)
        return None if e is None else str(e["kind"])

    @staticmethod
    def measurement(entry: Mapping[str, Any], quantity: str, statistic: str) -> Mapping[str, Any] | None:
        for m in entry["measurements"]:
            if m["quantity"] == quantity and m["statistic"] == statistic:
                return m  # type: ignore[no-any-return]
        return None


# --- public entry point ---------------------------------------------------------------------------------------


def validate(packet: AnalystPacket, raw_text: str, finish_state: str, scope: ScopeOracle | None = None) -> ValidationResult:
    """Validate one model response against ``analyst.v2`` and the session packet (C8A §6)."""
    oracle: ScopeOracle = scope or _NoOracle()
    failures: list[Failure] = []
    stages: list[str] = []

    # Stage A — envelope (P0).
    stages.append("A")
    if finish_state != "stop":
        code = {"blocked": "provider_blocked", "max_tokens": "provider_truncated_output"}.get(
            finish_state, "provider_incomplete_output"
        )
        failures.append(Failure("A", "P0", code, ""))
        return _result(stages, failures)

    # Stage B — raw size (S1), then parse (S2).
    stages.append("B")
    if len(raw_text.encode("utf-8")) > sc.MAX_RAW_BYTES:
        failures.append(Failure("B", "S1", "output_too_large", ""))
        return _result(stages, failures)
    obj = _parse(raw_text)
    if obj is None:
        failures.append(Failure("B", "S2", "malformed_json", ""))
        return _result(stages, failures)

    # Stages C (S3) and D (integrity) over the same walk; D inspects only present, well-typed values.
    p = _Packet(packet)
    stages += ["C", "D"]
    walk = _Walk(p, oracle)
    walk.top(obj)
    failures += walk.failures
    c_ok = not any(f.stage == "C" for f in failures)
    d_ok = not any(f.stage == "D" for f in failures)

    answer: sc.AnalystAnswer | None = None
    if c_ok and d_ok:
        try:
            answer = sc.AnalystAnswer.model_validate(obj, strict=True)
        except ValidationError as exc:  # the walk and the Pydantic model must agree (tested)
            raise InvariantViolation("validator_schema_divergence", "staged walk accepted what the schema rejects") from exc
        stages.append("E")
        failures += _semantic(answer, p)
    return _result(stages, failures, answer)


def _result(stages: list[str], failures: list[Failure], answer: sc.AnalystAnswer | None = None) -> ValidationResult:
    ordered = tuple(sorted(set(failures), key=lambda f: (STAGES.index(f.stage), RULE_ORDER.index(f.rule), f.pointer, f.code)))
    passed = not ordered
    return ValidationResult(VALIDATOR_VERSION, passed, tuple(stages), ordered, answer if passed else None)


# --- stage B: strict JSON parse -------------------------------------------------------------------------------


class _Reject(Exception):
    pass


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Reject("duplicate key")
    return dict(pairs)


def _no_constants(token: str) -> Any:
    raise _Reject(f"non-standard token {token}")


def _parse(raw: str) -> dict[str, Any] | None:
    """Exactly one JSON object: no trailing content, duplicate keys, NaN/Infinity tokens or non-object root."""
    try:
        obj = json.loads(raw, object_pairs_hook=_no_duplicates, parse_constant=_no_constants)
    except (_Reject, ValueError, RecursionError):
        return None
    return obj if isinstance(obj, dict) else None


# --- stages C + D: structural walk with integrity checks on well-typed values ---------------------------


class _Walk:
    def __init__(self, p: _Packet, oracle: ScopeOracle) -> None:
        self.p, self.oracle = p, oracle
        self.failures: list[Failure] = []

    def s3(self, ptr: str) -> None:
        self.failures.append(Failure("C", "S3", "schema_invalid", ptr))

    def d(self, rule: str, code: str, ptr: str) -> None:
        self.failures.append(Failure("D", rule, code, ptr))

    def keys(self, obj: dict[str, Any], expected: tuple[str, ...], ptr: str) -> None:
        for k in expected:
            if k not in obj:
                self.s3(f"{ptr}/{_esc(k)}")
        for k in obj:
            if k not in expected:
                self.d("I1", "unknown_field", f"{ptr}/{_esc(k)}")

    def enum(
        self, value: Any, vocab: tuple[str, ...], ptr: str, *, nullable: bool, code: str = "value_outside_vocabulary"
    ) -> str | None:
        """Returns the value when it is a valid vocabulary string; records S3 for wrong types, I2 otherwise."""
        if value is None:
            if not nullable:
                self.s3(ptr)
            return None
        if not isinstance(value, str):
            self.s3(ptr)
            return None
        if value not in vocab:
            self.d("I2", code, ptr)
            return None
        return value

    def evidence_id(self, value: Any, ptr: str, *, nullable: bool) -> str | None:
        """Well-formed evidence ID (I3) that is also in the packet scope (G2); else ``None``."""
        if value is None:
            if not nullable:
                self.s3(ptr)
            return None
        if not isinstance(value, str):
            self.s3(ptr)
            return None
        if not _EV_RE.fullmatch(value):
            self.d("I3", "invalid_identifier", ptr)
            return None
        if value not in self.p.evidence:
            code = self.oracle.classify(value)
            self.d("G2", code if code in G2_CODES else "unknown_evidence", ptr)
            return None
        return value

    def array(self, value: Any, ptr: str, lo: int, hi: int) -> list[Any] | None:
        if not isinstance(value, list):
            self.s3(ptr)
            return None
        if not lo <= len(value) <= hi:
            self.s3(ptr)
        return value

    def top(self, obj: dict[str, Any]) -> None:
        self.keys(obj, sc.TOP_LEVEL_KEYS, "")
        if "contract" in obj:
            self.enum(obj["contract"], (CONTRACT_VERSION,), "/contract", nullable=False, code="contract_mismatch")
        if "packet_sha256" in obj:
            v = obj["packet_sha256"]
            if not isinstance(v, str):
                self.s3("/packet_sha256")
            elif not _SHA_RE.fullmatch(v):
                self.d("I3", "invalid_identifier", "/packet_sha256")
            elif v != self.p.sha256:
                self.d("S4", "packet_mismatch", "/packet_sha256")
        if "claims" in obj:
            claims = self.array(obj["claims"], "/claims", 1, sc.MAX_CLAIMS)
            for i, c in enumerate(claims or []):
                self.claim(c, f"/claims/{i}")
        if "caveat_codes" in obj:
            codes = self.array(obj["caveat_codes"], "/caveat_codes", 0, sc.MAX_CAVEATS)
            seen: set[str] = set()
            for i, c in enumerate(codes or []):
                if isinstance(c, str) and c in seen:
                    self.s3(f"/caveat_codes/{i}")
                self.enum(c, sc.CAVEAT_CODES, f"/caveat_codes/{i}", nullable=False)
                if isinstance(c, str):
                    seen.add(c)
        if "unanswered" in obj:
            items = self.array(obj["unanswered"], "/unanswered", 0, sc.MAX_UNANSWERED)
            topics: set[str] = set()
            for i, u in enumerate(items or []):
                ptr = f"/unanswered/{i}"
                if not isinstance(u, dict):
                    self.s3(ptr)
                    continue
                self.keys(u, sc.UNANSWERED_KEYS, ptr)
                if "topic" in u:
                    t = u["topic"]
                    if isinstance(t, str) and t in topics:
                        self.s3(f"{ptr}/topic")
                    self.enum(t, sc.TOPICS, f"{ptr}/topic", nullable=False)
                    if isinstance(t, str):
                        topics.add(t)
                if "reason_code" in u:
                    self.enum(u["reason_code"], sc.REASON_CODES, f"{ptr}/reason_code", nullable=False)

    def claim(self, c: Any, ptr: str) -> None:
        if not isinstance(c, dict):
            self.s3(ptr)
            return
        self.keys(c, sc.CLAIM_KEYS, ptr)
        get = c.get
        claim_type = (
            self.enum(get("claim_type"), sc.CLAIM_TYPES, f"{ptr}/claim_type", nullable=False) if "claim_type" in c else None
        )
        if "section" in c:
            self.enum(c["section"], sc.SECTIONS, f"{ptr}/section", nullable=False)
        if "evidence_ids" in c:
            ids = self.array(c["evidence_ids"], f"{ptr}/evidence_ids", 1, sc.MAX_EVIDENCE_PER_CLAIM)
            seen: set[str] = set()
            for j, e in enumerate(ids or []):
                if isinstance(e, str) and e in seen:
                    self.s3(f"{ptr}/evidence_ids/{j}")
                self.evidence_id(e, f"{ptr}/evidence_ids/{j}", nullable=False)
                if isinstance(e, str):
                    seen.add(e)
        event_id = (
            self.evidence_id(get("event_evidence_id"), f"{ptr}/event_evidence_id", nullable=True)
            if "event_evidence_id" in c
            else None
        )
        category = self.enum(get("category"), sc.CATEGORIES, f"{ptr}/category", nullable=True) if "category" in c else None
        if "index" in c:
            self.enum(c["index"], sc.INDICES, f"{ptr}/index", nullable=True)
        if "statistic" in c:
            self.enum(c["statistic"], sc.STATISTICS, f"{ptr}/statistic", nullable=True)
        if "period" in c:
            self.enum(c["period"], sc.PERIODS, f"{ptr}/period", nullable=True)
        # G5i (integrity): category override of a packet event; unsupported largest-category comparison.
        stored = self.p.evidence[event_id]["facts"].get("category") if event_id is not None else None
        if event_id is not None and category is not None and self.p.kind(event_id) == "change_event" and stored != category:
            self.d("G5i", "category_mismatch", f"{ptr}/category")
        summary = self.p.summary
        if (
            claim_type == "largest_category"
            and category is not None
            and summary is not None
            and not _strict_largest(summary, category)
        ):
            self.d("G5i", "comparison_not_supported", f"{ptr}/category")


def _area(summary: Mapping[str, Any], category: str) -> float | None:
    m = _Packet.measurement(summary, f"changed_area.{category}", "value")
    return None if m is None or m["status"] != "available" else float(m["value"])


def _strict_largest(summary: Mapping[str, Any], category: str) -> bool:
    own = _area(summary, category)
    if own is None:
        return False
    others = [a for c in sc.CATEGORIES if c != category and (a := _area(summary, c)) is not None]
    return all(own > a for a in others)


def _esc(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


# --- stage E: semantic pass on the typed answer ------------------------------------------------------------


@dataclass(frozen=True)
class _Spec:
    kind: Literal["measurement", "metadata", "interpretation"]
    sections: frozenset[str]
    params: frozenset[str]  # required non-null params; every other param must be null
    ev: Callable[[sc.Claim, _Packet], bool] | None  # G3: cited evidence satisfies the Ev column
    measurements: Callable[[sc.Claim, _Packet], Iterator[tuple[tuple[str, str], ...]]] | None  # G4 alternatives
    completed_only: bool = False
    needs_available: bool = False


def _cited(c: sc.Claim, p: _Packet) -> list[Mapping[str, Any]]:
    return [p.evidence[e] for e in c.evidence_ids if e in p.evidence]


def _kinds(*kinds: str) -> Callable[[sc.Claim, _Packet], bool]:
    return lambda c, p: any(e["kind"] in kinds for e in _cited(c, p))


def _index_ev(period_of: Callable[[sc.Claim], str | None]) -> Callable[[sc.Claim, _Packet], bool]:
    return lambda c, p: any(
        e["kind"] == "index_statistic" and e["period"] == period_of(c) and e["index"] == c.index for e in _cited(c, p)
    )


def _need(*pairs: tuple[str, str]) -> Callable[[sc.Claim, _Packet], Iterator[tuple[tuple[str, str], ...]]]:
    def gen(c: sc.Claim, p: _Packet) -> Iterator[tuple[tuple[str, str], ...]]:
        yield tuple((q.format(c=c), s.format(c=c)) for q, s in pairs)

    return gen


def _coreg_residual(c: sc.Claim, p: _Packet) -> Iterator[tuple[tuple[str, str], ...]]:
    """The residual is rendered when the check ran to a result (ok / failed); not otherwise (C8A §5.3)."""
    ran = any(e["kind"] == "coregistration_check" and e["facts"].get("status") in ("ok", "failed") for e in _cited(c, p))
    yield (("coreg_residual", "value"),) if ran else ()


EVENT = frozenset({"event"})
SUM_FIND = frozenset({"summary", "finding"})
FIND = frozenset({"finding"})
SUM = frozenset({"summary"})

CATALOGUE: Final[Mapping[str, _Spec]] = {
    "run_outcome": _Spec("metadata", SUM, frozenset(), _kinds("coverage_statistic", "change_summary"), None),
    "run_not_compared": _Spec("metadata", SUM, frozenset(), _kinds("coverage_statistic", "coregistration_check"), None),
    "periods_compared": _Spec("metadata", SUM_FIND, frozenset(), _kinds("coverage_statistic"), None),
    "observations_usable": _Spec(
        "measurement", FIND, frozenset(), None, _need(("observations_usable.a", "count"), ("observations_usable.b", "count"))
    ),
    "joint_coverage": _Spec("measurement", FIND, frozenset(), None, _need(("joint_coverage", "fraction"))),
    "coregistration_result": _Spec("metadata", FIND, frozenset(), _kinds("coregistration_check"), _coreg_residual),
    "reference_mode": _Spec("metadata", FIND, frozenset(), _kinds("change_summary"), None, completed_only=True),
    "change_event_count": _Spec(
        "measurement",
        SUM_FIND,
        frozenset(),
        _kinds("change_summary"),
        _need(("change_event_count", "count")),
        completed_only=True,
    ),
    "change_extent_total": _Spec(
        "measurement",
        SUM_FIND,
        frozenset(),
        _kinds("change_summary"),
        _need(("changed_area", "value"), ("changed_fraction", "fraction")),
        completed_only=True,
    ),
    "change_extent_category": _Spec(
        "measurement",
        SUM_FIND,
        frozenset({"category"}),
        _kinds("change_summary"),
        _need(
            ("change_event_count.{c.category}", "count"),
            ("changed_area.{c.category}", "value"),
            ("changed_fraction.{c.category}", "fraction"),
        ),
        completed_only=True,
    ),
    "largest_category": _Spec(
        "measurement",
        SUM_FIND,
        frozenset({"category"}),
        _kinds("change_summary"),
        _need(("changed_area.{c.category}", "value")),
        completed_only=True,
        needs_available=True,
    ),
    "index_delta_statistic": _Spec(
        "measurement",
        FIND,
        frozenset({"index", "statistic"}),
        _index_ev(lambda c: "delta"),
        _need(("index_delta.{c.index}", "{c.statistic}"), ("index_delta_support.{c.index}", "fraction")),
        completed_only=True,
    ),
    "index_period_statistic": _Spec(
        "measurement",
        FIND,
        frozenset({"index", "statistic", "period"}),
        _index_ev(lambda c: c.period),
        _need(("index.{c.index}", "{c.statistic}"), ("index_support.{c.index}", "fraction")),
    ),
    "event_summary": _Spec(
        "measurement", EVENT, frozenset({"event_evidence_id"}), _kinds("change_event"), _need(("event_area", "value"))
    ),
    "event_correlate": _Spec(
        "interpretation", EVENT, frozenset({"event_evidence_id", "category"}), _kinds("change_event"), None, needs_available=True
    ),
    "event_index_change": _Spec(
        "measurement",
        EVENT,
        frozenset({"event_evidence_id", "index"}),
        _kinds("change_event"),
        _need(("event_median_delta.{c.index}", "median")),
    ),
    "event_boundary": _Spec("metadata", EVENT, frozenset({"event_evidence_id"}), _kinds("change_event"), None),
}
PARAMS: Final = ("event_evidence_id", "category", "index", "statistic", "period")
CHANGE_INDICES: Final = frozenset({"ndvi", "mndwi", "ndbi"})  # C-06: NDWI has no delta
SECTION_LIMITS: Final = {"summary": 5, "finding": 15, "event": 30}
PER_EVENT_LIMIT: Final = 6
assert set(CATALOGUE) == set(sc.CLAIM_TYPES)


def _semantic(answer: sc.AnalystAnswer, p: _Packet) -> list[Failure]:
    out: list[Failure] = []

    def e(rule: str, code: str, ptr: str) -> None:
        out.append(Failure("E", rule, code, ptr))

    seen: set[tuple[Any, ...]] = set()
    per_section: Counter[str] = Counter()
    per_event: Counter[str] = Counter()
    for i, c in enumerate(answer.claims):
        ptr = f"/claims/{i}"
        spec = CATALOGUE[c.claim_type]
        # G1 (defence in depth; S3 already bounds evidence_ids to 1–4).
        if not c.evidence_ids:
            e("G1", "claim_without_evidence", f"{ptr}/evidence_ids")
        # G5: params.
        params_ok = True
        for name in PARAMS:
            value = getattr(c, name)
            if name in spec.params and value is None:
                e("G5", "param_missing", f"{ptr}/{name}")
                params_ok = False
            elif name not in spec.params and value is not None:
                e("G5", "param_not_allowed", f"{ptr}/{name}")
        if (
            c.claim_type in ("index_delta_statistic", "event_index_change")
            and c.index is not None
            and c.index not in CHANGE_INDICES
        ):
            e("G5", "index_not_available", f"{ptr}/index")
            params_ok = False
        if "event_evidence_id" in spec.params and c.event_evidence_id is not None:
            if c.event_evidence_id not in c.evidence_ids or p.kind(c.event_evidence_id) != "change_event":
                e("G5", "event_ref_invalid", f"{ptr}/event_evidence_id")
                params_ok = False
            elif (
                c.claim_type == "event_boundary"
                and p.evidence[c.event_evidence_id]["facts"].get("touches_aoi_boundary") is not True
            ):
                e("G5", "precondition_failed", f"{ptr}/claim_type")
        if c.claim_type == "run_not_compared" and p.completed:
            e("G5", "precondition_failed", f"{ptr}/claim_type")
        # G3 / G4 (only when the parameters they depend on are usable; on a run without a comparison a
        # completed-only claim is reported once, by G9).
        applicable = params_ok and not (spec.completed_only and not p.completed)
        kinds_ok = spec.ev is None or spec.ev(c, p)
        if applicable and not kinds_ok:
            e("G3", "evidence_kind_mismatch", f"{ptr}/evidence_ids")
        if applicable and kinds_ok and spec.measurements is not None:  # G4 reads the evidence G3 accepted
            _g4(c, spec, p, ptr, e)
        # G6: sections and duplicates.
        if c.section not in spec.sections:
            e("G6", "section_not_allowed", f"{ptr}/section")
        per_section[c.section] += 1
        if c.section == "event" and c.event_evidence_id is not None:
            per_event[c.event_evidence_id] += 1
        key = (c.claim_type, *(getattr(c, n) for n in PARAMS))
        if key in seen:
            e("G6", "duplicate_claim", ptr)
        seen.add(key)
        # G9: completed-only types on runs without a comparison.
        if spec.completed_only and not p.completed:
            e("G9", "precondition_failed", f"{ptr}/claim_type")
    for section, limit in SECTION_LIMITS.items():
        if per_section[section] > limit:
            e("G6", "section_limit_exceeded", "/claims")
    if any(n > PER_EVENT_LIMIT for n in per_event.values()):
        e("G6", "section_limit_exceeded", "/claims")
    # G7: caveats.
    listed = set(answer.caveat_codes)
    for code in sorted(p.blocking_codes - listed):
        e("G7", "missing_blocking_caveat", f"/caveat_codes#{code}")
    for i, code in enumerate(answer.caveat_codes):
        if code not in p.limitation_codes:
            e("G7", "caveat_not_in_packet", f"/caveat_codes/{i}")
    # G8: truncation notice iff truncated.
    notice = any(u.topic == "events_not_in_packet" for u in answer.unanswered)
    if p.truncated and not notice:
        e("G8", "missing_truncation_notice", "/unanswered")
    if notice and not p.truncated:
        e("G8", "truncation_notice_without_truncation", "/unanswered")
    # G9: outcome statement in the summary.
    if not any(c.section == "summary" and c.claim_type in ("run_outcome", "run_not_compared") for c in answer.claims):
        e("G9", "missing_outcome_statement", "/claims")
    return out


def _g4(c: sc.Claim, spec: _Spec, p: _Packet, ptr: str, e: Callable[[str, str, str], None]) -> None:
    assert spec.measurements is not None
    # Event claims read their own event's measurements; other claims any cited evidence.
    candidates = [p.evidence[c.event_evidence_id]] if c.event_evidence_id is not None else _cited(c, p)
    for needed in spec.measurements(c, p):
        if not needed:
            continue
        holders = [ev for ev in candidates if all(_Packet.measurement(ev, q, s) is not None for q, s in needed)]
        if not holders:
            e("G4", "required_measurement_missing", f"{ptr}/evidence_ids")
            return
        if spec.needs_available and not any(
            all((m := _Packet.measurement(ev, q, s)) is not None and m["status"] == "available" for q, s in needed)
            for ev in holders
        ):
            e("G4", "measurement_unavailable", f"{ptr}/evidence_ids")
