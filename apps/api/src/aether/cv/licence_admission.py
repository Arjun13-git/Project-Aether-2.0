"""NAIP licence admission record, ``cv.licence_admission.v1`` (condition S-L1; docs/cv/CV-LICENCE-ADMISSION-CONTRACT.md).

The record states, per operation, what Aether may do with NAIP imagery reached through Planetary Computer, and on
what basis. It keeps three categories apart and never merges them:

- ``source_fact``: what USDA or Microsoft state, backed by quoted evidence;
- ``project_interpretation``: what Aether concludes from those facts (not a statement by the rights holder);
- ``project_policy``: what Aether chooses to allow or forbid regardless of the underlying rights.

The record is not a legal opinion. :func:`parse_licence_admission` fails closed: any missing, extra, malformed,
inconsistent or secret-bearing field refuses the whole record with ``licence_not_admitted``.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from datetime import date
from typing import Any, Final
from urllib.parse import urlsplit

from aether.cv import versions as V
from aether.cv.annotation import DatasetError

LICENCE_ADMISSION_VERSION: Final = "cv.licence_admission.v1"
CONDITION: Final = "S-L1"

STATUSES: Final = (
    "allowed",
    "not_allowed",
    "restricted",
    "allowed_by_project_interpretation",
    "allowed_by_project_policy",
    "not_allowed_by_project_policy",
)
BASES: Final = ("source_fact", "project_interpretation", "project_policy")
# A status names its basis; the record must say the same thing twice, so one cannot drift from the other.
_STATUS_BASIS: Final = {
    "allowed": "source_fact",
    "not_allowed": "source_fact",
    "restricted": "source_fact",
    "allowed_by_project_interpretation": "project_interpretation",
    "allowed_by_project_policy": "project_policy",
    "not_allowed_by_project_policy": "project_policy",
}
OPERATIONS: Final = ("local_processing", "annotation", "training", "derived_weights", "evaluation")
REDISTRIBUTION_ITEMS: Final = ("original_imagery", "annotations", "model_weights", "metrics", "sas_tokens")
HOST_TERMS_STATUS: Final = "preview_service_accepted_with_risk"
DECISIONS: Final = ("accepted",)

_KEYS: Final = frozenset(
    {
        "version",
        "condition",
        "dataset",
        "provider",
        "access_path",
        "source_identifier",
        "licence_statement",
        "permissions",
        "attribution",
        "restrictions",
        "residual_uncertainties",
        "host_terms_reviewed",
        "decision",
        "decision_owner",
        "date",
        "evidence",
        "not_a_legal_opinion",
    }
)
_PERMISSION_KEYS: Final = frozenset({"status", "basis", "evidence", "note"})
_EVIDENCE_KEYS: Final = frozenset({"id", "source", "url", "quote", "retrieved", "sha256", "hash_note"})
_ACCESS_KEYS: Final = frozenset(
    {"catalogue", "collection", "asset", "blob_host", "token_endpoint", "token_mechanism", "read_mode", "retention"}
)
_HOST_KEYS: Final = frozenset({"terms_url", "title", "last_updated", "status", "limitations"})
_ATTRIBUTION_KEYS: Final = frozenset({"credit_requested", "credit_evidence", "display_string"})
_STATEMENT_KEYS: Final = frozenset({"source_fact", "project_interpretation"})

_SHA256: Final = re.compile(r"^[0-9a-f]{64}$")
_ID: Final = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
# Anything that looks like an Azure SAS token, a signed URL or a credential refuses the record (S-L5).
_SECRET: Final = re.compile(
    r"(?i)(?:[?&]|^|\b)(?:sig|skoid|sktid|ske|skt|sks|skv|sp|sv|se|sr|spr|st)=[^\s&\"]+&"
    r"|\bsig=[A-Za-z0-9%+/=]{16,}"
    r"|AccountKey=|SharedAccessSignature=|AZURE_STORAGE_(?:SAS_TOKEN|ACCOUNT_KEY)\s*="
    r"|\bBearer\s+[A-Za-z0-9._-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)


def _bad(msg: str) -> DatasetError:
    return DatasetError("licence_not_admitted", f"S-L1 ({LICENCE_ADMISSION_VERSION}): {msg}")


def _text(v: Any, what: str) -> str:
    if not isinstance(v, str) or not v.strip():
        raise _bad(f"{what} must be non-blank text")
    return v


def _obj(v: Any, keys: frozenset[str], what: str) -> Mapping[str, Any]:
    if not isinstance(v, dict) or set(v) != keys:
        raise _bad(f"{what} must have exactly the keys {sorted(keys)}")
    return v


def _url(v: Any, what: str) -> str:
    """https, a host, no credentials, no query string, no fragment: a public page, never a signed URL."""
    u = urlsplit(_text(v, what))
    if u.scheme != "https" or not u.hostname or u.username or u.password or u.query or u.fragment:
        raise _bad(f"{what} must be a plain https URL without credentials, query or fragment")
    if u.hostname.endswith(".blob.core.windows.net"):
        raise _bad(f"{what} must not be a blob URL (signed-URL risk)")
    return v


def _iso_date(v: Any, what: str) -> date:
    try:
        return date.fromisoformat(_text(v, what))
    except ValueError:
        raise _bad(f"{what} must be an ISO date (YYYY-MM-DD)") from None


def _strings(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)


def contains_secret(obj: Any) -> bool:
    """True if any key or string value anywhere in ``obj`` looks like a SAS token, signed URL or credential (S-L5)."""
    return any(_SECRET.search(s) for s in _strings(obj))


def _permission(v: Any, what: str, evidence_ids: set[str]) -> None:
    p = _obj(v, _PERMISSION_KEYS, what)
    if p["status"] not in STATUSES:
        raise _bad(f"{what}.status must be one of {list(STATUSES)}")
    if p["basis"] not in BASES or p["basis"] != _STATUS_BASIS[p["status"]]:
        raise _bad(f"{what}.basis must be {_STATUS_BASIS[p['status']]!r} for status {p['status']!r}")
    _text(p["note"], f"{what}.note")
    refs = p["evidence"]
    if not isinstance(refs, list) or not all(isinstance(r, str) for r in refs) or len(set(refs)) != len(refs):
        raise _bad(f"{what}.evidence must be a list of distinct evidence ids")
    if p["basis"] != "project_policy" and not refs:
        raise _bad(f"{what}: a source fact or interpretation must cite evidence")
    if unknown := set(refs) - evidence_ids:
        raise _bad(f"{what} cites unknown evidence {sorted(unknown)}")


def parse_licence_admission(d: Any) -> dict[str, Any]:
    """Validate a decoded record. Returns it unchanged; any defect raises ``licence_not_admitted``."""
    rec = _obj(d, _KEYS, "the record")
    if rec["version"] != LICENCE_ADMISSION_VERSION:
        raise _bad(f"version must be {LICENCE_ADMISSION_VERSION!r}")
    if rec["condition"] != CONDITION:
        raise _bad(f"condition must be {CONDITION!r}")
    if rec["decision"] not in DECISIONS:
        raise _bad("decision must be 'accepted'; anything else means NAIP is not admitted")
    for k in ("dataset", "provider", "source_identifier", "decision_owner", "not_a_legal_opinion"):
        _text(rec[k], k)
    _iso_date(rec["date"], "date")
    for k in _STATEMENT_KEYS:
        _text(_obj(rec["licence_statement"], _STATEMENT_KEYS, "licence_statement")[k], f"licence_statement.{k}")

    for s in _strings(rec):  # S-L5: no token, signed URL or credential anywhere in the record
        if _SECRET.search(s):
            raise _bad("the record contains something that looks like a SAS token, signed URL or credential")

    ev = rec["evidence"]
    if not isinstance(ev, list) or not ev:
        raise _bad("evidence must be a non-empty list")
    ids: set[str] = set()
    for i, e in enumerate(ev):
        e = _obj(e, _EVIDENCE_KEYS, f"evidence[{i}]")
        eid = _text(e["id"], f"evidence[{i}].id")
        if not _ID.match(eid) or eid in ids:
            raise _bad(f"evidence[{i}].id must be a distinct lower-case identifier")
        ids.add(eid)
        for k in ("source", "quote", "hash_note"):
            _text(e[k], f"evidence[{i}].{k}")
        _url(e["url"], f"evidence[{i}].url")
        _iso_date(e["retrieved"], f"evidence[{i}].retrieved")
        if e["sha256"] is None:  # allowed only when the record says why no hash exists
            if not e["hash_note"].startswith("unavailable:"):
                raise _bad(f"evidence[{i}]: a missing sha256 needs a hash_note starting 'unavailable:'")
        elif not isinstance(e["sha256"], str) or not _SHA256.match(e["sha256"]):
            raise _bad(f"evidence[{i}].sha256 must be 64 lower-case hex digits or null")

    perms = _obj(rec["permissions"], frozenset({*OPERATIONS, "redistribution"}), "permissions")
    for op in OPERATIONS:
        _permission(perms[op], f"permissions.{op}", ids)
    red = _obj(perms["redistribution"], frozenset(REDISTRIBUTION_ITEMS), "permissions.redistribution")
    for item in REDISTRIBUTION_ITEMS:
        _permission(red[item], f"permissions.redistribution.{item}", ids)
    if red["sas_tokens"]["status"] != "not_allowed":
        raise _bad("SAS tokens may never be redistributed (S-L5)")

    ap = _obj(rec["access_path"], _ACCESS_KEYS, "access_path")
    fixed = {
        "catalogue": V.PC_STAC_API,
        "collection": V.NAIP_COLLECTION,
        "asset": V.NAIP_ASSET_KEY,
        "blob_host": V.NAIP_HREF_HOST,
        "token_endpoint": V.PC_SAS_TOKEN_URL,
    }
    for k, want in fixed.items():  # the admission covers exactly the path the adapter uses
        if ap[k] != want:
            raise _bad(f"access_path.{k} must be {want!r} (the path cv.source.v1 reads)")
    for k in ("token_mechanism", "read_mode", "retention"):
        _text(ap[k], f"access_path.{k}")

    ht = _obj(rec["host_terms_reviewed"], _HOST_KEYS, "host_terms_reviewed")
    _url(ht["terms_url"], "host_terms_reviewed.terms_url")
    for k in ("title", "last_updated"):
        _text(ht[k], f"host_terms_reviewed.{k}")
    if ht["status"] != HOST_TERMS_STATUS:
        raise _bad(f"host_terms_reviewed.status must be {HOST_TERMS_STATUS!r}")
    lim = ht["limitations"]
    if not isinstance(lim, list) or not lim:
        raise _bad("host_terms_reviewed.limitations must be a non-empty list")
    for i, x in enumerate(lim):
        _text(x, f"host_terms_reviewed.limitations[{i}]")

    at = _obj(rec["attribution"], _ATTRIBUTION_KEYS, "attribution")
    _text(at["credit_requested"], "attribution.credit_requested")
    if at["credit_evidence"] not in ids:
        raise _bad("attribution.credit_evidence must name an evidence id")
    if at["display_string"] != V.NAIP_ATTRIBUTION:
        raise _bad("attribution.display_string must equal the cv.source.v1 §8 attribution string")

    for k in ("restrictions", "residual_uncertainties"):
        xs = rec[k]
        if not isinstance(xs, list) or not xs:
            raise _bad(f"{k} must be a non-empty list")
        for i, x in enumerate(xs):
            _text(x, f"{k}[{i}]")
    return dict(rec)
