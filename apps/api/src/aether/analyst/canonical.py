"""Canonical JSON for the analyst packet (C8A §3.6).

UTF-8 JSON with keys sorted at every level, separators ``,`` and ``:``, ``ensure_ascii``, Python's
shortest round-trip float ``repr``, and no ``NaN``/``±Inf``. Only plain JSON types are accepted
(dict with ``str`` keys, list, str, int, float, bool, None); anything else is a defect.

``aether.evidence.builders.canonical_hash`` is not reused: it accepts non-finite floats, while the
packet must reject them.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any


class CanonicalJSONError(ValueError):
    """The object cannot be serialised canonically (non-JSON type or non-finite number)."""


def _check(obj: Any, path: str) -> None:
    if obj is None or isinstance(obj, (bool, str, int)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise CanonicalJSONError(f"non-finite number at {path}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise CanonicalJSONError(f"non-string key at {path}")
            _check(v, f"{path}.{k}")
        return
    if isinstance(obj, list):
        for i, v in enumerate(obj):
            _check(v, f"{path}[{i}]")
        return
    raise CanonicalJSONError(f"unsupported type {type(obj).__name__} at {path}")


def canonical_bytes(obj: Any) -> bytes:
    _check(obj, "$")
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
