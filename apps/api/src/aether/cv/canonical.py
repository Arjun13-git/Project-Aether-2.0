"""Canonical JSON and content identities for CV artifacts (postprocess §5–§6).

UTF-8, keys sorted at every level, separators ``,`` and ``:``, ``ensure_ascii=False``, no NaN/±Inf, and Python's
shortest round-trip float ``repr``. Identity hashes never include timestamps or database UUIDs.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_sha256(obj: Any) -> str:
    return sha256_hex(canonical_bytes(obj))


def content_id(prefix: str, obj: Any, length: int = 24) -> str:
    """``{prefix}_{first length hex of sha256(canonical(obj))}``. Deterministic; never a random UUID."""
    return f"{prefix}_{canonical_sha256(obj)[:length]}"
