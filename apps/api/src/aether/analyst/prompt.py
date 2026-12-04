"""Prompt assembly ``analyst.prompt.v1`` with system policy ``analyst.policy.v1`` (C8A §4, §6.3).

- *System instruction*: the versioned file ``prompts/analyst.prompt.v1.md`` (policy rules, claim catalogue,
  output rules — compiled verbatim from C8A §4, §5.1, §5.3, §5.4). Its sha256 is pinned in
  :data:`aether.analyst.versions.PROMPT_SHA256` and recorded per session.
- *User content*: one canonical JSON document ``{"task", "contract", "packet_sha256", "packet"}``. The packet
  is embedded as an object; because the wrapper is serialised canonically, the packet's canonical bytes
  appear in it unchanged.
- *Repair* (attempt 2 only): the same document plus ``"repair": {"previous_output": <attempt-1 raw text>,
  "errors": [{"code", "json_pointer"}, …]}``. Nothing else is added.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from importlib import resources
from typing import Any, Final

from aether.analyst import canonical
from aether.analyst.packet import AnalystPacket
from aether.analyst.versions import CONTRACT_VERSION, TASK

PROMPT_FILE: Final = "analyst.prompt.v1.md"


def system_instruction() -> str:
    return resources.files("aether.analyst").joinpath("prompts", PROMPT_FILE).read_text(encoding="utf-8")


def system_instruction_sha256() -> str:
    return hashlib.sha256(system_instruction().encode("utf-8")).hexdigest()


def _document(packet: AnalystPacket, repair: Mapping[str, Any] | None) -> str:
    doc: dict[str, Any] = {
        "task": TASK,
        "contract": CONTRACT_VERSION,
        "packet_sha256": packet.packet_sha256,
        "packet": json.loads(packet.canonical_json),
    }
    if repair is not None:
        doc["repair"] = dict(repair)
    return canonical.canonical_bytes(doc).decode("ascii")


def user_content(packet: AnalystPacket) -> str:
    return _document(packet, None)


def repair_content(packet: AnalystPacket, previous_output: str, errors: Sequence[Mapping[str, str]]) -> str:
    """Attempt-2 user content: only the attempt-1 raw output and its ``{code, json_pointer}`` list are added."""
    clean = [{"code": str(e["code"]), "json_pointer": str(e["json_pointer"])} for e in errors]
    return _document(packet, {"previous_output": previous_output, "errors": clean})


def request_sha256(system: str, user: str, schema_bytes: bytes) -> str:
    """sha256 over the exact system, user and schema bytes sent, length-prefixed so boundaries are unambiguous."""
    h = hashlib.sha256()
    for part in (system.encode("utf-8"), user.encode("utf-8"), schema_bytes):
        h.update(len(part).to_bytes(8, "big"))
        h.update(part)
    return h.hexdigest()
