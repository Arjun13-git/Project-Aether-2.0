"""Synthetic inputs of the live Gemini conformance gate (C8A §9.6; Stage 8 C8). Test-only; no real data.

Five synthetic change runs, built by the real Phase 2 pipeline on synthetic rasters and turned into packets by the
real Stage 2 packet builder. They must collectively cover the frozen input matrix:

| role                | scenario                | required packet property                                   |
|---------------------|-------------------------|------------------------------------------------------------|
| normal              | ``overlap``             | outcome ``completed``, 1–20 events, not truncated          |
| truncated           | ``many_events``         | ``events_total > 20``, ``events_returned == 20``, truncated |
| zero-event          | ``zero_events``         | outcome ``completed``, ``events_total == 0``               |
| non-completed       | ``coregistration_failed`` | outcome other than ``completed``                         |
| blocking-limitation | ``not_verified``        | at least one blocking limitation                           |

``many_events`` is the only world added for the gate: 25 separated 100 m × 100 m red-band increases (vegetation
loss, each above the 0.5 ha minimum mapping unit) on the standard synthetic lattice. No Phase 2 parameter, rule or
fixture changes.
"""

from __future__ import annotations

from typing import Any

from aether.analyst.packet import AnalystPacket
from tests.change_fixtures import CX, CY, ItemWorld
from tests.integration.test_change_persistence import SCENARIOS

EVENT_CAP = 20  # frozen Stage 2 event cap (C8A §3)
PATCH_HALF_M = 50.0  # 100 m squares = 10,000 m² > mmu 5,000 m²
PATCH_PITCH_M = 300.0  # 200 m gaps: patches never merge into one event
GRID_N = 5  # 25 patches


def _many_events_world() -> ItemWorld:
    offsets = [(i - (GRID_N - 1) / 2) * PATCH_PITCH_M for i in range(GRID_N)]
    boxes = tuple(
        (CX + dx - PATCH_HALF_M, CY + dy - PATCH_HALF_M, CX + dx + PATCH_HALF_M, CY + dy + PATCH_HALF_M)
        for dy in offsets
        for dx in offsets
    )
    return ItemWorld(event_boxes=boxes)


LIVE_SCENARIOS: dict[str, dict[str, Any]] = {
    "overlap": SCENARIOS["overlap"],
    "many_events": {"side": 2300, "b": _many_events_world()},
    "zero_events": SCENARIOS["zero_events"],
    "coregistration_failed": SCENARIOS["coregistration_failed"],
    "not_verified": SCENARIOS["not_verified"],
}

ROLES: dict[str, str] = {
    "normal": "overlap",
    "truncated": "many_events",
    "zero-event": "zero_events",
    "non-completed": "coregistration_failed",
    "blocking-limitation": "not_verified",
}


def properties(pkt: AnalystPacket) -> dict[str, Any]:
    body = pkt.packet
    sel = body["events"]["selection"]
    return {
        "outcome": body["run"]["outcome"],
        "events_total": sel["events_total"],
        "events_returned": sel["events_returned"],
        "events_truncated": sel["events_truncated"],
        "blocking_limitations": sorted(lim["code"] for lim in body["limitations"] if lim["blocking"]),
        "packet_sha256": pkt.packet_sha256,
    }


def check_matrix(packets: dict[str, AnalystPacket]) -> dict[str, dict[str, Any]]:
    """Assert that the five packets cover the frozen §9.6 input matrix; return their properties by role."""
    props = {role: properties(packets[name]) for role, name in ROLES.items()}
    n, t, z, nc, b = (props[r] for r in ROLES)
    assert n["outcome"] == "completed" and 1 <= n["events_total"] <= EVENT_CAP and n["events_truncated"] is False, n
    assert t["outcome"] == "completed" and t["events_total"] > EVENT_CAP, t
    assert t["events_returned"] == EVENT_CAP and t["events_truncated"] is True, t
    assert z["outcome"] == "completed" and z["events_total"] == 0 and z["events_returned"] == 0, z
    assert nc["outcome"] != "completed", nc
    assert b["blocking_limitations"], b
    assert len({p["packet_sha256"] for p in props.values()}) == len(props)  # five distinct packets
    return props
