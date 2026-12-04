"""Offline check of the live Gemini gate's synthetic input matrix (C8A §9.6; Stage 8 C8).

Runs with the normal DB suite (no provider, no network) so the matrix, including the > 20-event truncated packet,
is verified even while the live gate is blocked.
"""

from __future__ import annotations

import pytest
from sqlalchemy import Engine, text

from aether.analyst.packet_source import build_analyst_packet
from aether.storage.store import LocalFilesystemStore
from tests.analyst_live_scenarios import EVENT_CAP, LIVE_SCENARIOS, check_matrix
from tests.integration.test_change_persistence import _execute

pytestmark = pytest.mark.db


def test_live_gate_inputs_cover_the_frozen_matrix(engine: Engine, tmp_path_factory: pytest.TempPathFactory):
    with engine.begin() as conn:
        conn.execute(text("SET LOCAL aether.project_delete = 'on'"))
        conn.execute(text("TRUNCATE projects, scenes, assets CASCADE"))
    store = LocalFilesystemStore(tmp_path_factory.mktemp("live-gate-inputs"))
    runs = {n: _execute(engine, store, f"gate-{n}", spec) for n, spec in LIVE_SCENARIOS.items()}
    packets = {n: build_analyst_packet(engine, r["run_id"]) for n, r in runs.items()}
    props = check_matrix(packets)
    for role, p in props.items():
        print(f"{role}: {p}")
    trunc = packets["many_events"].packet["events"]
    assert len(trunc["evidence_ids"]) == EVENT_CAP  # the cap is applied to the evidence sent, not only the counters
