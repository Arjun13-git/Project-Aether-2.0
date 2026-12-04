"""Phase 3 Stage 10: protocol E2 packet determinism on change runs persisted by the real Phase 2 pipeline.

Every synthetic evaluation run (the Stage 2 outcomes plus the Stage 8 ``many_events`` truncated world) is persisted by
the worker, then its packet is built read-only from PostGIS in three separate processes with different
``PYTHONHASHSEED`` values; bytes and sha256 must be identical to the in-process build (protocol §5, 100 %).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, text

from aether.analyst.packet_source import build_analyst_packet
from aether.storage.store import LocalFilesystemStore
from tests.analyst_live_scenarios import LIVE_SCENARIOS
from tests.integration.conftest import TEST_URL
from tests.integration.test_change_persistence import SCENARIOS, _execute

pytestmark = pytest.mark.db

API_ROOT = Path(__file__).resolve().parents[2]
WORLDS: dict[str, dict[str, Any]] = {
    **{n: SCENARIOS[n] for n in ("overlap", "zero_events", "insufficient_observations", "insufficient_coverage")},
    **{n: SCENARIOS[n] for n in ("coregistration_failed", "not_verified")},
    "many_events": LIVE_SCENARIOS["many_events"],
}


@pytest.fixture(scope="module")
def runs(engine: Engine, tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    with engine.begin() as conn:
        conn.execute(text("SET LOCAL aether.project_delete = 'on'"))
        conn.execute(text("TRUNCATE projects, scenes, assets CASCADE"))
    store = LocalFilesystemStore(tmp_path_factory.mktemp("analyst-eval-store"))
    return {n: str(_execute(engine, store, f"eval-{n}", spec)["run_id"]) for n, spec in WORLDS.items()}


def test_persisted_evaluation_packets_are_identical_across_three_processes(engine, runs):
    here = {}
    for name, run_id in runs.items():
        p = build_analyst_packet(engine, run_id)
        here[name] = [p.packet_sha256, p.canonical_json.hex()]
    assert len({sha for sha, _ in here.values()}) == len(here)
    code = (
        "import json, sys; from sqlalchemy import create_engine;"
        "from aether.analyst.packet_source import build_analyst_packet;"
        "eng = create_engine(sys.argv[1]); runs = json.loads(sys.argv[2]);"
        "out = {n: [(p := build_analyst_packet(eng, r)).packet_sha256, p.canonical_json.hex()] for n, r in runs.items()};"
        "sys.stdout.write(json.dumps(out))"
    )
    for seed in ("0", "1", "4242"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(API_ROOT)}
        out = subprocess.run(
            [sys.executable, "-c", code, TEST_URL, json.dumps(runs)],
            cwd=API_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert json.loads(out.stdout) == here, seed
    sel = {n: json.loads(bytes.fromhex(h))["events"]["selection"] for n, (_, h) in here.items()}
    assert (
        sel["many_events"]["events_total"],
        sel["many_events"]["events_returned"],
        sel["many_events"]["events_truncated"],
    ) == (
        25,
        20,
        True,
    )
