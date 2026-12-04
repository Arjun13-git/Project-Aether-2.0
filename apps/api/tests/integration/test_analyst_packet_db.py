"""Phase 3 Stage 2: analyst packets built from change runs persisted by the real Phase 2 pipeline.

Synthetic worlds (tests/change_fixtures.py) are submitted and executed by the worker exactly as in
test_change_persistence.py; the packet loader then reads them back from PostGIS read-only.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest
from sqlalchemy import Engine, text

from aether.analyst.packet import FACT_ALLOW_LIST, PacketError
from aether.analyst.packet_source import build_analyst_packet
from aether.db import repo
from aether.jobs import queue
from aether.services import aois
from aether.services.change_persistence import submit_change
from aether.storage.store import LocalFilesystemStore
from tests.change_fixtures import PERIOD_A, PERIOD_B, aoi_record
from tests.integration.test_change_persistence import SCENARIOS, _execute

pytestmark = pytest.mark.db

NAMES = ("overlap", "zero_events", "insufficient_observations", "insufficient_coverage", "coregistration_failed", "not_verified")


@pytest.fixture(scope="module")
def runs(engine: Engine, tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Any]]:
    with engine.begin() as conn:
        conn.execute(text("SET LOCAL aether.project_delete = 'on'"))
        conn.execute(text("TRUNCATE projects, scenes, assets CASCADE"))
    store = LocalFilesystemStore(tmp_path_factory.mktemp("analyst-packet-store"))
    return {n: _execute(engine, store, f"packet-{n}", SCENARIOS[n]) for n in NAMES}


def _snapshot_of_scientific_rows(engine: Engine) -> str:
    with engine.connect() as conn:
        rows = [
            conn.execute(
                text("SELECT string_agg(evidence_id || content_sha256, ',' ORDER BY evidence_id) FROM evidence")
            ).scalar(),
            conn.execute(
                text(
                    "SELECT string_agg(measurement_id || coalesce(value::text, 'null'), ',' ORDER BY measurement_id) "
                    "FROM measurements"
                )
            ).scalar(),
            conn.execute(
                text("SELECT string_agg(id::text || status || coalesce(outcome, ''), ',' ORDER BY id) FROM analysis_runs")
            ).scalar(),
            conn.execute(text("SELECT count(*) FROM change_events")).scalar(),
        ]
    return hashlib.sha256(json.dumps(rows, default=str).encode()).hexdigest()


def _db_evidence(engine: Engine, run_id: Any, kind: str | None = None) -> list[dict[str, Any]]:
    with engine.connect() as conn:
        return [
            dict(r)
            for r in conn.execute(
                text(
                    "SELECT evidence_id, kind, facts FROM evidence WHERE analysis_run_id = :r "
                    "AND (CAST(:k AS text) IS NULL OR kind = CAST(:k AS text))"
                ),
                {"r": run_id, "k": kind},
            ).mappings()
        ]


@pytest.mark.parametrize("name", NAMES)
def test_every_persisted_change_outcome_builds_a_packet(engine, runs, name):
    run_id = runs[name]["run_id"]
    p = build_analyst_packet(engine, run_id)
    with engine.connect() as conn:
        run = conn.execute(text("SELECT outcome, aoi_id FROM analysis_runs WHERE id = :r"), {"r": run_id}).mappings().one()
    assert p.packet_version == "analyst.packet.v2"
    assert p.packet["run"]["outcome"] == run["outcome"]
    assert p.aoi_id == str(run["aoi_id"])
    db_ids = {e["evidence_id"] for e in _db_evidence(engine, run_id)}
    packet_ids = {e["evidence_id"] for e in p.packet["evidence"] if e["kind"] != "aoi_measurement"}
    events_total = p.packet["events"]["selection"]["events_total"]
    assert packet_ids <= db_ids
    if events_total <= 20:
        assert packet_ids == db_ids
    assert events_total == len(_db_evidence(engine, run_id, "change_event"))


def test_repeated_builds_are_byte_identical_and_read_only(engine, runs):
    before = _snapshot_of_scientific_rows(engine)
    for name in NAMES:
        a = build_analyst_packet(engine, runs[name]["run_id"])
        b = build_analyst_packet(engine, runs[name]["run_id"])
        assert a.canonical_json == b.canonical_json and a.packet_sha256 == b.packet_sha256
    assert _snapshot_of_scientific_rows(engine) == before


def test_distinct_runs_have_distinct_hashes(engine, runs):
    hashes = {build_analyst_packet(engine, runs[n]["run_id"]).packet_sha256 for n in NAMES}
    assert len(hashes) == len(NAMES)


def test_persisted_gate_fact_is_never_exposed(engine, runs):
    for name in NAMES:
        run_id = runs[name]["run_id"]
        (coreg,) = _db_evidence(engine, run_id, "coregistration_check")
        assert ">" in coreg["facts"]["gate"]  # the frozen Phase 2 fact is still stored unchanged
        p = build_analyst_packet(engine, run_id)
        entry = next(e for e in p.packet["evidence"] if e["kind"] == "coregistration_check")
        assert set(entry["facts"]) <= set(FACT_ALLOW_LIST["coregistration_check"])
        assert "gate" not in entry["facts"] and {"method", "status", "support_reason", "outcome"} <= set(entry["facts"])
        assert b"max_residual_px" not in p.canonical_json and b">" not in p.canonical_json


def test_packet_omits_geometry_names_stac_ids_and_artifacts(engine, runs):
    run_id = runs["overlap"]["run_id"]
    p = build_analyst_packet(engine, run_id)
    body = p.canonical_json.decode()
    with engine.connect() as conn:
        aoi = conn.execute(
            text("SELECT a.name FROM aois a JOIN analysis_runs r ON r.aoi_id = a.id WHERE r.id = :r"), {"r": run_id}
        ).one()
        item_ids = [
            r[0]
            for r in conn.execute(
                text(
                    "SELECT s.item_id FROM analysis_run_inputs i JOIN scenes s ON s.id = i.scene_id WHERE i.analysis_run_id = :r"
                ),
                {"r": run_id},
            )
        ]
        artifact_ids = [
            str(r[0])
            for r in conn.execute(text("SELECT unnest(artifact_ids) FROM evidence WHERE analysis_run_id = :r"), {"r": run_id})
        ]
        grid_hash = conn.execute(text("SELECT grid_hash FROM analysis_runs WHERE id = :r"), {"r": run_id}).scalar_one()
    assert aoi.name not in body
    assert item_ids and not any(i in body for i in item_ids)
    assert artifact_ids and not any(a in body for a in artifact_ids)
    assert grid_hash not in body
    for word in (
        "coordinates",
        "Polygon",
        "geometry",
        "change_events.gpkg",
        "32610",
        "EPSG:326",
    ):  # "vector.gpkg.det1" is a version ID
        assert word not in body


def test_unavailable_measurements_stay_null(engine, runs):
    p = build_analyst_packet(engine, runs["insufficient_coverage"]["run_id"])
    unavailable = [m for e in p.packet["evidence"] for m in e["measurements"] if m["status"] == "unavailable"]
    assert unavailable
    assert all(m["value"] is None and m["unavailable_reason"] for m in unavailable)
    kinds = {e["kind"] for e in p.packet["evidence"]}
    assert "change_summary" not in kinds and "change_event" not in kinds


def test_not_verified_run_keeps_the_blocking_limitation(engine, runs):
    p = build_analyst_packet(engine, runs["not_verified"]["run_id"])
    lims = {lim["code"]: lim for lim in p.packet["limitations"]}
    assert lims["coregistration_not_verified"]["blocking"] is True
    assert all(e["confidence_band"] == "lower" for e in p.packet["evidence"] if e["kind"] == "change_event")


def test_other_aoi_measurements_are_not_loaded(engine, runs):
    p = build_analyst_packet(engine, runs["overlap"]["run_id"])
    aoi_entries = [e for e in p.packet["evidence"] if e["kind"] == "aoi_measurement"]
    assert len(aoi_entries) == 1 and aoi_entries[0]["facts"]["aoi_id"] == p.aoi_id


def test_queued_run_is_rejected_before_any_evidence_is_read(engine, runs):
    with engine.begin() as conn:
        project = repo.insert_project(conn, "packet queued", "")
        aoi = aois.create_aoi(
            conn, project_id=project["id"], name="packet-queued", geometry=aoi_record(2300)["geometry"], source="geojson"
        )
        body, created = submit_change(conn, aoi_id=aoi["id"], period_a=PERIOD_A, period_b=PERIOD_B)
    assert created
    try:
        with pytest.raises(PacketError) as exc:
            build_analyst_packet(engine, body["analysis_run_id"])
        assert exc.value.code == "analysis_not_completed"
    finally:  # never leave a claimable job behind for later modules
        with engine.begin() as conn:
            queue.request_cancel(conn, body["job_id"])
