"""CV persistence on PostGIS (migration 0004): a real persisted Phase 2 change run + synthetic CV runs.

Checks:
- additive migration up/down/up;
- feature flag;
- atomic, idempotent CV runs;
- immutability, provenance and isolation of the evidence model;
- fusion against the persisted change events, read-only;
- the ``analyst.v2`` packet is byte-identical before and after CV evidence exists.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Engine, inspect, text
from sqlalchemy.exc import DBAPIError

from aether.analyst.packet_source import build_analyst_packet
from aether.cv import pipeline as P
from aether.cv.detector import FakeDetector, ScriptedBox
from aether.cv.errors import CvRefused
from aether.cv.persistence import load_spectral_context, persist_comparison, persist_detection, persist_fusion
from aether.cv.source import SourceCandidate
from aether.db import repo
from aether.jobs import queue
from aether.jobs.worker import run_job
from aether.services import aois
from aether.services.change_persistence import submit_change
from aether.settings import Settings
from aether.storage.store import LocalFilesystemStore
from tests.change_fixtures import CX, CY, PERIOD_A, PERIOD_B, ItemWorld, aoi_record, centred_box, world
from tests.integration.conftest import TEST_URL

pytestmark = pytest.mark.db

ON = Settings(cv_detection_enabled=True)
OFF = Settings(cv_detection_enabled=False)
GSD = 0.6
HALF_IMG = 1200.0  # 4000 px × 0.6 m synthetic image centred on the change AOI
X0, Y0 = CX - HALF_IMG, CY + HALF_IMG


def _cfg() -> Config:
    cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    cfg.attributes["url"] = TEST_URL
    return cfg


def _q(engine: Engine, sql: str, **kw: Any) -> list[dict[str, Any]]:
    with engine.connect() as conn:
        return [dict(r) for r in conn.execute(text(sql), kw).mappings()]


def _pixels(seed: int) -> np.ndarray:
    n = int(2 * HALF_IMG / GSD)
    r, c = np.indices((n, n))
    g = ((r * 7 + c * 13 + seed * 31) % 140 + 60).astype(np.uint8)
    return np.stack([g, g, g])


def _cand(which: str) -> SourceCandidate:
    return SourceCandidate(
        source="synthetic",
        item_id=f"synthetic:db-world-{which}",
        acquisition="2023-07-10T18:00:00Z" if which == "a" else "2024-07-12T18:00:00Z",
        crs_epsg=32610,
        transform=(GSD, 0.0, X0, 0.0, -GSD, Y0),
        pixels=_pixels(0),
        nodata=0,
    )


# Map boxes (UTM 32610) relative to the Phase 2 event centred_box(200) = [608800, 609200] × [4265800, 4266200].
MAP_BOXES = {
    "within": (608980.0, 4265985.0, 609020.0, 4266015.0),
    "overlaps": (609170.0, 4265985.0, 609215.0, 4266015.0),
    "near": (609206.0, 4265985.0, 609230.0, 4266015.0),
    "far": (609500.0, 4265985.0, 609540.0, 4266015.0),
}


def _script(window_transform: tuple[float, ...]) -> tuple[ScriptedBox, ...]:
    _, _, c, _, _, f = window_transform
    out = []
    for tag, (x0, y0, x1, y1) in MAP_BOXES.items():
        out.append(ScriptedBox(0, 0.9, (x0 - c) / GSD, (f - y1) / GSD, (x1 - c) / GSD, (f - y0) / GSD, None, tag))
    return tuple(out)


@pytest.fixture(scope="module")
def change_world(engine: Engine, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    with engine.begin() as conn:
        conn.execute(text("SET LOCAL aether.project_delete = 'on'"))
        conn.execute(text("TRUNCATE projects, scenes, assets CASCADE"))
    store = LocalFilesystemStore(tmp_path_factory.mktemp("cv_store"))
    searcher, reader = world(b=ItemWorld(event_boxes=(centred_box(200),)))
    with engine.begin() as conn:
        project = repo.insert_project(conn, "cv stage c", "")
        aoi = aois.create_aoi(conn, project_id=project["id"], name="cv", geometry=aoi_record(2300)["geometry"], source="geojson")
        body, _ = submit_change(conn, aoi_id=aoi["id"], period_a=PERIOD_A, period_b=PERIOD_B)
    job = queue.claim(engine, "test-worker")
    assert job is not None
    run_job(engine, job, searcher=searcher, reader=reader, store=store)
    with engine.connect() as conn:
        aoi_row = repo.get_aoi(conn, aoi["id"])
    run_id = body["analysis_run_id"]
    packet_before = build_analyst_packet(engine, run_id)
    # Probe the window once to place the scripted boxes in window pixels, then build the real fake model.
    from aether.cv.source import admit_source

    win_t = admit_source(_cand("a"), aoi_row["geometry"]).transform
    fk = FakeDetector(((_cand("a").item_id, _script(win_t)), (_cand("b").item_id, _script(win_t))))
    return {"store": store, "aoi": aoi_row, "run_id": run_id, "packet_before": packet_before, "fake": fk}


def test_flag_off_refuses_before_touching_the_database(engine: Engine, change_world):
    out = P.detect(change_world["aoi"], _cand("a"), change_world["fake"].for_item(_cand("a").item_id))
    before = _q(engine, "SELECT count(*) AS n FROM cv_runs")[0]["n"]
    with pytest.raises(CvRefused) as e:
        persist_detection(engine, change_world["store"], change_world["aoi"], out, settings=OFF)
    assert e.value.code == "cv_disabled"
    assert _q(engine, "SELECT count(*) AS n FROM cv_runs")[0]["n"] == before
    assert Settings().cv_detection_enabled is False  # default


@pytest.fixture(scope="module")
def persisted(engine: Engine, change_world) -> dict[str, Any]:
    aoi, store, fk = change_world["aoi"], change_world["store"], change_world["fake"]
    a = P.detect(aoi, _cand("a"), fk.for_item(_cand("a").item_id))
    b = P.detect(aoi, _cand("b"), fk.for_item(_cand("b").item_id))
    pa = persist_detection(engine, store, aoi, a, settings=ON)
    pb = persist_detection(engine, store, aoi, b, settings=ON)
    cmp = P.compare_runs(aoi, a, b)
    pc = persist_comparison(engine, store, aoi, a, b, cmp, settings=ON)
    with engine.connect() as conn:
        ctx, idem = load_spectral_context(conn, store, change_world["run_id"])
    fus = P.fuse_detection(aoi, a, ctx, idem, period="a")
    pf = persist_fusion(engine, store, aoi, a.request_key, fus, synthetic=True, settings=ON)
    return {"a": a, "b": b, "cmp": cmp, "fus": fus, "ctx": ctx, "pa": pa, "pb": pb, "pc": pc, "pf": pf}


def test_runs_are_persisted_atomically_with_evidence_and_artifacts(engine: Engine, persisted):
    pa = persisted["pa"]
    assert pa.created
    run = _q(engine, "SELECT * FROM cv_runs WHERE id = :i", i=pa.cv_run_id)[0]
    assert run["kind"] == "cv_detection" and run["outcome"] == "ok" and run["synthetic"] is True
    assert run["result_sha256"] == persisted["a"].run.detections_sha256
    ev = _q(
        engine,
        "SELECT kind, analysis_run_id, cv_run_id, confidence_band, facts FROM evidence WHERE cv_run_id = :i",
        i=pa.cv_run_id,
    )
    assert sorted({e["kind"] for e in ev}) == ["cv_detection_summary", "cv_source_image", "model_detection"]
    assert len(ev) == len(persisted["a"].evidence) == 2 + 4
    assert all(e["analysis_run_id"] is None and e["confidence_band"] == "n/a" for e in ev)
    assert {e["facts"]["origin"] for e in ev if e["kind"] != "cv_source_image"} == {"model_output"}
    arts = _q(
        engine,
        "SELECT a.kind, a.sha256 FROM artifacts a JOIN processing_runs p ON p.id = a.produced_by_run_id "
        "JOIN cv_runs r ON r.processing_run_id = p.id WHERE r.id = :i ORDER BY a.kind",
        i=pa.cv_run_id,
    )
    assert [a["kind"] for a in arts] == ["cv_detections_gpkg", "cv_detections_json"]
    assert arts[1]["sha256"] == persisted["a"].run.detections_sha256
    pr = _q(engine, "SELECT kind, analysis_run_id, steps FROM processing_runs WHERE id = :i", i=run["processing_run_id"])[0]
    assert pr["kind"] == "cv" and pr["analysis_run_id"] is None
    assert [s["kind"] for s in pr["steps"]] == ["cv_source_read", "cv_inference", "cv_postprocess"]


def test_persisted_evidence_ids_equal_the_deterministic_drafts(engine: Engine, persisted):
    want = sorted(e.evidence_id for e in persisted["a"].evidence)
    got = [
        r["evidence_id"]
        for r in _q(engine, "SELECT evidence_id FROM evidence WHERE cv_run_id = :i ORDER BY 1", i=persisted["pa"].cv_run_id)
    ]
    assert got == want
    ms = _q(
        engine,
        "SELECT m.unit, m.quantity FROM measurements m JOIN evidence e USING (evidence_id) WHERE e.cv_run_id = :i",
        i=persisted["pf"].cv_run_id,
    )
    assert "d" in {m["unit"] for m in ms}


def test_idempotency_returns_the_existing_run(engine: Engine, change_world, persisted):
    again = P.detect(change_world["aoi"], _cand("a"), change_world["fake"].for_item(_cand("a").item_id))
    assert again.request_key == persisted["a"].request_key
    n_before = _q(engine, "SELECT count(*) AS n FROM evidence WHERE cv_run_id IS NOT NULL")[0]["n"]
    p = persist_detection(engine, change_world["store"], change_world["aoi"], again, settings=ON)
    assert not p.created and p.cv_run_id == persisted["pa"].cv_run_id
    assert _q(engine, "SELECT count(*) AS n FROM evidence WHERE cv_run_id IS NOT NULL")[0]["n"] == n_before
    tmp = Path(change_world["store"].root) / "tmp"
    assert list(tmp.iterdir()) == []  # idempotent hit discarded its temp files


def test_comparison_and_fusion_link_their_inputs(engine: Engine, persisted, change_world):
    pc = _q(engine, "SELECT * FROM cv_runs WHERE id = :i", i=persisted["pc"].cv_run_id)[0]
    assert pc["kind"] == "cv_comparison" and set(pc["input_cv_run_ids"]) == {persisted["pa"].cv_run_id, persisted["pb"].cv_run_id}
    pf = _q(engine, "SELECT * FROM cv_runs WHERE id = :i", i=persisted["pf"].cv_run_id)[0]
    assert pf["kind"] == "cv_fusion" and str(pf["change_run_id"]) == str(change_world["run_id"])


def test_comparison_persists_the_register_v2_gate_and_keeps_the_raw_error_diagnostic(engine: Engine, persisted):
    pc = _q(engine, "SELECT versions, parameters FROM cv_runs WHERE id = :i", i=persisted["pc"].cv_run_id)[0]
    assert pc["versions"]["match"] == "cv.match.v2" and pc["versions"]["register"] == "cv.register.v2"
    assert "reg_max_error" not in pc["parameters"] and pc["parameters"]["reg_min_agreement"] == "1/2"
    ms = {
        m["quantity"]: m
        for m in _q(
            engine,
            "SELECT m.quantity, m.unit, m.value, m.method FROM measurements m JOIN evidence e USING (evidence_id) "
            "WHERE e.cv_run_id = :i AND e.kind = 'cv_comparison_summary'",
            i=persisted["pc"].cv_run_id,
        )
    }
    reg = persisted["cmp"].result.registration
    assert reg.status == "registered" and reg.agreement is not None
    assert ms["cv_reg_agreement"]["unit"] == "1" and ms["cv_reg_agreement"]["value"] == reg.agreement.r
    support = ms["cv_reg_agreement_support"]
    assert support["unit"] == "count" and support["value"] == reg.agreement.support_px
    assert "cv_reg_error" in ms and ms["cv_reg_error"]["method"] == "cv.match@v2"  # recorded, never a gate


def test_fusion_against_the_persisted_phase2_events(engine: Engine, persisted, change_world):
    ctx = persisted["ctx"]
    assert ctx.type == "change" and ctx.outcome == "completed" and ctx.epsg == 32610 and len(ctx.events) >= 1
    rel = sorted({(r.relation, r.event.category if r.event else None) for r in persisted["fus"].result.records})
    assert rel == [("near_boundary", "veg_loss"), ("outside_all_events", None), ("overlaps", "veg_loss"), ("within", "veg_loss")]
    event_ids = {
        e["evidence_id"]
        for e in _q(engine, "SELECT evidence_id FROM change_events WHERE analysis_run_id = :r", r=change_world["run_id"])
    }
    fus_ev = _q(engine, "SELECT facts FROM evidence WHERE kind = 'cv_fusion' AND cv_run_id = :i", i=persisted["pf"].cv_run_id)
    assert {f["facts"]["event_evidence_id"] for f in fus_ev} - {None} <= event_ids
    # 2023-07-10 lies inside period A (2023-06-01..2023-07-15): offset 0, no temporal limitation
    assert all(f["facts"]["offset_side"] == "within" for f in fus_ev)


def test_phase2_rows_are_untouched_and_the_analyst_packet_is_byte_identical(engine: Engine, persisted, change_world):
    after = build_analyst_packet(engine, change_world["run_id"])
    assert after.canonical_json == change_world["packet_before"].canonical_json
    assert after.packet_sha256 == change_world["packet_before"].packet_sha256
    assert b"model_detection" not in after.canonical_json and b"cv_" not in after.canonical_json
    n = _q(
        engine,
        "SELECT count(*) AS n FROM evidence WHERE analysis_run_id = :r AND cv_run_id IS NOT NULL",
        r=change_world["run_id"],
    )
    assert n[0]["n"] == 0


def test_cv_rows_are_immutable(engine: Engine, persisted):
    for sql in (
        "UPDATE evidence SET facts = '{}'::jsonb WHERE cv_run_id = :i",
        "DELETE FROM evidence WHERE cv_run_id = :i",
        "UPDATE cv_runs SET outcome = 'ok' WHERE id = :i",
        "DELETE FROM cv_runs WHERE id = :i",
    ):
        with pytest.raises(DBAPIError, match="immutable_row"), engine.begin() as conn:
            conn.execute(text(sql), {"i": persisted["pa"].cv_run_id})


def test_constraints_reject_malformed_cv_rows(engine: Engine, persisted):
    pr = _q(engine, "SELECT processing_run_id, project_id FROM cv_runs WHERE id = :i", i=persisted["pa"].cv_run_id)[0]
    base = {"p": pr["project_id"], "pr": pr["processing_run_id"], "c": persisted["pa"].cv_run_id}
    cols = "evidence_id, schema_version, project_id, processing_run_id, kind, facts, confidence_band, limitations, content_sha256"
    bad = [
        # a CV kind without cv_run_id
        f"INSERT INTO evidence ({cols})"
        f" VALUES ('ev_{'a' * 32}', 'evidence.v1', :p, :pr, 'model_detection', '{{}}', 'n/a', '[]', 'x')",
        # a Phase kind with a cv_run_id
        f"INSERT INTO evidence ({cols}, cv_run_id)"
        f" VALUES ('ev_{'b' * 32}', 'evidence.v1', :p, :pr, 'aoi_measurement', '{{}}', 'n/a', '[]', 'x', :c)",
    ]
    for sql in bad:
        with pytest.raises(DBAPIError), engine.begin() as conn:
            conn.execute(text(sql), base)


def test_generic_evidence_endpoint_serves_cv_limitation_text(engine: Engine, persisted):
    from aether.api.app import create_app

    det = next(e for e in persisted["a"].evidence if e.kind == "model_detection")
    client = TestClient(create_app())
    r = client.get(f"/api/v1/evidence/{det.evidence_id}")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["kind"] == "model_detection" and body["analysis_run_id"] is None
    texts = {lim["code"]: lim["text"] for lim in body["limitations"]}
    assert "not probabilities" in texts["cv_score_uncalibrated"]


def test_migration_0004_downgrade_restores_0003_and_upgrade_restores_head(engine: Engine, persisted):
    cfg = _cfg()

    def defs() -> dict[str, str]:
        with engine.connect() as conn:
            return {
                r[0]: r[1]
                for r in conn.execute(
                    text(
                        "SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE conname IN "
                        "('evidence_kind_check', 'evidence_check', 'processing_runs_kind_check', 'artifacts_kind_check', "
                        "'artifacts_check', 'measurements_unit_check')"
                    )
                )
            }

    phase_rows = _q(engine, "SELECT count(*) AS n FROM evidence WHERE cv_run_id IS NULL")[0]["n"]
    try:
        command.downgrade(cfg, "0003")
        engine.dispose()
        assert "cv_runs" not in set(inspect(engine).get_table_names())
        cols = {c["name"] for c in inspect(engine).get_columns("evidence")}
        assert "cv_run_id" not in cols
        at_0003 = defs()
        assert all("cv_" not in v and "'d'" not in v for v in at_0003.values())
        assert _q(engine, "SELECT count(*) AS n FROM evidence")[0]["n"] == phase_rows  # Phase rows intact
        assert _q(engine, "SELECT count(*) AS n FROM processing_runs WHERE kind = 'cv'")[0]["n"] == 0
    finally:
        command.upgrade(cfg, "head")
        engine.dispose()
    assert "cv_runs" in set(inspect(engine).get_table_names())
    head = defs()
    for name, v in at_0003.items():
        assert v != head[name]  # widened as a strict superset at head
    with engine.connect() as conn:
        assert conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "0004"
    json.dumps(head)


def test_stage_d_onnx_synthetic_run_persists_with_its_identity_and_synthetic_marking(
    engine: Engine, change_world, tmp_path_factory: pytest.TempPathFactory
):
    """Stage D: a run from the test-generated ONNX model persists like any CV run, flagged synthetic end to end."""
    from aether.cv.onnx_detector import OnnxDetector
    from tests import cv_onnx_fixture as F

    mp, mo, m = F.write(tmp_path_factory.mktemp("onnx_db"))
    det = OnnxDetector.from_files(mp, mo)
    out = P.detect(change_world["aoi"], _cand("a"), det)
    rec = persist_detection(engine, change_world["store"], change_world["aoi"], out, settings=ON)
    row = _q(engine, "SELECT synthetic, inputs, kind FROM cv_runs WHERE id = :i", i=rec.cv_run_id)[0]
    assert row["synthetic"] is True and row["kind"] == "cv_detection"
    ident = row["inputs"]["detector"]
    assert ident["detector_kind"] == "onnx" and ident["model_sha256"] == m["model_sha256"]
    assert ident["manifest"]["artifact_class"] == "synthetic_test" and ident["runtime"]["version"] == "1.32.0"
    evs = _q(engine, "SELECT kind, limitations, analysis_run_id FROM evidence WHERE cv_run_id = :i", i=rec.cv_run_id)
    assert evs and all(e["analysis_run_id"] is None for e in evs)
    assert all(
        "cv_synthetic_detector" in {lim["code"] for lim in e["limitations"]} for e in evs if e["kind"] != "cv_source_image"
    )
    steps = _q(
        engine,
        "SELECT pr.steps FROM processing_runs pr JOIN cv_runs c ON c.processing_run_id = pr.id WHERE c.id = :i",
        i=rec.cv_run_id,
    )[0]["steps"]
    inf = next(s for s in steps if s["kind"] == "cv_inference")
    assert inf["platform"]["onnxruntime"] == "1.32.0" and inf["detector"]["manifest"]["decoder_version"]
    assert build_analyst_packet(engine, change_world["run_id"]) == change_world["packet_before"]
