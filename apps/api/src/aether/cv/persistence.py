"""CV persistence (migration 0004): one transaction per CV run, idempotent by ``request_key``.

Gated by ``AETHER_CV_DETECTION_ENABLED`` (default off): with the flag off, every entry point refuses with
``cv_disabled`` before touching the database. A run is written atomically:
processing run → content-addressed artifacts → ``cv_runs`` → evidence and measurements.
A second request with the same key returns the existing run, so nothing is duplicated. No secrets, imagery or
weights are persisted; synthetic windows are not stored at all (source §5).
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import numpy as np
from pyogrio import raw
from rasterio import open as rio_open
from shapely import from_wkb
from sqlalchemy import Connection, Engine, text

from aether.cv import versions as V
from aether.cv.artifacts import FileArtifact, write_bytes, write_detections_gpkg, writer_metadata
from aether.cv.errors import CvRefused
from aether.cv.evidence import CvEvidence, refuse_unless_enabled
from aether.cv.fusion import JointValidGrid, SpectralContext, SpectralEvent
from aether.cv.pipeline import ComparisonOutput, DetectionOutput, FusionOutput
from aether.cv.registry import CV_LIMITATIONS
from aether.evidence.provenance import code_version, environment
from aether.settings import Settings, get_settings
from aether.storage.store import ObjectStore


@dataclass(frozen=True)
class Persisted:
    cv_run_id: uuid.UUID
    request_key: str
    created: bool


def _j(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _existing(conn: Connection, request_key: str) -> uuid.UUID | None:
    return conn.execute(text("SELECT id FROM cv_runs WHERE request_key = :k"), {"k": request_key}).scalar()


def _store(store: ObjectStore, art: FileArtifact) -> FileArtifact:
    ref = store.put_file(art.path, art.ext)
    if ref.sha256 != art.sha256:  # pragma: no cover - content addressing invariant
        raise RuntimeError("artifact hash changed while storing")
    return FileArtifact(art.path, ref.sha256, ref.bytes, art.media_type, art.ext)


def _insert_artifact(conn: Connection, run_id: uuid.UUID, art: FileArtifact, kind: str, store: ObjectStore) -> uuid.UUID:
    existing = conn.execute(text("SELECT id FROM artifacts WHERE sha256 = :s"), {"s": art.sha256}).scalar()
    if existing is not None:
        return existing
    uri = f"file://{store.open_read_path(art.sha256, art.ext)}"
    return conn.execute(
        text(
            """INSERT INTO artifacts (sha256, uri, media_type, bytes, kind, produced_by_run_id)
               VALUES (:sha, :uri, :mt, :b, :k, :run) RETURNING id"""
        ),
        {"sha": art.sha256, "uri": uri, "mt": art.media_type, "b": art.bytes, "k": kind, "run": run_id},
    ).scalar_one()


def _processing_run(
    conn: Connection, project_id: uuid.UUID, steps: list[dict[str, Any]], params: dict[str, Any], started: datetime
) -> uuid.UUID:
    env = {**environment(), **writer_metadata()}
    return conn.execute(
        text(
            """INSERT INTO processing_runs (project_id, analysis_run_id, kind, algorithm_versions, parameters,
                 parameters_hash, grid_hash, code_version, environment, steps, timings, started_at, completed_at)
               VALUES (:p, NULL, 'cv', CAST(:av AS jsonb), CAST(:par AS jsonb), :ph, NULL, :cv, CAST(:env AS jsonb),
                 CAST(:st AS jsonb), '{}'::jsonb, :sa, :ca) RETURNING id"""
        ),
        {
            "p": project_id,
            "av": _j(dict(V.VERSIONS)),
            "par": _j(params),
            "ph": _hash(params),
            "cv": code_version(),
            "env": _j(env),
            "st": _j(steps),
            "sa": started,
            "ca": datetime.now(UTC),
        },
    ).scalar_one()


def _hash(obj: Any) -> str:
    from aether.cv.canonical import canonical_sha256

    return canonical_sha256(obj)


def _insert_evidence(
    conn: Connection,
    ev: CvEvidence,
    *,
    project_id: uuid.UUID,
    cv_run_id: uuid.UUID,
    processing_run_id: uuid.UUID,
    artifacts: dict[str, uuid.UUID],
    parameters_hash: str,
) -> None:
    conn.execute(
        text(
            """INSERT INTO evidence (evidence_id, schema_version, project_id, analysis_run_id, processing_run_id, kind,
                 geom, geometry_artifact_id, facts, confidence_band, limitations, artifact_ids, content_sha256, cv_run_id)
               VALUES (:id, :sv, :p, NULL, :pr, :k,
                 CASE WHEN CAST(:g AS text) IS NULL THEN NULL ELSE ST_SetSRID(ST_GeomFromGeoJSON(CAST(:g AS text)), 4326) END,
                 :gart, CAST(:f AS jsonb), 'n/a', CAST(:l AS jsonb), CAST(:art AS uuid[]), :h, :cvr)"""
        ),
        {
            "id": ev.evidence_id,
            "sv": "evidence.v1",
            "p": project_id,
            "pr": processing_run_id,
            "k": ev.kind,
            "g": _j(ev.geometry) if ev.geometry else None,
            "gart": artifacts[ev.geometry_artifact_key] if ev.geometry_artifact_key else None,
            "f": _j(ev.facts),
            "l": _j([{"code": c, "blocking": CV_LIMITATIONS[c].blocking} for c in ev.limitations]),
            "art": [str(artifacts[k]) for k in ev.artifact_keys],
            "h": ev.content_sha256(str(processing_run_id)),
            "cvr": cv_run_id,
        },
    )
    for m in ev.measurements:
        dm = None
        if m.denominator:
            dm = next(x.measurement_id for x in ev.measurements if x.quantity == m.denominator)
        conn.execute(
            text(
                """INSERT INTO measurements (measurement_id, evidence_id, quantity, statistic, status, value,
                     unavailable_reason, unit, denominator_quantity, denominator_measurement_id, n_samples, region,
                     geometry_evidence_id, method, parameters_hash, processing_run_id)
                   VALUES (:id, :ev, :q, :st, 'available', :v, NULL, :u, :dq, :dm, NULL, :reg, NULL, :meth, :ph, :pr)"""
            ),
            {
                "id": m.measurement_id,
                "ev": ev.evidence_id,
                "q": m.quantity,
                "st": m.statistic,
                "v": float(m.value),
                "u": m.unit,
                "dq": m.denominator,
                "dm": dm,
                "reg": m.region,
                "meth": m.method,
                "ph": parameters_hash,
                "pr": processing_run_id,
            },
        )


def _write_run(
    engine: Engine,
    *,
    aoi: dict[str, Any],
    kind: str,
    request_key: str,
    params: dict[str, Any],
    inputs: dict[str, Any],
    outcome: str,
    synthetic: bool,
    result_sha256: str,
    steps: list[dict[str, Any]],
    files: list[tuple[str, FileArtifact]],
    evidence: tuple[CvEvidence, ...],
    store: ObjectStore,
    input_run_ids: list[uuid.UUID],
    change_run_id: uuid.UUID | None = None,
) -> Persisted:
    started = datetime.now(UTC)
    with engine.begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"), {"k": request_key})
        found = _existing(conn, request_key)
        if found is not None:
            for _, f in files:
                f.path.unlink(missing_ok=True)  # idempotent hit: discard the freshly written temp files
            return Persisted(found, request_key, False)
        project_id = aoi["project_id"]
        pr = _processing_run(conn, project_id, steps, params, started)
        arts = {key: _insert_artifact(conn, pr, _store(store, f), key, store) for key, f in files}
        cv_run_id = conn.execute(
            text(
                """INSERT INTO cv_runs (project_id, aoi_id, kind, request_key, versions, parameters, inputs, outcome,
                     synthetic, result_sha256, input_cv_run_ids, change_run_id, processing_run_id)
                   VALUES (:p, :a, :k, :rk, CAST(:v AS jsonb), CAST(:par AS jsonb), CAST(:inp AS jsonb), :o, :syn, :rs,
                     CAST(:ins AS uuid[]), :cr, :pr) RETURNING id"""
            ),
            {
                "p": project_id,
                "a": aoi["id"],
                "k": kind,
                "rk": request_key,
                "v": _j(dict(V.VERSIONS)),
                "par": _j(params),
                "inp": _j(inputs),
                "o": outcome,
                "syn": synthetic,
                "rs": result_sha256,
                "ins": [str(i) for i in input_run_ids],
                "cr": change_run_id,
                "pr": pr,
            },
        ).scalar_one()
        ph = _hash(params)
        for ev in evidence:
            _insert_evidence(
                conn, ev, project_id=project_id, cv_run_id=cv_run_id, processing_run_id=pr, artifacts=arts, parameters_hash=ph
            )
    return Persisted(cv_run_id, request_key, True)


def _enabled(settings: Settings | None) -> None:
    refuse_unless_enabled((settings or get_settings()).cv_detection_enabled)


def persist_detection(
    engine: Engine, store: ObjectStore, aoi: dict[str, Any], out: DetectionOutput, *, settings: Settings | None = None
) -> Persisted:
    _enabled(settings)
    from aether.cv.postprocess import provenance_steps

    run = out.run
    if not run.image.synthetic:
        # source §5/§8: a real window must be stored as a content-addressed artifact referenced by its evidence.
        # That storage (an additive artifact kind) is not built in Stage D, so real-source runs are never persisted.
        msg = "persisting real NAIP runs is not enabled: window artifact storage is not implemented"
        raise CvRefused("cv_source_not_allowed", msg)
    js = write_bytes(store.tmp_path(".json"), run.canonical_bytes)
    gp = write_detections_gpkg(store.tmp_path(".gpkg"), run)
    return _write_run(
        engine,
        aoi=aoi,
        kind="cv_detection",
        request_key=out.request_key,
        params=V.postprocess_parameters(),
        inputs={
            "source": run.image.window_identity(),
            "acquisition_date": run.image.acquisition_date.isoformat(),
            "detector": run.inference.identity.as_dict(),
        },
        outcome=run.outcome,
        synthetic=run.image.synthetic or run.inference.identity.synthetic,
        result_sha256=run.detections_sha256,
        steps=provenance_steps(run),
        files=[("cv_detections_json", js), ("cv_detections_gpkg", gp)],
        evidence=out.evidence,
        store=store,
        input_run_ids=[],
    )


def _run_id(engine: Engine, request_key: str) -> uuid.UUID:
    with engine.connect() as conn:
        rid = _existing(conn, request_key)
    if rid is None:
        raise CvRefused("cv_fusion_cv_run_invalid", "input CV run is not persisted")
    return rid


def persist_comparison(
    engine: Engine,
    store: ObjectStore,
    aoi: dict[str, Any],
    a: DetectionOutput,
    b: DetectionOutput,
    out: ComparisonOutput,
    *,
    settings: Settings | None = None,
) -> Persisted:
    _enabled(settings)
    from aether.cv.match import provenance_steps

    ids = [_run_id(engine, a.request_key), _run_id(engine, b.request_key)]
    js = write_bytes(store.tmp_path(".json"), out.result.canonical_bytes)
    return _write_run(
        engine,
        aoi=aoi,
        kind="cv_comparison",
        request_key=out.request_key,
        params=V.match_parameters(),
        inputs={"detection_request_keys": [a.request_key, b.request_key]},
        outcome="ok",
        synthetic=a.run.image.synthetic or b.run.image.synthetic or a.run.inference.identity.synthetic,
        result_sha256=out.result.matches_sha256,
        steps=provenance_steps(out.result),
        files=[("cv_matches_json", js)],
        evidence=out.evidence,
        store=store,
        input_run_ids=ids,
    )


def persist_fusion(
    engine: Engine,
    store: ObjectStore,
    aoi: dict[str, Any],
    cv_request_key: str,
    out: FusionOutput,
    *,
    synthetic: bool,
    settings: Settings | None = None,
) -> Persisted:
    _enabled(settings)
    from aether.cv.fusion import provenance_steps

    js = write_bytes(store.tmp_path(".json"), out.result.canonical_bytes)
    return _write_run(
        engine,
        aoi=aoi,
        kind="cv_fusion",
        request_key=out.request_key,
        params=V.fusion_parameters(),
        inputs={"cv_request_key": cv_request_key, "change_run_id": out.result.change_run_id},
        outcome=out.result.outcome,
        synthetic=synthetic,
        result_sha256=out.result.fusion_sha256,
        steps=provenance_steps(out.result),
        files=[("cv_fusion_json", js)],
        evidence=out.evidence,
        store=store,
        input_run_ids=[_run_id(engine, cv_request_key)],
        change_run_id=uuid.UUID(out.result.change_run_id),
    )


# --- Phase 2 change run, read-only --------------------------------------------------------------------------


def _daterange(r: Any) -> tuple[date, date]:
    # daterange is canonical [lower, upper); the inclusive end is upper − 1 day
    from datetime import timedelta

    return r.lower, r.upper - timedelta(days=1)


def load_spectral_context(conn: Connection, store: ObjectStore, change_run_id: uuid.UUID) -> tuple[SpectralContext, str]:
    """Read a persisted Phase 2 change run without modifying anything; return the context and its idempotency key."""
    run = (
        conn.execute(
            text(
                """SELECT id, aoi_id, type, status, outcome, period_a, period_b, idempotency_key
                   FROM analysis_runs WHERE id = :r"""
            ),
            {"r": change_run_id},
        )
        .mappings()
        .first()
    )
    if run is None or run["type"] != "change":
        raise CvRefused("cv_fusion_change_run_invalid", "not a Phase 2 change run")
    arts = {
        r["kind"]: dict(r)
        for r in conn.execute(
            text(
                """SELECT DISTINCT a.kind, a.sha256, a.crs_epsg, a.transform
                   FROM evidence e JOIN artifacts a ON a.id = ANY(e.artifact_ids) OR a.id = e.geometry_artifact_id
                   WHERE e.analysis_run_id = :r AND a.kind IN ('joint_valid', 'vector_gpkg')"""
            ),
            {"r": change_run_id},
        ).mappings()
    }
    if run["status"] != "succeeded" or run["outcome"] != "completed" or "joint_valid" not in arts:
        ctx_status = run["status"] if run["status"] != "succeeded" or run["outcome"] != "completed" else "incomplete"
        raise CvRefused("cv_fusion_change_run_invalid", f"change run is not a completed run with artifacts ({ctx_status})")
    jv = arts["joint_valid"]
    with rio_open(store.open_read_path(jv["sha256"], "tif")) as ds:
        mask = ds.read(1).astype(bool)
        t = ds.transform
        epsg = int(ds.crs.to_epsg())
    geoms: dict[int, Any] = {}
    if "vector_gpkg" in arts:
        _, _, wkb, fields = raw.read(store.open_read_path(arts["vector_gpkg"]["sha256"], "gpkg"), layer="change_events")[0:4]
        labels = fields[0]
        geoms = {int(lbl): from_wkb(g) for lbl, g in zip(labels, wkb, strict=True)}
    events = []
    for r in conn.execute(
        text(
            """SELECT e.evidence_id, ce.category, e.confidence_band, (e.facts->>'event_label')::int AS event_label
               FROM change_events ce JOIN evidence e ON e.evidence_id = ce.evidence_id
               WHERE ce.analysis_run_id = :r ORDER BY (e.facts->>'event_label')::int"""
        ),
        {"r": change_run_id},
    ).mappings():
        events.append(
            SpectralEvent(r["evidence_id"], r["event_label"], r["category"], r["confidence_band"], geoms[r["event_label"]])
        )
    ctx = SpectralContext(
        change_run_id=str(run["id"]),
        aoi_id=str(run["aoi_id"]),
        type=run["type"],
        status=run["status"],
        outcome=run["outcome"],
        epsg=epsg,
        period_a=_daterange(run["period_a"]),
        period_b=_daterange(run["period_b"]),
        events=tuple(events),
        joint_valid=JointValidGrid(epsg, (t.a, t.b, t.c, t.d, t.e, t.f), np.asarray(mask)),
    )
    return ctx, str(run["idempotency_key"])
