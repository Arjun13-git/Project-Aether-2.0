"""Read-only loader for the analyst packet (C8A §3.2). Database access only; no transformation.

Selects exactly the columns the packet builder's source records declare, never ``*``: geometries,
artifact IDs, processing-run IDs, timestamps and other columns are not read, so they cannot leak.
The queries run in a ``READ ONLY`` transaction; packet construction cannot change any Phase 1/2 row.
"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import Connection, Engine, text

from aether.analyst.packet import (
    AnalystPacket,
    EvidenceSource,
    MeasurementSource,
    RunSource,
    build_packet,
    check_eligibility,
)
from aether.domain.errors import NotFound

_EVIDENCE_COLUMNS = "evidence_id, project_id, analysis_run_id, kind, facts, limitations, confidence_band, content_sha256"


def load_run(conn: Connection, run_id: uuid.UUID) -> RunSource:
    row = (
        conn.execute(
            text(
                """SELECT id, project_id, aoi_id, type, status, outcome,
                  lower(period_a) AS period_a_start, upper(period_a) - 1 AS period_a_end,
                  lower(period_b) AS period_b_start, upper(period_b) - 1 AS period_b_end, algorithm_versions
               FROM analysis_runs WHERE id = :id"""
            ),
            {"id": run_id},
        )
        .mappings()
        .first()
    )
    if row is None:
        raise NotFound("analysis run", str(run_id))
    return RunSource(**dict(row))


def _evidence(rows: Any) -> list[EvidenceSource]:
    return [EvidenceSource(**dict(r)) for r in rows]


def build_analyst_packet(engine: Engine, run_id: uuid.UUID) -> AnalystPacket:
    """Eligibility first (no evidence is read for an ineligible run), then the packet."""
    with engine.connect() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        run = load_run(conn, run_id)
        check_eligibility(run)
        run_ev = _evidence(
            conn.execute(
                text(f"SELECT {_EVIDENCE_COLUMNS} FROM evidence WHERE analysis_run_id = :r ORDER BY evidence_id"), {"r": run.id}
            )
            .mappings()
            .all()
        )
        aoi_ev = _evidence(
            conn.execute(
                text(
                    f"""SELECT {_EVIDENCE_COLUMNS} FROM evidence
                    WHERE kind = 'aoi_measurement' AND facts->>'aoi_id' = :a ORDER BY evidence_id"""
                ),
                {"a": str(run.aoi_id)},
            )
            .mappings()
            .all()
        )
        ids = [e.evidence_id for e in (*run_ev, *aoi_ev)]
        ms = [
            MeasurementSource(**dict(r))
            for r in conn.execute(
                text(
                    """SELECT measurement_id, evidence_id, quantity, statistic, status, value, unavailable_reason, unit,
                      denominator_quantity, denominator_measurement_id, n_samples
                   FROM measurements WHERE evidence_id = ANY(:ids) ORDER BY measurement_id"""
                ),
                {"ids": ids},
            ).mappings()
        ]
        conn.rollback()
    return build_packet(run, run_ev, aoi_ev, ms)
