"""CV evidence layer (ADR-025; Stage C): ``cv_runs`` and additive widening of the evidence model.

**Additive only.** Every existing CHECK is replaced by a strict superset, so no existing row changes meaning:
- ``evidence.kind`` adds the seven CV kinds; the ``analysis_run_id``-nullable list adds the CV kinds.
- ``processing_runs.kind`` adds ``cv``.
- ``artifacts.kind`` adds the CV JSON/GeoPackage kinds and exempts them from the raster-metadata rule.
- ``measurements.unit`` adds ``d`` (days, for temporal offsets).

New:
- ``evidence.cv_run_id``: NULL for every existing row; required exactly for CV kinds, which must have NULL
  ``analysis_run_id``. ``analyst.v2`` reads evidence by ``analysis_run_id`` or ``aoi_measurement`` only, so it can
  never see CV rows.
- ``cv_runs``: one immutable row per CV run. ``request_key`` is unique (idempotency); no secrets, imagery or weights
  are stored.

Phase 1/2/3 tables, rows, triggers and the 0001–0003 migrations are not otherwise touched. Downgrade removes CV rows
(only they use the widened values), then restores the original constraints byte-for-byte.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-05
"""

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

_OLD_EVIDENCE_KINDS = (
    "'aoi_measurement', 'catalog_query', 'scene_metadata', 'coverage_statistic', "
    "'index_statistic', 'coregistration_check', 'change_event', 'change_summary'"
)
_CV_EVIDENCE_KINDS = (
    "'cv_source_image', 'model_detection', 'cv_detection_summary', 'cv_match', "
    "'cv_comparison_summary', 'cv_fusion', 'cv_fusion_summary'"
)
_OLD_ARTIFACT_KINDS = (
    "'window_cog', 'composite', 'n_valid', 'index', 'delta', 'z', 'category', "
    "'event_label', 'joint_valid', 'vector_gpkg', 'report_html', 'report_json'"
)
_CV_ARTIFACT_KINDS = "'cv_detections_json', 'cv_detections_gpkg', 'cv_matches_json', 'cv_fusion_json'"
_OLD_UNITS = "'m2', 'm', 'count', '1', 'deg', 'px'"

UPGRADE = f"""
CREATE TABLE cv_runs (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  project_id uuid NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  aoi_id uuid NOT NULL REFERENCES aois(id) ON DELETE CASCADE,
  kind text NOT NULL CHECK (kind IN ('cv_detection', 'cv_comparison', 'cv_fusion')),
  request_key text NOT NULL UNIQUE CHECK (request_key ~ '^[0-9a-f]{{64}}$'),
  versions jsonb NOT NULL,
  parameters jsonb NOT NULL,
  inputs jsonb NOT NULL,
  outcome text NOT NULL CHECK (outcome IN ('ok', 'cv_detection_cap_exceeded', 'cv_fusion_temporal_offset_exceeded',
                                           'cv_fusion_cap_exceeded')),
  synthetic boolean NOT NULL,
  result_sha256 text NOT NULL CHECK (result_sha256 ~ '^[0-9a-f]{{64}}$'),
  input_cv_run_ids uuid[] NOT NULL DEFAULT '{{}}',
  change_run_id uuid REFERENCES analysis_runs(id) ON DELETE CASCADE,
  processing_run_id uuid NOT NULL REFERENCES processing_runs(id) ON DELETE CASCADE,
  created_at timestamptz NOT NULL DEFAULT now(),
  CHECK ((kind = 'cv_fusion') = (change_run_id IS NOT NULL)),
  CHECK (kind = 'cv_detection' OR cardinality(input_cv_run_ids) >= 1)
);
CREATE INDEX cv_runs_aoi_ix ON cv_runs (aoi_id, kind);
CREATE INDEX cv_runs_change_run_ix ON cv_runs (change_run_id);
CREATE TRIGGER cv_runs_immutable BEFORE UPDATE OR DELETE ON cv_runs
  FOR EACH ROW EXECUTE FUNCTION aether_reject_mutation();

ALTER TABLE processing_runs DROP CONSTRAINT processing_runs_kind_check;
ALTER TABLE processing_runs ADD CONSTRAINT processing_runs_kind_check
  CHECK (kind IN ('aoi_measure', 'ingest', 'analysis', 'cv'));

ALTER TABLE artifacts DROP CONSTRAINT artifacts_kind_check;
ALTER TABLE artifacts ADD CONSTRAINT artifacts_kind_check CHECK (kind IN ({_OLD_ARTIFACT_KINDS}, {_CV_ARTIFACT_KINDS}));
ALTER TABLE artifacts DROP CONSTRAINT artifacts_check;
ALTER TABLE artifacts ADD CONSTRAINT artifacts_check CHECK (
  kind IN ('vector_gpkg', 'report_html', 'report_json', {_CV_ARTIFACT_KINDS}) OR (
    crs_epsg IS NOT NULL AND transform IS NOT NULL AND width IS NOT NULL AND height IS NOT NULL
    AND dtype IS NOT NULL AND resolution_m IS NOT NULL AND band_names IS NOT NULL));

ALTER TABLE evidence ADD COLUMN cv_run_id uuid REFERENCES cv_runs(id) ON DELETE CASCADE;
ALTER TABLE evidence DROP CONSTRAINT evidence_kind_check;
ALTER TABLE evidence ADD CONSTRAINT evidence_kind_check CHECK (kind IN ({_OLD_EVIDENCE_KINDS}, {_CV_EVIDENCE_KINDS}));
ALTER TABLE evidence DROP CONSTRAINT evidence_check;
ALTER TABLE evidence ADD CONSTRAINT evidence_check
  CHECK (analysis_run_id IS NOT NULL OR kind IN ('aoi_measurement', 'scene_metadata', 'catalog_query', {_CV_EVIDENCE_KINDS}));
ALTER TABLE evidence ADD CONSTRAINT evidence_cv_run_check CHECK (
  (kind IN ({_CV_EVIDENCE_KINDS})) = (cv_run_id IS NOT NULL)
  AND (cv_run_id IS NULL OR analysis_run_id IS NULL));
CREATE INDEX evidence_cv_run_ix ON evidence (cv_run_id) WHERE cv_run_id IS NOT NULL;

ALTER TABLE measurements DROP CONSTRAINT measurements_unit_check;
ALTER TABLE measurements ADD CONSTRAINT measurements_unit_check CHECK (unit IN ({_OLD_UNITS}, 'd'));
"""

DOWNGRADE = f"""
SET LOCAL aether.project_delete = 'on';
DELETE FROM evidence WHERE cv_run_id IS NOT NULL;
DELETE FROM cv_runs;
DELETE FROM artifacts WHERE kind IN ({_CV_ARTIFACT_KINDS});
DELETE FROM processing_runs WHERE kind = 'cv';
SET LOCAL aether.project_delete = 'off';
SET CONSTRAINTS ALL IMMEDIATE;  -- flush deferred FK checks so the ALTERs below can run

ALTER TABLE measurements DROP CONSTRAINT measurements_unit_check;
ALTER TABLE measurements ADD CONSTRAINT measurements_unit_check CHECK (unit IN ({_OLD_UNITS}));

DROP INDEX IF EXISTS evidence_cv_run_ix;
ALTER TABLE evidence DROP CONSTRAINT evidence_cv_run_check;
ALTER TABLE evidence DROP CONSTRAINT evidence_check;
ALTER TABLE evidence ADD CONSTRAINT evidence_check
  CHECK (analysis_run_id IS NOT NULL OR kind IN ('aoi_measurement', 'scene_metadata', 'catalog_query'));
ALTER TABLE evidence DROP CONSTRAINT evidence_kind_check;
ALTER TABLE evidence ADD CONSTRAINT evidence_kind_check CHECK (kind IN ({_OLD_EVIDENCE_KINDS}));
ALTER TABLE evidence DROP COLUMN cv_run_id;

ALTER TABLE artifacts DROP CONSTRAINT artifacts_check;
ALTER TABLE artifacts ADD CONSTRAINT artifacts_check CHECK (
  kind IN ('vector_gpkg', 'report_html', 'report_json') OR (
    crs_epsg IS NOT NULL AND transform IS NOT NULL AND width IS NOT NULL AND height IS NOT NULL
    AND dtype IS NOT NULL AND resolution_m IS NOT NULL AND band_names IS NOT NULL));
ALTER TABLE artifacts DROP CONSTRAINT artifacts_kind_check;
ALTER TABLE artifacts ADD CONSTRAINT artifacts_kind_check CHECK (kind IN ({_OLD_ARTIFACT_KINDS}));

ALTER TABLE processing_runs DROP CONSTRAINT processing_runs_kind_check;
ALTER TABLE processing_runs ADD CONSTRAINT processing_runs_kind_check CHECK (kind IN ('aoi_measure', 'ingest', 'analysis'));

DROP TABLE IF EXISTS cv_runs;
"""


def upgrade() -> None:
    op.execute(UPGRADE)


def downgrade() -> None:
    op.execute(DOWNGRADE)
