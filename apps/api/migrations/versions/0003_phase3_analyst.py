"""Phase 3.0 analyst persistence (C8A §11, DATA-MODEL Phase 3.0 additions, Resolution §O S6-1–S6-10).

Tables: ``analyst_packets`` (canonical packet bytes bound to their sha256, D5), ``analyst_sessions`` (request
identity, consent, lifecycle; one non-failed session per request key and generation, D6),
``analyst_messages`` (one immutable row per provider attempt), ``analyst_assessments`` (the exact rendered
bytes of a completed session, S6-1), ``claims`` and ``claim_evidence`` (C7 claim chain; ``report_id``
arrives in Phase 4, S6-8). No Phase 1/2 table is altered; ``jobs.kind = 'analyst_turn'`` already exists.

Session rows are mutable only in their lifecycle columns and only along
``queued → running → terminal`` or ``queued → failed``; terminal rows are immutable. Every other new
table is append-only.

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-29
"""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

UPGRADE = r"""
CREATE TABLE analyst_packets (
  packet_sha256 text PRIMARY KEY CHECK (packet_sha256 ~ '^[0-9a-f]{64}$'),
  packet_version text NOT NULL CHECK (packet_version = 'analyst.packet.v2'),
  analysis_run_id uuid NOT NULL REFERENCES analysis_runs(id) ON DELETE CASCADE,
  aoi_id uuid NOT NULL REFERENCES aois(id) ON DELETE CASCADE,
  canonical_json text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  CHECK (encode(sha256(convert_to(canonical_json, 'UTF8')), 'hex') = packet_sha256)
);
CREATE INDEX analyst_packets_run_ix ON analyst_packets (analysis_run_id);
CREATE TRIGGER analyst_packets_immutable BEFORE UPDATE OR DELETE ON analyst_packets
  FOR EACH ROW EXECUTE FUNCTION aether_reject_mutation();

CREATE TABLE analyst_sessions (
  id uuid PRIMARY KEY,
  project_id uuid NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
  analysis_run_id uuid NOT NULL REFERENCES analysis_runs(id) ON DELETE CASCADE,
  aoi_id uuid NOT NULL REFERENCES aois(id) ON DELETE CASCADE,
  mode text NOT NULL CHECK (mode = 'run_assessment'),
  task text NOT NULL CHECK (task = 'run_assessment'),
  packet_sha256 text NOT NULL REFERENCES analyst_packets(packet_sha256) ON DELETE CASCADE,
  versions jsonb NOT NULL,
  prompt_sha256 text NOT NULL CHECK (prompt_sha256 ~ '^[0-9a-f]{64}$'),
  response_schema_sha256 text NOT NULL CHECK (response_schema_sha256 ~ '^[0-9a-f]{64}$'),
  provider text NOT NULL,
  provider_tier text NOT NULL CHECK (provider_tier IN ('free', 'paid', 'not_applicable')),
  adapter_version text NOT NULL,
  model_id text NOT NULL,
  model_config jsonb NOT NULL,
  generation int NOT NULL DEFAULT 1 CHECK (generation >= 1),
  request_key text NOT NULL CHECK (request_key ~ '^[0-9a-f]{64}$'),
  consent jsonb NOT NULL CHECK (
    jsonb_typeof(consent) = 'object'
    AND consent ?& ARRAY['disclosure_version', 'provider_tier', 'acknowledged_at']
    AND consent->>'provider_tier' = provider_tier
  ),
  status text NOT NULL CHECK (status IN ('queued', 'running', 'completed', 'invalid_output', 'failed')),
  job_id uuid REFERENCES jobs(id) ON DELETE SET NULL,
  error jsonb,
  created_at timestamptz NOT NULL DEFAULT now(),
  started_at timestamptz,
  finished_at timestamptz,
  CHECK ((status IN ('completed', 'invalid_output', 'failed')) = (finished_at IS NOT NULL)),
  CHECK (status <> 'completed' OR error IS NULL),
  CHECK (status <> 'failed' OR error->>'code' IN ('provider_unavailable', 'rate_limited', 'provider_error',
                                                  'deadline_exceeded', 'interrupted', 'cancelled', 'internal_error'))
);
CREATE UNIQUE INDEX analyst_sessions_request_key_uq ON analyst_sessions (request_key, generation) WHERE status <> 'failed';
CREATE INDEX analyst_sessions_run_ix ON analyst_sessions (analysis_run_id, created_at);
CREATE INDEX analyst_sessions_job_ix ON analyst_sessions (job_id);

-- Lifecycle guard: only status/error/job_id/started_at/finished_at may change, only forward, never after a
-- terminal state. Deletion only through the project-deletion cascade.
CREATE FUNCTION aether_analyst_session_guard() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF TG_OP = 'DELETE' THEN
    IF current_setting('aether.project_delete', true) = 'on' THEN
      RETURN OLD;
    END IF;
    RAISE EXCEPTION 'immutable_row: DELETE on analyst_sessions is not allowed' USING ERRCODE = 'check_violation';
  END IF;
  IF (NEW.id, NEW.project_id, NEW.analysis_run_id, NEW.aoi_id, NEW.mode, NEW.task, NEW.packet_sha256, NEW.versions,
      NEW.prompt_sha256, NEW.response_schema_sha256, NEW.provider, NEW.provider_tier, NEW.adapter_version, NEW.model_id,
      NEW.model_config, NEW.generation, NEW.request_key, NEW.consent, NEW.created_at)
     IS DISTINCT FROM
     (OLD.id, OLD.project_id, OLD.analysis_run_id, OLD.aoi_id, OLD.mode, OLD.task, OLD.packet_sha256, OLD.versions,
      OLD.prompt_sha256, OLD.response_schema_sha256, OLD.provider, OLD.provider_tier, OLD.adapter_version, OLD.model_id,
      OLD.model_config, OLD.generation, OLD.request_key, OLD.consent, OLD.created_at) THEN
    RAISE EXCEPTION 'immutable_row: analyst_sessions identity columns cannot change' USING ERRCODE = 'check_violation';
  END IF;
  IF OLD.status IN ('completed', 'invalid_output', 'failed') THEN
    IF NEW IS DISTINCT FROM OLD AND current_setting('aether.project_delete', true) IS DISTINCT FROM 'on' THEN
      RAISE EXCEPTION 'immutable_row: terminal analyst session' USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
  END IF;
  IF NOT ((OLD.status = NEW.status)
          OR (OLD.status = 'queued' AND NEW.status IN ('running', 'failed'))
          OR (OLD.status = 'running' AND NEW.status IN ('completed', 'invalid_output', 'failed'))) THEN
    RAISE EXCEPTION 'invalid_transition: analyst session % -> %', OLD.status, NEW.status USING ERRCODE = 'check_violation';
  END IF;
  RETURN NEW;
END $$;
CREATE TRIGGER analyst_sessions_guard BEFORE UPDATE OR DELETE ON analyst_sessions
  FOR EACH ROW EXECUTE FUNCTION aether_analyst_session_guard();

CREATE TABLE analyst_messages (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  session_id uuid NOT NULL REFERENCES analyst_sessions(id) ON DELETE CASCADE,
  attempt int NOT NULL CHECK (attempt IN (1, 2)),
  request_sha256 text NOT NULL CHECK (request_sha256 ~ '^[0-9a-f]{64}$'),
  raw_output text CHECK (raw_output IS NULL OR octet_length(raw_output) <= 65536),
  raw_output_truncated boolean NOT NULL,
  output_sha256 text CHECK (output_sha256 IS NULL OR output_sha256 ~ '^[0-9a-f]{64}$'),
  finish_state text CHECK (finish_state IS NULL OR finish_state IN ('stop', 'max_tokens', 'blocked', 'other')),
  validation jsonb,
  provider_response_id text,
  model_version text,
  tokens_in int,
  tokens_out int,
  tokens_thinking int,
  latency_ms int,
  transport_retries int NOT NULL CHECK (transport_retries BETWEEN 0 AND 3),
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (session_id, attempt),
  CHECK ((raw_output IS NULL) = (output_sha256 IS NULL)
         AND (raw_output IS NULL) = (finish_state IS NULL)
         AND (raw_output IS NULL) = (validation IS NULL)),
  CHECK (raw_output IS NOT NULL OR NOT raw_output_truncated)
);
CREATE TRIGGER analyst_messages_immutable BEFORE UPDATE OR DELETE ON analyst_messages
  FOR EACH ROW EXECUTE FUNCTION aether_reject_mutation();

CREATE TABLE analyst_assessments (
  session_id uuid PRIMARY KEY REFERENCES analyst_sessions(id) ON DELETE CASCADE,
  renderer_version text NOT NULL,
  precision_version text NOT NULL,
  canonical_json text NOT NULL,
  sha256 text NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
  CHECK (encode(sha256(convert_to(canonical_json, 'UTF8')), 'hex') = sha256)
);
CREATE TRIGGER analyst_assessments_immutable BEFORE UPDATE OR DELETE ON analyst_assessments
  FOR EACH ROW EXECUTE FUNCTION aether_reject_mutation();

CREATE TABLE claims (
  claim_id text PRIMARY KEY CHECK (claim_id ~ '^cl_[0-9a-f]{32}$'),
  analyst_message_id uuid NOT NULL REFERENCES analyst_messages(id) ON DELETE CASCADE,
  kind text NOT NULL CHECK (kind IN ('measurement', 'metadata', 'interpretation')),
  claim_type text NOT NULL,
  section text NOT NULL CHECK (section IN ('summary', 'finding', 'event')),
  params jsonb NOT NULL,
  template text NOT NULL,
  evidence_ids text[] NOT NULL CHECK (cardinality(evidence_ids) >= 1),
  measurement_ids text[] NOT NULL,
  event_evidence_id text,
  rendered_text text NOT NULL,
  renderer_version text NOT NULL,
  ordinal int NOT NULL CHECK (ordinal >= 0),
  validation_status text NOT NULL CHECK (validation_status = 'validated'),
  validation_errors jsonb NOT NULL DEFAULT '[]'::jsonb CHECK (validation_errors = '[]'::jsonb),
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (analyst_message_id, ordinal)
);
CREATE TRIGGER claims_immutable BEFORE UPDATE OR DELETE ON claims
  FOR EACH ROW EXECUTE FUNCTION aether_reject_mutation();

CREATE TABLE claim_evidence (
  claim_id text NOT NULL REFERENCES claims(claim_id) ON DELETE CASCADE,
  evidence_id text NOT NULL REFERENCES evidence(evidence_id) ON DELETE CASCADE,
  PRIMARY KEY (claim_id, evidence_id)
);
CREATE INDEX claim_evidence_evidence_ix ON claim_evidence (evidence_id);
CREATE TRIGGER claim_evidence_immutable BEFORE UPDATE OR DELETE ON claim_evidence
  FOR EACH ROW EXECUTE FUNCTION aether_reject_mutation();
"""

DOWNGRADE = r"""
DROP TABLE IF EXISTS claim_evidence, claims, analyst_assessments, analyst_messages, analyst_sessions, analyst_packets;
DROP FUNCTION IF EXISTS aether_analyst_session_guard();
"""


def upgrade() -> None:
    op.execute(UPGRADE)


def downgrade() -> None:
    op.execute(DOWNGRADE)
