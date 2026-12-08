"""Migration 0003 (Phase 3.0 analyst tables): downgrade removes only the analyst tables, upgrade restores them.

The test leaves the database at ``head`` so the rest of the session is unaffected.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, inspect, text

from tests.integration.conftest import TEST_URL

pytestmark = pytest.mark.db

ANALYST_TABLES = {"analyst_packets", "analyst_sessions", "analyst_messages", "analyst_assessments", "claims", "claim_evidence"}


def _cfg() -> Config:
    cfg = Config(str(Path(__file__).resolve().parents[2] / "alembic.ini"))
    cfg.attributes["url"] = TEST_URL
    return cfg


def _tables(engine: Engine) -> set[str]:
    engine.dispose()
    return set(inspect(engine).get_table_names())


def test_migration_0003_upgrade_downgrade_upgrade(engine: Engine):
    cfg = _cfg()
    try:
        # Pinned to the revision under test (0004 now follows it; ADR-025). Assertions are unchanged.
        command.downgrade(cfg, "0003")
        at_head = _tables(engine)
        assert at_head >= ANALYST_TABLES
        with engine.connect() as conn:
            assert conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == "0003"
            triggers = {
                r[0]
                for r in conn.execute(
                    text(
                        "SELECT tgname FROM pg_trigger t JOIN pg_class c ON c.oid = t.tgrelid "
                        "WHERE NOT tgisinternal AND c.relname = ANY(:t)"
                    ),
                    {"t": sorted(ANALYST_TABLES)},
                )
            }
            assert triggers == {
                "analyst_packets_immutable",
                "analyst_sessions_guard",
                "analyst_messages_immutable",
                "analyst_assessments_immutable",
                "claims_immutable",
                "claim_evidence_immutable",
            }
            idx = {
                r[0]
                for r in conn.execute(text("SELECT indexdef FROM pg_indexes WHERE indexname = 'analyst_sessions_request_key_uq'"))
            }
            assert len(idx) == 1 and "WHERE (status <> 'failed'::text)" in next(iter(idx))
            tier = conn.execute(
                text(
                    "SELECT is_nullable FROM information_schema.columns "
                    "WHERE table_name = 'analyst_sessions' AND column_name = 'provider_tier'"
                )
            ).scalar_one()
            assert tier == "NO"  # Stage 8 C2: provider_tier is a stored identity column
            checks = " ".join(
                r[0]
                for r in conn.execute(
                    text("SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = 'analyst_sessions'::regclass")
                )
            )
            assert "llm_tier" not in checks and "unpaid" not in checks and "provider_tier" in checks
        command.downgrade(cfg, "0002")
        assert _tables(engine) == at_head - ANALYST_TABLES
        with engine.connect() as conn:
            assert (
                conn.execute(text("SELECT count(*) FROM pg_proc WHERE proname = 'aether_analyst_session_guard'")).scalar_one()
                == 0
            )
        command.upgrade(cfg, "0003")
        assert _tables(engine) == at_head
    finally:
        command.upgrade(cfg, "head")
