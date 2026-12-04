"""Capture real Stage 7 analyst API responses as frontend fixtures (Stage 9).

Usage (test database only; it is dropped and re-migrated):
  cd apps/api && set -a && . ./.env && set +a && \
    PYTHONPATH=. uv run python ../../scripts/fixtures/capture_analyst_fixtures.py

Every response comes from the actual FastAPI app, the Stage 6 worker path and the offline ``provider.fake.v1``
running on the synthetic change worlds of ``apps/api/tests`` (no Gemini, no network, no real data). Outputs go to
``apps/web/src/lib/__fixtures__/analyst/``. UUIDs and timestamps differ between captures; the structure does not.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

TEST_URL = os.environ.get("AETHER_TEST_DATABASE_URL", "")
if not TEST_URL or "test" not in TEST_URL or os.environ.get("AETHER_DATABASE_URL") == TEST_URL:
    sys.exit("refusing: AETHER_TEST_DATABASE_URL must be set, name a test database and differ from AETHER_DATABASE_URL")
os.environ["AETHER_DATABASE_URL"] = TEST_URL
os.environ["AETHER_STORAGE_ROOT"] = tempfile.mkdtemp(prefix="aether-capture-")
for k in ("AETHER_LLM_PROVIDER", "AETHER_LLM_API_KEY", "AETHER_LLM_TIER"):
    os.environ.pop(k, None)

from alembic import command  # noqa: E402
from alembic.config import Config  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine, text  # noqa: E402

API_ROOT = Path(__file__).resolve().parents[2] / "apps" / "api"
OUT = Path(__file__).resolve().parents[2] / "apps" / "web" / "src" / "lib" / "__fixtures__" / "analyst"

_eng = create_engine(TEST_URL)
with _eng.begin() as c:
    c.execute(text("DROP SCHEMA IF EXISTS public CASCADE; CREATE SCHEMA public;"))
_cfg = Config(str(API_ROOT / "alembic.ini"))
_cfg.attributes["url"] = TEST_URL
command.upgrade(_cfg, "head")
_eng.dispose()

from aether.analyst.provider import ProviderRequest  # noqa: E402
from aether.analyst.providers.fake import Fail, FakeClock, FakeProvider, Respond, minimal_valid_answer  # noqa: E402
from aether.api.analyst import AnalystRuntime  # noqa: E402
from aether.api.app import create_app  # noqa: E402
from aether.db.engine import get_engine  # noqa: E402
from aether.jobs import queue  # noqa: E402
from aether.jobs.worker import run_job  # noqa: E402
from aether.services.analyst_persistence import PgSessionStore  # noqa: E402
from aether.storage.store import LocalFilesystemStore  # noqa: E402
from tests.analyst_live_scenarios import LIVE_SCENARIOS  # noqa: E402
from tests.integration.test_analyst_persistence_db import rich_answer  # noqa: E402
from tests.integration.test_change_persistence import SCENARIOS, _execute  # noqa: E402

MC = {"api_surface": "fake", "max_output_tokens": 8192, "thinking_level": "low"}
CONSENT = {"consent": {"disclosure_version": "analyst.disclosure.v1", "acknowledged": True}}

engine = get_engine()
store = LocalFilesystemStore(Path(tempfile.mkdtemp(prefix="aether-capture-store-")))
EXTRA = ("insufficient_coverage", "insufficient_observations", "overlap_repeat", "unequal_counts")
names = [*LIVE_SCENARIOS, *EXTRA]
specs = {**LIVE_SCENARIOS, **{n: SCENARIOS[n] for n in EXTRA}}
runs = {n: str(_execute(engine, store, f"ui-{n}", specs[n])["run_id"]) for n in names}

clock = FakeClock()
provider = FakeProvider([], clock=clock)
client = TestClient(create_app(analyst_runtime=AnalystRuntime(provider, MC)))
bare = TestClient(create_app(analyst_runtime=None))
OUT.mkdir(parents=True, exist_ok=True)


def save(name: str, resp: Any) -> Any:
    body = resp.json() if hasattr(resp, "json") else resp
    (OUT / f"{name}.json").write_text(json.dumps({"status": getattr(resp, "status_code", 200), "body": body}, indent=1) + "\n")
    return body


def work(script: list[Any]) -> None:
    provider.script = script
    provider.requests.clear()
    job = queue.claim(engine, "capture-worker")
    assert job is not None and job["kind"] == "analyst_turn"
    run_job(engine, job, analyst_provider=provider, analyst_model_config=MC, analyst_clock=clock, analyst_sleep=clock.sleep)


def answer_with_unanswered(req: ProviderRequest) -> str:
    doc = json.loads(rich_answer(req))
    doc["unanswered"].append({"topic": "object_or_feature_identity", "reason_code": "out_of_scope"})
    return json.dumps(doc)


# preflight: eligible (normal, truncated, blocking), ineligible (snapshot-type needs a snapshot run; not-completed run
# needs a queued run: use the API errors those produce), unavailable (no provider)
save("preflight_normal", client.get(f"/api/v1/analyses/{runs['overlap']}/analyst/preflight"))
save("preflight_truncated", client.get(f"/api/v1/analyses/{runs['many_events']}/analyst/preflight"))
save("preflight_blocking", client.get(f"/api/v1/analyses/{runs['not_verified']}/analyst/preflight"))
save("preflight_unavailable", bare.get(f"/api/v1/analyses/{runs['overlap']}/analyst/preflight"))
with engine.begin() as conn:
    snap = conn.execute(
        text(
            """INSERT INTO analysis_runs (project_id, aoi_id, type, period_a, collection, parameters, parameters_hash,
             algorithm_versions, grid_hash, idempotency_key, status, outcome)
           SELECT project_id, aoi_id, 'snapshot', '[2023-06-01,2023-07-15)', 'sentinel-2-c1-l2a', '{}', 'h', '{}', 'g',
             'capture-snapshot', 'succeeded', 'completed' FROM analysis_runs WHERE id = :r RETURNING id"""
        ),
        {"r": runs["zero_events"]},
    ).scalar_one()
save("preflight_snapshot", client.get(f"/api/v1/analyses/{snap}/analyst/preflight"))

# errors
save("error_consent_required", client.post(f"/api/v1/analyses/{runs['overlap']}/analyst", json={}))
save("error_unavailable", bare.post(f"/api/v1/analyses/{runs['overlap']}/analyst", json=CONSENT))
save("error_not_found", client.get("/api/v1/analyst/sessions/00000000-0000-4000-8000-000000000000"))
save("error_type_not_supported", client.post(f"/api/v1/analyses/{snap}/analyst", json=CONSENT))

# normal: queued → running → completed (rich answer with unanswered items)
sub = save("submit_new", client.post(f"/api/v1/analyses/{runs['overlap']}/analyst", json=CONSENT))
sid = sub["analyst_session_id"]
save("submit_cached", client.post(f"/api/v1/analyses/{runs['overlap']}/analyst", json=CONSENT))
save("session_queued", client.get(f"/api/v1/analyst/sessions/{sid}"))
save("error_not_completed", client.get(f"/api/v1/analyst/sessions/{sid}/assessment"))
save("preflight_cached", client.get(f"/api/v1/analyses/{runs['overlap']}/analyst/preflight"))
work([Respond(build=answer_with_unanswered)])
save("session_completed", client.get(f"/api/v1/analyst/sessions/{sid}"))
save("assessment_normal", client.get(f"/api/v1/analyst/sessions/{sid}/assessment"))
save("sessions_list", client.get(f"/api/v1/analyses/{runs['overlap']}/analyst"))

# running: claimed but not finished (a separate run, left running)
r = client.post(f"/api/v1/analyses/{runs['insufficient_observations']}/analyst", json=CONSENT).json()
job = queue.claim(engine, "capture-busy")
assert job is not None and PgSessionStore(engine).claim(r["analyst_session_id"])
save("session_running", client.get(f"/api/v1/analyst/sessions/{r['analyst_session_id']}"))

# completed assessments for the other matrix rows
for name, key, build in (
    ("truncated", "many_events", rich_answer),
    ("blocking", "not_verified", rich_answer),
    ("not_compared", "coregistration_failed", rich_answer),
    ("zero_events", "zero_events", minimal_valid_answer),
):
    s = client.post(f"/api/v1/analyses/{runs[key]}/analyst", json=CONSENT).json()
    work([Respond(build=build)])
    save(f"assessment_{name}", client.get(f"/api/v1/analyst/sessions/{s['analyst_session_id']}/assessment"))

# invalid_output, failed (provider error), cancelled — one synthetic run each
s = client.post(f"/api/v1/analyses/{runs['insufficient_coverage']}/analyst", json=CONSENT).json()
work([Respond(build=lambda q: rich_answer(q).replace("ev_", "ev_0", 1))])
save("session_invalid_output", client.get(f"/api/v1/analyst/sessions/{s['analyst_session_id']}"))

s = client.post(f"/api/v1/analyses/{runs['overlap_repeat']}/analyst", json=CONSENT).json()
work([Fail("auth")])
save("session_failed", client.get(f"/api/v1/analyst/sessions/{s['analyst_session_id']}"))
save("sessions_list_failed", client.get(f"/api/v1/analyses/{runs['overlap_repeat']}/analyst"))

s = client.post(f"/api/v1/analyses/{runs['unequal_counts']}/analyst", json=CONSENT).json()


def cancel_then_answer(req: ProviderRequest) -> str:  # the job is cancelled while the provider call is in flight
    with engine.begin() as conn:
        queue.request_cancel(conn, s["job_id"])
    # repairable (events_truncated without truncation), so the orchestrator reaches the pre-repair cancel checkpoint
    return rich_answer(req).replace(
        '"unanswered": [', '"unanswered": [{"topic": "events_not_in_packet", "reason_code": "events_truncated"}, ', 1
    )


work([Respond(build=cancel_then_answer), Respond(build=rich_answer)])
save("session_cancelled", client.get(f"/api/v1/analyst/sessions/{s['analyst_session_id']}"))

# provider/tier display: the real Gemini free-tier runtime (placeholder key; any HTTP request fails the capture).
import httpx  # noqa: E402

from aether.analyst.providers.gemini import GeminiProvider, gemini_model_config  # noqa: E402


def _no_network(req: Any) -> Any:
    raise AssertionError("preflight must never call the provider")


gem = GeminiProvider(api_key="placeholder-not-a-key", model_id="gemini-3.8-flash", provider_tier="free",
                     http_client=httpx.Client(transport=httpx.MockTransport(_no_network)))  # fmt: skip
gem_mc = gemini_model_config(thinking_level="low", max_output_tokens=8192)
gem_client = TestClient(create_app(analyst_runtime=AnalystRuntime(gem, gem_mc)))
save("preflight_gemini_free", gem_client.get(f"/api/v1/analyses/{runs['zero_events']}/analyst/preflight"))

print(f"captured {len(list(OUT.glob('*.json')))} fixtures into {OUT}")
