"""CV-E2 determinism (Stage C): identical inputs → byte-identical canonical outputs across fresh processes.

Five surfaces from ``cv.eval.v1`` §2: ``cv_detections.json``, ``cv_detections.gpkg``, ``cv_matches.json``,
``cv_fusion.json``, and the CV evidence bundle (canonical evidence drafts, no database UUIDs). Request keys are
compared too. Byte identity is required on one platform and library build (I-12).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from tests.cv_e2_runner import scenario

API = Path(__file__).resolve().parents[2]


def _fresh_process() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("AETHER_")}
    env["PYTHONHASHSEED"] = "random"
    out = subprocess.run(
        [sys.executable, "-m", "tests.cv_e2_runner"], cwd=API, env=env, capture_output=True, text=True, check=True, timeout=120
    )
    return json.loads(out.stdout)


def test_cv_e2_three_fresh_processes_and_in_process_runs_are_byte_identical():
    runs = [_fresh_process() for _ in range(3)]
    here = [scenario(), scenario()]
    assert len({json.dumps(r, sort_keys=True) for r in [*runs, *here]}) == 1, runs + here
    assert set(runs[0]) == {
        "cv_detections_json",
        "cv_detections_gpkg",
        "cv_matches_json",
        "cv_fusion_json",
        "evidence_bundle",
        "registration_pass",
        "registration_fail",
        "request_keys",
    }
