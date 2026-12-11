"""CV-E2 (Stage D): the ONNX path is byte-identical across fresh processes and repeated in-process runs.

``cv.eval.v1`` §2 Stage D: "a tiny synthetic ONNX model, generated at test time and never committed". Identity is
required on one platform and library build (detector §7). Cross-machine identity is not claimed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from tests.cv_e2_onnx_runner import scenario

API = Path(__file__).resolve().parents[2]


def _fresh_process() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("AETHER_")}
    env["PYTHONHASHSEED"] = "random"
    out = subprocess.run(
        [sys.executable, "-m", "tests.cv_e2_onnx_runner"],
        cwd=API,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )
    return json.loads(out.stdout)


def test_cv_e2_onnx_three_fresh_processes_and_in_process_runs_are_byte_identical():
    runs = [_fresh_process() for _ in range(3)]
    here = [scenario(), scenario()]
    assert len({json.dumps(r, sort_keys=True) for r in [*runs, *here]}) == 1, runs + here
    assert set(runs[0]) == {
        "model_sha256",
        "detector_identity",
        "input_tensors_a",
        "cv_detections_json",
        "cv_detections_json_b",
        "cv_detections_gpkg",
        "cv_matches_json",
        "registration",
        "cv_fusion_json",
        "evidence_bundle",
        "request_keys",
    }
