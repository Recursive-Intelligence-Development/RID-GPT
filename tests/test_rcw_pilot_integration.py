"""Execute the RCW pilot once on its dedicated GitHub PR validation run.

This integration test is deliberately gated to the experiment branch and Python
3.12, so ordinary project test runs and the other CI matrix versions stay fast.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _run(command: list[str], *, timeout: int = 3600) -> str:
    completed = subprocess.run(
        command,
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    if completed.returncode:
        raise AssertionError(
            f"Command failed ({completed.returncode}): {' '.join(command)}\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    return completed.stdout


def test_rcw_smoke_then_nine_paired_experiments(tmp_path, capsys):
    if os.environ.get("GITHUB_HEAD_REF") != "exp/rcw-weaving-pilot":
        pytest.skip("full pilot runs only on the dedicated RCW experiment PR")
    if sys.version_info[:2] != (3, 12):
        pytest.skip("full pilot runs once on Python 3.12")

    data_dir = tmp_path / "data"
    smoke_dir = tmp_path / "smoke"
    results_dir = tmp_path / "results"

    with capsys.disabled():
        build_output = _run([
            sys.executable, "scripts/build_rcw_pilot.py",
            "--output-dir", str(data_dir),
        ])
        print(build_output, flush=True)

        smoke_output = _run([
            sys.executable, "scripts/run_rcw_pilot.py",
            "--data-dir", str(data_dir),
            "--output-dir", str(smoke_dir),
            "--seeds", "17",
            "--steps", "2",
            "--batch-size", "1",
            "--context-length", "64",
            "--model-dim", "16",
            "--heads", "2",
            "--layers", "1",
            "--max-new-tokens", "4",
        ])
        print("SMOKE RUN PASSED\n" + smoke_output, flush=True)

        full_output = _run([
            sys.executable, "scripts/run_rcw_pilot.py",
            "--data-dir", str(data_dir),
            "--output-dir", str(results_dir),
            "--seeds", "17,29,41",
            "--steps", "50",
        ], timeout=5400)
        print("NINE-RUN PILOT OUTPUT\n" + full_output, flush=True)

    summary = json.loads((results_dir / "summary.json").read_text(encoding="utf-8"))
    experiments = summary["experiments"]
    assert len(experiments) == 9
    assert {(item["arm"], item["seed"]) for item in experiments} == {
        (arm, seed)
        for arm in ("random", "easy_to_hard", "rcw_weave")
        for seed in (17, 29, 41)
    }
    assert all(item["overall_accuracy"] is not None for item in experiments)
    assert all(item["final_training_loss"] >= 0 for item in experiments)
    assert all(
        (results_dir / f"{item['arm']}-seed-{item['seed']}.json").is_file()
        for item in experiments
    )
