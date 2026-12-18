"""Regression tests for decayonly_fresh analyze shard validation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "outputs/ipmnist_screening/decayonly_fresh_screen/analyze.py"
_PARENT = "rls_head_resid_identmap50_r_idet003_s005625_anneal_f2t1000"
_ARMS = [_PARENT, _PARENT + "_pr50_decayonly", _PARENT + "_wd00084", _PARENT + "_wd0005"]


def _write_shards(root: Path, bad: float) -> None:
    fresh = root / "outputs/ipmnist_screening/decayonly_fresh_screen/fresh"
    fresh.mkdir(parents=True)
    for arm in _ARMS:
        for seed in range(30, 40):
            values = [0.5] * 60
            if arm == _PARENT and seed == 30:
                values[0] = bad
            (fresh / f"{arm}_seed{seed}.json").write_text(
                json.dumps({"per_task_accuracy": values})
            )


def test_non_finite_accuracy_refused_instead_of_nan_verdict(tmp_path: Path) -> None:
    _write_shards(tmp_path, float("nan"))
    result = subprocess.run(
        [sys.executable, str(_SCRIPT)], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "finite values in [0, 1]" in result.stderr
    assert "TIMING READ" not in result.stdout


def test_out_of_range_accuracy_refused(tmp_path: Path) -> None:
    _write_shards(tmp_path, 1.5)
    result = subprocess.run(
        [sys.executable, str(_SCRIPT)], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "finite values in [0, 1]" in result.stderr
