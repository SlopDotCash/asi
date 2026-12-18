"""Regression tests for holdout anneal analyze shard length validation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "outputs/ipmnist_screening/holdout_anneal_f2t1000_seeds20_29/analyze.py"
)
_PARENT = "rls_head_resid_identmap50_r_idet003_s005625"


def test_short_shard_refused_instead_of_scored_over_60(tmp_path: Path) -> None:
    shards = tmp_path / "holdout_anneal_f2t1000_seeds20_29/shards"
    shards.mkdir(parents=True)
    (shards / f"{_PARENT}_seed20.json").write_text(
        json.dumps({"per_task_accuracy": [0.9] * 30})
    )
    result = subprocess.run(
        [sys.executable, str(_SCRIPT)], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "AssertionError" in result.stderr
    assert result.stdout == ""
