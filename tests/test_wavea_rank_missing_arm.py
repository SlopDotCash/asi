"""Regression tests for waveA_rank missing-arm handling."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "outputs" / "ipmnist_screening" / "waveA_rank.py"


def test_missing_arm_shards_refused_instead_of_omitted(tmp_path: Path) -> None:
    shards = tmp_path / "outputs" / "ipmnist_screening" / "shards"
    shards.mkdir(parents=True)
    for seed in (0, 1, 2):
        (shards / f"sigma0_ndecay099_seed{seed}.json").write_text(
            json.dumps({"per_task_accuracy": [0.5] * 60})
        )
    result = subprocess.run(
        [sys.executable, str(_SCRIPT)], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode != 0
    assert "refusing to rank an incomplete arm" in result.stderr
    assert '"arms"' not in result.stdout
