"""Regression tests for pr50_wd_decoupled analyze at an exactly-zero pr50 gain."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "outputs" / "ipmnist_screening" / "pr50_wd_decoupled_screen" / "analyze.py"
)
_PREFIX = "rls_head_resid_identmap50_r_idet003_s005625_anneal_f2t1000"


def test_zero_pr50_gain_still_prints_the_decision(tmp_path: Path) -> None:
    root = tmp_path / "outputs" / "ipmnist_screening" / "pr50_wd_decoupled_screen"
    shard = json.dumps({"per_task_accuracy": [0.5] * 60})
    for seed in range(4, 14):
        for sub, name in (
            ("parent_reused", f"{_PREFIX}_seed{seed}.json"),
            ("pr50_reused", f"{_PREFIX}_pr50_seed{seed}.json"),
            ("confirm", f"{_PREFIX}_pr50_steponly_seed{seed}.json"),
            ("confirm", f"{_PREFIX}_pr50_decayonly_seed{seed}.json"),
        ):
            folder = root / sub
            folder.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text(shard)
    result = subprocess.run(
        [sys.executable, str(_SCRIPT)], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "DECISION DECAY-DRIVEN" in result.stdout
    assert "S/C n/a (C=0)" in result.stdout
