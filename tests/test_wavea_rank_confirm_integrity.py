"""Regression tests for waveA_rank confirm-shard integrity."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "outputs" / "ipmnist_screening" / "waveA_rank.py"
_ARMS = ("colnorm_gate", "muon_gate", "lion_gate")


def _write(path: Path, values: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"per_task_accuracy": values}))


def _complete_screen(root: Path) -> None:
    shards = root / "outputs" / "ipmnist_screening" / "shards"
    for seed in (0, 1, 2):
        _write(shards / f"sigma0_ndecay099_seed{seed}.json", [0.5] * 60)
        for arm in _ARMS:
            _write(shards / f"{arm}_seed{seed}.json", [0.6] * 60)


def _run(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_SCRIPT)], cwd=root, capture_output=True, text=True
    )


def test_noncanonical_confirm_shard_refused_instead_of_double_counted(tmp_path: Path) -> None:
    _complete_screen(tmp_path)
    confirm = tmp_path / "outputs" / "ipmnist_screening" / "confirm_full"
    _write(confirm / "colnorm_gate_seed0.json", [0.6] * 200)
    _write(confirm / "colnorm_gate_seed00.json", [0.9] * 200)
    result = _run(tmp_path)
    assert result.returncode != 0
    assert "canonical _seed<N>.json" in result.stderr
    assert '"arms"' not in result.stdout


def test_nonfinite_accuracy_refused_instead_of_emitted_as_nan(tmp_path: Path) -> None:
    _complete_screen(tmp_path)
    confirm = tmp_path / "outputs" / "ipmnist_screening" / "confirm_full"
    _write(confirm / "colnorm_gate_seed0.json", [float("nan")] * 200)
    result = _run(tmp_path)
    assert result.returncode != 0
    assert "per_task_accuracy" in result.stderr
    assert "NaN" not in result.stdout
