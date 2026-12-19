"""Torn-record validation for the discounted-sarsa horizon plot.

The sibling step-size plot asserts 20000 finite rewards; this plot
coerced whatever the record held, so a short trace was drawn against a
20000-event axis, NaN rewards silently gapped the curve, and
booleans/numeric strings were read as rewards.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "outputs" / "reference_life_control_calibration"
    / "discounted-sarsa-horizon-2026-10-15" / "plot.py"
)
_ARMS = ("gamma_090", "gamma_099")
_SEEDS = (101001, 101002, 101003)


def _run(tmp_path: Path, rewards) -> subprocess.CompletedProcess:
    records = tmp_path / "records"
    records.mkdir()
    for arm in _ARMS:
        for seed in _SEEDS:
            (records / f"{arm}-seed{seed}.json").write_text(
                json.dumps({"rewards": rewards}))
    return subprocess.run(
        [sys.executable, str(_SCRIPT), "--records", str(records),
         "--out", str(tmp_path / "out")],
        capture_output=True, text=True)


def test_plot_accepts_full_finite_trace(tmp_path):
    result = _run(tmp_path, [0.0, 1.0] * 10000)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "out" / "reward-prefixes.png").exists()


@pytest.mark.parametrize("rewards", [
    [],
    [0.0, 1.0] * 5000,
    [float("nan")] + [0.0] * 19999,
    [True] + [0.0] * 19999,
    ["1"] + [0.0] * 19999,
    [1.5] + [0.0] * 19999,
])
def test_plot_refuses_torn_trace(tmp_path, rewards):
    result = _run(tmp_path, rewards)
    assert result.returncode != 0
    assert "rewards" in result.stderr or "reward" in result.stderr
    assert not (tmp_path / "out" / "reward-prefixes.png").exists()
