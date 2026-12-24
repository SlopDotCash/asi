"""The real-screen summary must read the committed shards, not one machine."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "outputs/rule_discovery/write_real_screen_summary.py"
)
_spec = importlib.util.spec_from_file_location("write_real_screen_summary", _MODULE_PATH)
assert _spec is not None and _spec.loader is not None
summary = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(summary)


def _write_arm(root: Path, mutate: dict[str, object] | None = None) -> None:
    for seed in summary.SEEDS:
        payload: dict[str, object] = {
            "config_name": "disc_r1",
            "seed": seed,
            "per_task_accuracy": [0.5] * 60,
        }
        if mutate and seed == summary.SEEDS[0]:
            payload.update(mutate)
        (root / f"disc_r1_seed{seed}.json").write_text(json.dumps(payload))


def test_paths_are_relative_to_the_committed_tree() -> None:
    assert summary.BASE.name == "ipmnist_screening"
    assert summary.BASE.parent.name == "outputs"
    assert summary.OUT.name == "real_screen_v1.json"
    assert summary.OUT.parent.name == "rule_discovery"


def test_valid_arm_is_accepted(tmp_path: Path) -> None:
    _write_arm(tmp_path)
    assert summary._arm(tmp_path, "disc_r1", 60) == {
        "per_seed": [0.5, 0.5, 0.5],
        "mean": 0.5,
    }


@pytest.mark.parametrize(
    "mutate",
    [
        {"config_name": "disc_r2"},
        {"seed": 0.0},
        {"seed": True},
        {"per_task_accuracy": [0.5] * 59},
        {"per_task_accuracy": [0.5] * 200},
        {"per_task_accuracy": [True] + [0.5] * 59},
        {"per_task_accuracy": [1.5] + [0.5] * 59},
        {"per_task_accuracy": [float("nan")] + [0.5] * 59},
    ],
)
def test_mismatched_shards_are_refused(
    tmp_path: Path, mutate: dict[str, object]
) -> None:
    _write_arm(tmp_path, mutate)
    with pytest.raises(ValueError):
        summary._arm(tmp_path, "disc_r1", 60)
