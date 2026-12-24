"""Regression tests for frontier_rank seed-shard integrity."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "ipmnist_screening"
    / "frontier_rank.py"
)


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("frontier_rank", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(root: Path, name: str, payload: object) -> None:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    (root / name).write_text(text, encoding="utf-8")


def test_seed_means_accepts_canonical_shards(tmp_path: Path) -> None:
    _write(tmp_path, "arm_seed0.json", {"seed": 0, "per_task_accuracy": [0.5, 1.0]})
    _write(tmp_path, "arm_seed1.json", {"seed": 1, "per_task_accuracy": [0.25]})
    assert _load().seed_means("arm", str(tmp_path)) == {0: 0.75, 1: 0.25}


@pytest.mark.parametrize(
    ("name", "payload"),
    [
        # A retry/alias file for the same seed used to overwrite the
        # canonical shard in unsorted glob order.
        ("arm_seed0_retry.json", {"seed": 0, "per_task_accuracy": [0.9]}),
        # Filename/record seed mismatch paired the shard against the
        # wrong base seed.
        ("arm_seed0.json", {"seed": 1, "per_task_accuracy": [0.9]}),
        # int() coercion aliased these onto real seeds.
        ("arm_seed0.json", {"seed": 0.9, "per_task_accuracy": [0.9]}),
        ("arm_seed1.json", {"seed": True, "per_task_accuracy": [0.9]}),
        ("arm_seed0.json", {"seed": "0", "per_task_accuracy": [0.9]}),
        # Empty / non-finite / out-of-domain accuracies produced a
        # StatisticsError or a NaN mean that json.dump re-emitted.
        ("arm_seed0.json", {"seed": 0, "per_task_accuracy": []}),
        ("arm_seed0.json", '{"seed": 0, "per_task_accuracy": [NaN]}'),
        ("arm_seed0.json", '{"seed": 0, "per_task_accuracy": [Infinity]}'),
        ("arm_seed0.json", {"seed": 0, "per_task_accuracy": [1.5]}),
        ("arm_seed0.json", {"seed": 0, "per_task_accuracy": [True]}),
        # Duplicate keys used to keep only the last spelling.
        ("arm_seed0.json", '{"seed": 0, "seed": 0, "per_task_accuracy": [0.5]}'),
    ],
)
def test_seed_means_refuses_ambiguous_shards(
    tmp_path: Path, name: str, payload: object
) -> None:
    _write(tmp_path, name, payload)
    with pytest.raises(ValueError):
        _load().seed_means("arm", str(tmp_path))
