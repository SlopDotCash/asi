"""Torn-shard validation for write_real_screen_summary.

_arm averaged whatever per_task_accuracy held: an empty list wrote a NaN
mean into the summary, booleans/strings were coerced by numpy, accuracies
outside [0, 1] passed, and seed shards with different task counts were
averaged as if they measured the same screen.
"""

import importlib.util
import json
import sys
import types
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "outputs" / "rule_discovery" / "write_real_screen_summary.py"
)


def _load() -> ModuleType:
    screening = types.ModuleType("alberta_framework.benchmarks.ipmnist_screening")
    screening._atomic_write_json = lambda path, payload: None
    rule = types.ModuleType("alberta_framework.benchmarks.rule_discovery")
    rule.NONPROMOTING_POLICY = {}
    for name, module in [
        ("alberta_framework", types.ModuleType("alberta_framework")),
        ("alberta_framework.benchmarks", types.ModuleType("alberta_framework.benchmarks")),
        ("alberta_framework.benchmarks.ipmnist_screening", screening),
        ("alberta_framework.benchmarks.rule_discovery", rule),
    ]:
        sys.modules.setdefault(name, module)
    spec = importlib.util.spec_from_file_location("write_real_screen_summary", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(directory: Path, payloads) -> None:
    for seed, payload in enumerate(payloads):
        (directory / f"arm_seed{seed}.json").write_text(json.dumps(payload))


def test_arm_averages_well_formed_shards(tmp_path):
    module = _load()
    _write(tmp_path, [{"per_task_accuracy": [0.5, 1.0]}] * 3)
    assert module._arm(tmp_path, "arm") == {"per_seed": [0.75, 0.75, 0.75], "mean": 0.75}


@pytest.mark.parametrize("payloads", [
    [{"per_task_accuracy": []}] * 3,
    [{"per_task_accuracy": [True, 0.5]}] * 3,
    [{"per_task_accuracy": ["0.5", 0.5]}] * 3,
    [{"per_task_accuracy": [float("nan"), 0.5]}] * 3,
    [{"per_task_accuracy": [1.5, 0.5]}] * 3,
    [{"per_task_accuracy": [0.5, 0.5]}, {"per_task_accuracy": [0.5]}] * 1
    + [{"per_task_accuracy": [0.5, 0.5]}],
    [[0.5, 0.5]] * 3,
])
def test_arm_refuses_torn_shards(tmp_path, payloads):
    module = _load()
    _write(tmp_path, payloads)
    with pytest.raises(ValueError):
        module._arm(tmp_path, "arm")
