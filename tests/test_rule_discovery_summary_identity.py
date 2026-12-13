"""The rule-discovery summary must not publish an arm identity the registry
does not support.

Legacy v1 shards are the campaign's live format, and ``load_shard`` applies
the registered base-learner/hyperparameter cross-checks to source-bound
(v2/v3) shards only. The screening merge therefore re-checks both against
the registry for every arm; the rule-discovery summary only checked that
seeds agree with each other, so a v1 arm whose seeds consistently record a
different learner or contradicted hyperparameters was summarised under the
registered arm's name.
"""

from pathlib import Path
from typing import Any

import pytest

import alberta_framework.benchmarks.rule_discovery_summary as summary

pytestmark = pytest.mark.unit


def _install_shards(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    base_learner: str,
    hyperparameters: dict[str, float],
) -> None:
    for seed in (0, 1):
        (tmp_path / f"disc_r1_seed{seed}.json").write_text("{}")

    def fake_load_shard(path: Path) -> dict[str, Any]:
        seed = int(path.stem.rsplit("seed", 1)[1])
        return {
            "config_name": "disc_r1",
            "config": {
                "n_tasks": summary.SCREEN_N_TASKS,
                "task_length": summary.RULE_DISCOVERY_TASK_LENGTH,
            },
            "noise_mode": summary.RULE_DISCOVERY_NOISE_MODE,
            "seed": seed,
            "per_task_accuracy": [0.5] * summary.SCREEN_N_TASKS,
            "base_learner": base_learner,
            "hyperparameters": dict(hyperparameters),
        }

    monkeypatch.setattr(
        summary.ipmnist_screening_module, "load_shard", fake_load_shard
    )


def _arm(tmp_path: Path) -> dict[str, Any]:
    arm, _ = summary._arm(
        tmp_path,
        "disc_r1",
        (0, 1),
        expected_n_tasks=summary.SCREEN_N_TASKS,
    )
    return arm


def test_summary_arm_rejects_unregistered_base_learner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # disc_r1 is registered with base_learner="upgd_w"; every seed agreeing
    # on "adamw" must not make the arm publishable as disc_r1.
    _install_shards(
        monkeypatch, tmp_path, base_learner="adamw", hyperparameters={}
    )
    with pytest.raises(ValueError, match="base_learner"):
        _arm(tmp_path)


def test_summary_arm_rejects_contradicted_hyperparameters(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_shards(
        monkeypatch,
        tmp_path,
        base_learner="upgd_w",
        hyperparameters={"step_size": 999.0},
    )
    with pytest.raises(ValueError, match="hyperparameters"):
        _arm(tmp_path)


def test_summary_arm_accepts_registered_identity_subset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Retained v1 shards may record a strict subset of the registered keys.
    _install_shards(
        monkeypatch, tmp_path, base_learner="upgd_w", hyperparameters={}
    )
    assert _arm(tmp_path) == {"per_seed": [0.5, 0.5], "mean": 0.5}
