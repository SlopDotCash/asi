"""Shard wall-clock intake: merge must refuse ungated wall_clock_seconds.

``_validated_partial`` gates every shard field ``merge_partials`` consumes
except ``wall_clock_seconds``, which the merge sums raw. A negative shard
value could hide inside a positive total, ``True`` credited as one second,
and missing/string/huge-int values escaped as KeyError/TypeError/
OverflowError instead of failing closed with ValueError.
"""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.benchmarks.upgd_ipmnist import atomic_write_new_json
from alberta_framework.benchmarks.upgd_label_emnist import (
    ADAMW_PROTOCOL_HYPERPARAMETERS,
    LabelEMNISTConfig,
    LabelEMNISTRunResult,
    build_plan_payload,
    merge_partials,
    partial_payload,
)

pytestmark = pytest.mark.unit

TINY = LabelEMNISTConfig(
    n_tasks=3, task_length=8, input_dim=6, hidden1=8, hidden2=4, n_classes=5
)

DATASET_META = {
    "source": "synthetic:test",
    "train_rows_used": 50,
    "x_sha256": "0" * 64,
    "y_sha256": "1" * 64,
}


def _result(seed: int, wall_clock_seconds: float) -> LabelEMNISTRunResult:
    return LabelEMNISTRunResult(
        learner="adamw",
        hyperparameters=dict(ADAMW_PROTOCOL_HYPERPARAMETERS),
        seeds=(seed,),
        config=TINY,
        per_task_accuracy=np.full((1, TINY.n_tasks), 0.5),
        per_task_loss=np.zeros((1, TINY.n_tasks)),
        per_task_plasticity=np.zeros((1, TINY.n_tasks)),
        average_online_accuracy=np.asarray([0.5]),
        wall_clock_seconds=wall_clock_seconds,
    )


def _shard_paths(tmp_path, wall_clocks: list[object]):
    plan = build_plan_payload(
        TINY, list(range(len(wall_clocks))), DATASET_META, learners=("adamw",)
    )
    paths = []
    for seed, wall_clock in enumerate(wall_clocks):
        payload = partial_payload(_result(seed, 1.0), plan["plan_sha256"])
        if wall_clock is None:
            del payload["wall_clock_seconds"]
        else:
            payload["wall_clock_seconds"] = wall_clock
        path = tmp_path / f"adamw_seed{seed}.json"
        atomic_write_new_json(path, payload)
        paths.append(path)
    return plan, paths


def test_genuine_wall_clocks_merge_and_sum(tmp_path) -> None:
    plan, paths = _shard_paths(tmp_path, [12.5, 3.25])
    results, coverage = merge_partials(plan, paths)
    assert coverage["complete"]
    assert results["adamw"].wall_clock_seconds == 15.75


@pytest.mark.parametrize(
    "wall_clocks",
    [
        [-5.0, 10.0],  # negative hidden inside a positive total
        [True, 2.0],  # bool credited as one second
        [None, 2.0],  # missing key leaked KeyError
        ["12", 2.0],  # string leaked TypeError
        [10**400, 2.0],  # huge int leaked OverflowError
    ],
)
def test_merge_refuses_ungated_wall_clock(tmp_path, wall_clocks) -> None:
    plan, paths = _shard_paths(tmp_path, wall_clocks)
    with pytest.raises(ValueError, match="wall_clock_seconds"):
        merge_partials(plan, paths)
