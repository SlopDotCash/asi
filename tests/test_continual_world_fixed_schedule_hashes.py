"""Fixed-schedule trace hashes in CW20 smoke receipts are protocol constants."""

from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest

from alberta_framework.benchmarks.continual_world_qualification import (
    CW20_OBSERVATION_DIM,
    CW20_TASKS,
    METAWORLD_OBSERVATION_DIM,
    ContinualWorldSmokePlan,
    IsolatedRuntimeIdentity,
    build_smoke_receipt,
    validate_smoke_payload,
)

pytestmark = pytest.mark.unit


def _receipt():
    plan = ContinualWorldSmokePlan(
        runtime=IsolatedRuntimeIdentity(
            image_digest="sha256:" + "1" * 64,
            mujoco_archive_sha256="2" * 64,
            python_version="3.6.9",
            tensorflow_version="2.6.2",
            mujoco_py_version="2.0.2.13",
            gym_version="0.21.0",
            numpy_version="1.19.5",
            platform="linux-x86_64",
        )
    )
    horizon = len(CW20_TASKS) * plan.steps_per_task
    indices = np.repeat(np.arange(len(CW20_TASKS), dtype=np.int32), plan.steps_per_task)
    observations = np.zeros((horizon, CW20_OBSERVATION_DIM), dtype=np.float32)
    observations[np.arange(horizon), METAWORLD_OBSERVATION_DIM + indices] = 1.0
    return build_smoke_receipt(
        plan,
        actions=np.zeros((horizon, 4), dtype=np.float32),
        observations=observations,
        rewards=np.zeros(horizon, dtype=np.float32),
        successes=np.zeros(horizon, dtype=np.bool_),
        task_indices=indices,
        persistent_environment_numeric_bytes=4096,
        timing_ns=10,
        outcome="inconclusive",
    )


def test_genuine_receipt_round_trips() -> None:
    receipt = _receipt()
    assert validate_smoke_payload(receipt.payload()) == receipt


@pytest.mark.parametrize(
    ("field", "match"),
    [
        ("action_sha256", "action_sha256 does not bind"),
        ("task_index_sha256", "task_index_sha256 does not bind"),
    ],
)
def test_forged_fixed_schedule_hashes_are_refused(field: str, match: str) -> None:
    receipt = _receipt()
    with pytest.raises(ValueError, match=match):
        dataclasses.replace(receipt, **{field: "0" * 64})
    forged = copy.deepcopy(receipt.payload())
    forged[field] = "f" * 64
    with pytest.raises(ValueError, match=match):
        validate_smoke_payload(forged)
