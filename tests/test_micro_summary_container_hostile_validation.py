"""Hostile-container gates for micro-continual summary entry points."""

import numpy as np
import pytest

from alberta_framework.benchmarks.micro_continual import (
    LADDER_ARMS,
    merge_micro_shards,
    transfer_validation,
    transfer_validation_from_shards,
)


def _ladder() -> dict[str, dict[int, np.ndarray]]:
    return {
        arm: {0: np.full(8, 0.5 + 0.01 * index), 1: np.full(8, 0.51 + 0.01 * index)}
        for index, arm in enumerate(LADDER_ARMS)
    }


@pytest.mark.parametrize(
    "paths",
    [
        "/tmp/nope.json",
        b"/tmp/nope.json",
        {"/tmp/nope.json": 1},
        {"/tmp/nope.json"},
        None,
        5,
    ],
)
def test_merge_micro_shards_rejects_hostile_path_containers(paths: object) -> None:
    with pytest.raises(ValueError, match="paths must be an exact list or tuple"):
        merge_micro_shards(paths)  # type: ignore[arg-type]


@pytest.mark.parametrize("paths", ["/tmp/nope.json", {"/tmp/nope.json": 1}, None])
def test_transfer_from_shards_rejects_hostile_path_containers(paths: object) -> None:
    with pytest.raises(ValueError, match="paths must be an exact list or tuple"):
        transfer_validation_from_shards(paths)  # type: ignore[arg-type]


@pytest.mark.parametrize("bayes_samples", ["1000", 1.5, True, 0, -5, None])
def test_merge_micro_shards_validates_bayes_samples_before_loading(
    bayes_samples: object,
) -> None:
    # A nonexistent shard path must not mask the hostile sample count:
    # validation happens before any shard is loaded.
    with pytest.raises(ValueError, match="bayes_samples"):
        merge_micro_shards(["/tmp/definitely-missing-shard.json"], bayes_samples)  # type: ignore[arg-type]


def test_transfer_validation_rejects_hostile_containers() -> None:
    with pytest.raises(ValueError, match="per_arm must be an exact dict"):
        transfer_validation("sgd_norm upgd_raw gated_norm adamw naive_bayes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="per_arm must be an exact dict"):
        transfer_validation(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="per_arm must be an exact dict"):
        transfer_validation(list(_ladder().items()))  # type: ignore[arg-type]


def test_transfer_validation_rejects_extra_and_missing_arms() -> None:
    ladder = _ladder()
    ladder["extra_arm"] = {0: np.full(8, 0.5), 1: np.full(8, 0.5)}
    with pytest.raises(ValueError, match="unknown ladder arms"):
        transfer_validation(ladder)
    ladder = _ladder()
    del ladder[LADDER_ARMS[0]]
    with pytest.raises(ValueError, match="missing ladder arms"):
        transfer_validation(ladder)


@pytest.mark.parametrize("seed", [True, "0", 0.0, -1, 2**40, None])
def test_transfer_validation_rejects_hostile_seed_keys(seed: object) -> None:
    ladder = {arm: {seed: np.full(8, 0.5)} for arm in LADDER_ARMS}
    with pytest.raises(ValueError, match="seed"):
        transfer_validation(ladder)  # type: ignore[arg-type]


def test_transfer_validation_rejects_non_dict_arm_and_masked_curve() -> None:
    ladder = _ladder()
    ladder[LADDER_ARMS[0]] = [(0, np.full(8, 0.5))]  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="must be an exact dict"):
        transfer_validation(ladder)
    ladder = _ladder()
    ladder[LADDER_ARMS[0]][0] = np.ma.masked_array(
        np.full(8, 0.5), mask=np.ones(8, dtype=bool)
    )
    with pytest.raises(ValueError, match="masked"):
        transfer_validation(ladder)


def test_transfer_validation_valid_ladder_unchanged() -> None:
    report = transfer_validation(_ladder())
    assert report["seeds"] == [0, 1]
    assert report["n_regimes"] == 8
    assert set(report["arms"]) == set(LADDER_ARMS)
