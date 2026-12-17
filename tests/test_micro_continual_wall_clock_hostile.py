"""Hostile wall-clock spellings must not pass the micro shard validator.

The shard producer emits ``wall_clock_seconds`` as
``round(result.wall_clock_seconds, 3)`` (a monotonic difference, so
never negative zero) and ``created_unix`` as ``time.time()``.  Int
spellings, -0.0, and off-grid values such as 1.2345 are values no
producer run can emit; accepted, they fork the shard's canonical
bytes and move the merged report's wall-clock totals off the grid
every genuine shard sits on.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from alberta_framework.benchmarks.micro_continual import (
    MicroRunResult,
    MicroStreamConfig,
    load_micro_shard,
    micro_arm_spec,
    micro_shard_payload,
)

CONFIG = MicroStreamConfig(n_regimes=4, regime_length=25)


def _payload() -> dict:
    spec = micro_arm_spec("sgd_raw")
    accuracy = np.asarray([0.4, 0.0, 1.0, 0.52], dtype=np.float64)
    result = MicroRunResult(
        family=CONFIG.family,
        arm_name=spec.name,
        mechanism=spec.mechanism,
        hyperparameters=dict(spec.hyperparameters),
        seed=0,
        hidden1=8,
        hidden2=6,
        stream_config=CONFIG,
        per_regime_accuracy=accuracy,
        per_regime_loss=np.asarray([0.123456789, 1.5, 0.0, 2.25], dtype=np.float64),
        per_regime_plasticity=np.asarray([0.5, 0.25, 1.0, 0.0], dtype=np.float64),
        overall_accuracy=float(accuracy.mean()),
        wall_clock_seconds=1.234,
    )
    return micro_shard_payload(result)


def _load(tmp_path: Path, payload: dict) -> dict:
    path = tmp_path / "shard.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return load_micro_shard(path)


@pytest.mark.parametrize(
    "wall_clock", [0, 1, -0.0, 1.2345, 0.0001, 2.0009, 1e-4]
)
def test_respelled_wall_clock_is_refused(tmp_path: Path, wall_clock: int | float):
    payload = _payload()
    payload["wall_clock_seconds"] = wall_clock
    with pytest.raises(ValueError, match="wall_clock_seconds"):
        _load(tmp_path, payload)


@pytest.mark.parametrize("created_unix", [0, 1_700_000_000, -0.0, True])
def test_respelled_created_unix_is_refused(tmp_path: Path, created_unix: object):
    payload = _payload()
    payload["created_unix"] = created_unix
    with pytest.raises(ValueError, match="created_unix"):
        _load(tmp_path, payload)


def test_genuine_producer_wall_clocks_load_unchanged(tmp_path: Path):
    rng = random.Random(20261217)
    for _ in range(300):
        wall_clock = round(rng.uniform(0.0, 10_000.0), 3)
        payload = _payload()
        payload["wall_clock_seconds"] = wall_clock
        loaded = _load(tmp_path, payload)
        assert loaded["wall_clock_seconds"] == wall_clock
        assert type(loaded["wall_clock_seconds"]) is float
