"""Hostile shard spellings must not pass the micro shard validator.

The producer emits per-regime accuracy as ``round(count / regime_length, 8)``
(per-step accuracy is a float32 0/1 indicator) and the overall as the float64
mean of the unrounded count ratios.  Off-grid, negative-zero, integer-spelled,
and tolerance-edge leaves are values no producer run can emit.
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
COUNTS = [10, 0, 25, 13]


def _payload(counts=COUNTS, config=CONFIG, losses=None, plasticities=None):
    spec = micro_arm_spec("sgd_raw")
    n = len(counts)
    accuracy = np.asarray(
        [count / config.regime_length for count in counts], dtype=np.float64
    )
    result = MicroRunResult(
        family=config.family,
        arm_name=spec.name,
        mechanism=spec.mechanism,
        hyperparameters=dict(spec.hyperparameters),
        seed=0,
        hidden1=8,
        hidden2=6,
        stream_config=config,
        per_regime_accuracy=accuracy,
        per_regime_loss=np.asarray(
            losses if losses is not None else [0.123456789, 1.5, 0.0, 2.25][:n],
            dtype=np.float64,
        ),
        per_regime_plasticity=np.asarray(
            plasticities if plasticities is not None else [0.5, 0.25, 1.0, 0.0][:n],
            dtype=np.float64,
        ),
        overall_accuracy=float(accuracy.mean()),
        wall_clock_seconds=0.1,
    )
    return micro_shard_payload(result)


def _load(tmp_path: Path, payload: dict):
    path = tmp_path / "shard.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return load_micro_shard(path)


def _adjusted_overall(payload: dict) -> None:
    payload["overall_average_online_accuracy"] = sum(
        float(v) for v in payload["per_regime_accuracy"]
    ) / len(payload["per_regime_accuracy"])


def test_genuine_producer_shard_loads(tmp_path: Path):
    loaded = _load(tmp_path, _payload())
    assert loaded["per_regime_accuracy"] == [0.4, 0.0, 1.0, 0.52]
    assert loaded["overall_average_online_accuracy"] == 0.48


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: (
            p["per_regime_accuracy"].__setitem__(0, p["per_regime_accuracy"][0] + 1e-8),
            _adjusted_overall(p),
        ),
        lambda p: (
            p["per_regime_accuracy"].__setitem__(3, p["per_regime_accuracy"][3] + 5e-9),
            _adjusted_overall(p),
        ),
        lambda p: p["per_regime_accuracy"].__setitem__(1, -0.0),
        lambda p: p["per_regime_accuracy"].__setitem__(1, 0),
        lambda p: p["per_regime_accuracy"].__setitem__(2, 1),
        lambda p: p.__setitem__(
            "overall_average_online_accuracy",
            p["overall_average_online_accuracy"] + 5e-8,
        ),
        lambda p: p.__setitem__(
            "overall_average_online_accuracy",
            p["overall_average_online_accuracy"] + 9.9e-8,
        ),
        lambda p: p["per_regime_loss"].__setitem__(0, p["per_regime_loss"][0] + 5e-9),
        lambda p: p["per_regime_plasticity"].__setitem__(3, -0.0),
        lambda p: p["per_regime_plasticity"].__setitem__(2, 1),
        lambda p: (
            p.__setitem__("per_regime_accuracy", [0.99999999] * 4),
            _adjusted_overall(p),
        ),
    ],
)
def test_hostile_spellings_are_refused(tmp_path: Path, mutate):
    payload = _payload()
    mutate(payload)
    with pytest.raises(ValueError):
        _load(tmp_path, payload)


def test_negative_zero_overall_is_refused(tmp_path: Path):
    payload = _payload(counts=[0, 0, 0, 0])
    payload["overall_average_online_accuracy"] = -0.0
    with pytest.raises(ValueError, match="overall_average_online_accuracy"):
        _load(tmp_path, payload)


def test_randomized_producer_shards_stay_accepted(tmp_path: Path):
    rng = random.Random(20261217)
    configs = [
        MicroStreamConfig(n_regimes=4, regime_length=25),
        MicroStreamConfig(n_regimes=7, regime_length=3),
        MicroStreamConfig(n_regimes=13, regime_length=999),
        MicroStreamConfig(n_regimes=50, regime_length=1000),
    ]
    for trial in range(200):
        config = configs[trial % len(configs)]
        counts = [
            rng.randint(0, config.regime_length) for _ in range(config.n_regimes)
        ]
        payload = _payload(
            counts=counts,
            config=config,
            losses=[rng.random() * 5 for _ in counts],
            plasticities=[rng.random() for _ in counts],
        )
        loaded = _load(tmp_path, payload)
        assert loaded["per_regime_accuracy"] == payload["per_regime_accuracy"]
