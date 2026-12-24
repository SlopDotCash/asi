"""Respelled hyperparameters must not pass the micro shard validator.

The shard producer emits ``dict(result.hyperparameters)`` for a run of the
registered arm, so every value is the registered float itself.  The plain
``!=`` binding after ``float()`` canonicalization admits respellings no
producer run emits: an int spelling (``0`` for the registered ``0.0``)
canonicalizes away, and ``-0.0`` survives canonicalization while comparing
equal to ``0.0`` — passing both the registry binding and the cross-seed
drift check, then forking the merged summary's hyperparameter bytes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from alberta_framework.benchmarks.micro_continual import (
    MICRO_ARM_REGISTRY,
    MicroRunResult,
    MicroStreamConfig,
    load_micro_shard,
    merge_micro_shards,
    micro_arm_spec,
    micro_shard_payload,
    write_micro_shard,
)

CONFIG = MicroStreamConfig(n_regimes=4, regime_length=25)


def _payload(arm_name: str = "sgd_raw", seed: int = 0) -> dict:
    spec = micro_arm_spec(arm_name)
    accuracy = np.asarray([0.4, 0.0, 1.0, 0.52], dtype=np.float64)
    result = MicroRunResult(
        family=CONFIG.family,
        arm_name=spec.name,
        mechanism=spec.mechanism,
        hyperparameters=dict(spec.hyperparameters),
        seed=seed,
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


def test_genuine_producer_shards_load_for_every_arm(tmp_path: Path):
    for arm_name, spec in MICRO_ARM_REGISTRY.items():
        loaded = _load(tmp_path, _payload(arm_name))
        assert set(loaded["hyperparameters"]) == set(spec.hyperparameters)
        for key, expected in spec.hyperparameters.items():
            assert loaded["hyperparameters"][key].hex() == expected.hex()


@pytest.mark.parametrize(
    ("arm_name", "key", "respelled"),
    [
        ("sgd_raw", "weight_decay", -0.0),
        ("sgd_raw", "weight_decay", 0),
        ("gated_norm", "shift_k", 1),
        ("gated_norm", "shift_refractory", -0.0),
        ("gated_norm", "shift_refractory", 0),
    ],
)
def test_respelled_hyperparameters_are_refused(
    tmp_path: Path, arm_name: str, key: str, respelled: object
):
    payload = _payload(arm_name)
    payload["hyperparameters"][key] = respelled
    with pytest.raises(ValueError, match="hyperparameters do not match registered arm"):
        _load(tmp_path, payload)


def test_cross_seed_negative_zero_drift_is_refused(tmp_path: Path):
    genuine = _payload(seed=0)
    respelled = json.loads(json.dumps(genuine))
    respelled["seed"] = 1
    respelled["hyperparameters"]["weight_decay"] = -0.0
    path_a = tmp_path / "a.json"
    path_b = tmp_path / "b.json"
    write_micro_shard(path_a, genuine)
    write_micro_shard(path_b, respelled)
    with pytest.raises(ValueError, match="hyperparameters"):
        merge_micro_shards([path_a, path_b], bayes_samples=1_000)


def test_merged_summary_keeps_registered_hyperparameter_spelling(tmp_path: Path):
    paths = []
    for seed in (0, 1):
        path = tmp_path / f"shard-{seed}.json"
        write_micro_shard(path, _payload(seed=seed))
        paths.append(path)
    summary = merge_micro_shards(paths, bayes_samples=1_000)
    emitted = summary["results"][0]["hyperparameters"]
    assert json.dumps(emitted, sort_keys=True) == json.dumps(
        dict(micro_arm_spec("sgd_raw").hyperparameters), sort_keys=True
    )
