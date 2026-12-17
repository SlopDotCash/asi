"""Respelled stream_config float leaves must not pass the micro shard validator.

The shard producer serializes ``result.stream_config.to_config()``, so every
float leaf is the stored float itself.  Reconstruction alone admits
respellings no producer run emits: an int spelling (``2`` for
``spectrum_decades: 2.0``) canonicalizes inside the constructor, and
``-0.0`` for a lower-bound-0.0 leaf survives storage while comparing equal
to ``0.0``.  Accepted, the raw leaves ride into the batch contract's
raw-tuple compare (which collapses ``-0.0``/``0.0`` and int/float
spellings), so a ``-0.0`` shard and a ``0.0`` shard merge as one config
and the summary's ``stream_config`` bytes depend on shard order.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from alberta_framework.benchmarks.micro_continual import (
    MicroRunResult,
    MicroStreamConfig,
    load_micro_shard,
    merge_micro_shards,
    micro_arm_spec,
    micro_shard_payload,
    write_micro_shard,
)

CONFIG = MicroStreamConfig(n_regimes=4, regime_length=25)


def _payload(seed: int = 0, config: MicroStreamConfig = CONFIG) -> dict:
    spec = micro_arm_spec("sgd_raw")
    accuracy = np.asarray([0.4, 0.0, 1.0, 0.52], dtype=np.float64)
    result = MicroRunResult(
        family=config.family,
        arm_name=spec.name,
        mechanism=spec.mechanism,
        hyperparameters=dict(spec.hyperparameters),
        seed=seed,
        hidden1=8,
        hidden2=6,
        stream_config=config,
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


def test_genuine_producer_shard_loads_with_canonical_stream_config(tmp_path: Path):
    loaded = _load(tmp_path, _payload())
    assert loaded["stream_config"] == CONFIG.to_config()
    for name, expected in CONFIG.to_config().items():
        if type(expected) is float:
            assert loaded["stream_config"][name].hex() == expected.hex()


@pytest.mark.parametrize(
    ("name", "respelled"),
    [
        ("spectrum_decades", 2),
        ("spectrum_decades", -0.0),
        ("component_scale", -0.0),
        ("offset_scale", -0.0),
        ("noise_scale", 1),
        ("class_sparsity", 1),
        ("scale_shift_max", 4),
    ],
)
def test_respelled_stream_config_float_leaves_are_refused(
    tmp_path: Path, name: str, respelled: object
):
    payload = _payload()
    payload["stream_config"][name] = respelled
    with pytest.raises(ValueError, match="producer float spelling"):
        _load(tmp_path, payload)


def test_negative_zero_config_canonicalizes_to_unsigned_zero():
    config = MicroStreamConfig(
        n_regimes=4, regime_length=25, spectrum_decades=-0.0, offset_scale=-0.0
    )
    assert config.spectrum_decades.hex() == (0.0).hex()
    assert config.offset_scale.hex() == (0.0).hex()
    assert "-0.0" not in json.dumps(config.to_config())


def test_merged_summary_stream_config_bytes_do_not_depend_on_shard_order(
    tmp_path: Path,
):
    zero = MicroStreamConfig(n_regimes=4, regime_length=25, spectrum_decades=0.0)
    paths = []
    for seed in (0, 1):
        path = tmp_path / f"shard-{seed}.json"
        write_micro_shard(path, _payload(seed=seed, config=zero))
        paths.append(path)
    forward = merge_micro_shards(paths, bayes_samples=1_000)
    backward = merge_micro_shards(paths[::-1], bayes_samples=1_000)
    assert json.dumps(forward["stream_config"], sort_keys=True) == json.dumps(
        backward["stream_config"], sort_keys=True
    )
    assert forward["stream_config"] == zero.to_config()
