"""Respelled per-regime curve leaves must not pass the micro shard validator.

The shard producer serializes each per-regime curve rounded to eight
decimals (unsigned zero) and the overall accuracy as ``float(...)`` of
canonicalized storage.  Domain validation alone admits respellings no
producer run emits: int spellings (``1`` for an accuracy of ``1.0``),
``-0.0`` entries that compare equal to ``0.0``, and entries carrying more
than the producer's eight decimals.  Accepted, the extra precision rides
into the merged summary's unrounded means and slopes, so arm ranking can
be decided by sub-1e-8 deltas below producer precision.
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
    micro_arm_spec,
    micro_shard_payload,
)

CONFIG = MicroStreamConfig(n_regimes=4, regime_length=25)


def _payload(seed: int = 0) -> dict:
    spec = micro_arm_spec("sgd_raw")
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


def test_genuine_producer_shard_loads_with_producer_curve_spellings(tmp_path: Path):
    payload = _payload()
    loaded = _load(tmp_path, payload)
    for fieldname in ("per_regime_accuracy", "per_regime_loss", "per_regime_plasticity"):
        assert [entry.hex() for entry in loaded[fieldname]] == [
            entry.hex() for entry in payload[fieldname]
        ]
    # Producer rounding is visible: the 9-decimal loss input is stored at 8.
    assert loaded["per_regime_loss"][0] == 0.12345679


@pytest.mark.parametrize(
    ("fieldname", "index", "respelled"),
    [
        ("per_regime_accuracy", 2, 1),
        ("per_regime_accuracy", 1, 0),
        ("per_regime_accuracy", 1, -0.0),
        ("per_regime_accuracy", 0, 0.400000001),
        ("per_regime_loss", 2, -0.0),
        ("per_regime_loss", 0, 0.123456789012),
        ("per_regime_plasticity", 2, 1),
        ("per_regime_plasticity", 3, -0.0),
    ],
)
def test_respelled_curve_entries_are_refused(
    tmp_path: Path, fieldname: str, index: int, respelled: object
):
    payload = _payload()
    payload[fieldname][index] = respelled
    with pytest.raises(ValueError, match="producer float spelling"):
        _load(tmp_path, payload)


def test_respelled_overall_accuracy_is_refused(tmp_path: Path):
    payload = _payload()
    payload["per_regime_accuracy"] = [1.0, 1.0, 1.0, 1.0]
    payload["overall_average_online_accuracy"] = 1
    with pytest.raises(ValueError, match="producer float spelling"):
        _load(tmp_path, payload)

    payload = _payload()
    payload["per_regime_accuracy"] = [0.0, 0.0, 0.0, 0.0]
    payload["overall_average_online_accuracy"] = -0.0
    with pytest.raises(ValueError, match="producer float spelling"):
        _load(tmp_path, payload)


def test_negative_zero_result_canonicalizes_to_unsigned_zero():
    spec = micro_arm_spec("sgd_raw")
    result = MicroRunResult(
        family=CONFIG.family,
        arm_name=spec.name,
        mechanism=spec.mechanism,
        hyperparameters=dict(spec.hyperparameters),
        seed=0,
        hidden1=8,
        hidden2=6,
        stream_config=CONFIG,
        per_regime_accuracy=np.asarray([-0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        per_regime_loss=np.asarray([-0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        per_regime_plasticity=np.asarray([0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        overall_accuracy=-0.0,
        wall_clock_seconds=1.234,
    )
    assert result.overall_accuracy.hex() == (0.0).hex()
    payload = micro_shard_payload(result)
    assert "-0.0" not in json.dumps(payload["per_regime_accuracy"])
    assert "-0.0" not in json.dumps(payload["per_regime_loss"])
    assert "-0.0" not in json.dumps(payload["overall_average_online_accuracy"])
