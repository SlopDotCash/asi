"""Canonical-zero gates for replay/frozen-feature development receipts.

``_float`` returned ``-0.0`` unchanged: it compares equal to ``0.0``, so it
passes the registered-arm hyperparameter gate (``hp != expected_hp``; the
mechanism-off arms register ``replay_weight``/``context_weight``/``mechanism`` as
``0.0``) and the screening-shard reload comparisons, but it serializes
differently in JSON.  A receipt spelling a zero hyperparameter, metric, or
timing value as ``-0.0`` therefore validated and was embedded as
``mechanism_receipt`` in shard JSON with bytes the genuine producer (which
emits ``0.0``) never produces, splitting receipt identity by zero spelling
alone.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from alberta_framework.benchmarks import ipmnist_screening
from alberta_framework.benchmarks.ipmnist_screening import (
    replay_frozen_development_result_payload,
    run_screening_config,
    screening_spec,
)
from alberta_framework.benchmarks.upgd_ipmnist import IPMNISTConfig
from alberta_framework.evaluation.replay_frozen_ipmnist_nonpromoting import (
    _float,
    validate_matched_replay_frozen_results,
    validate_replay_frozen_result,
)

_ARMS = (
    "replay_context_mechanism_off",
    "replay_gradient_only",
    "replay_context_only",
    "replay_context_full",
    "randumb_random_features",
    "ranpac_random_projection",
    "prol_prompt_mechanism_off",
    "prol_prompt_proxy",
)


def _config() -> IPMNISTConfig:
    return IPMNISTConfig(
        n_tasks=1, task_length=4, input_dim=4, hidden1=3, hidden2=2, n_classes=2
    )


def _data() -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray(
            [
                [-1.0, -0.5, 0.5, 1.0],
                [1.0, 0.5, -0.5, -1.0],
                [-0.5, 1.0, -1.0, 0.5],
                [0.5, -1.0, 1.0, -0.5],
            ],
            dtype=np.float32,
        ),
        np.asarray([0, 1, 0, 1], dtype=np.int32),
    )


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _receipt(arm: str = "replay_context_mechanism_off", seed: int = 7) -> dict[str, Any]:
    x, y = _data()
    result = run_screening_config(x, y, screening_spec(arm), seed, _config())
    return cast(
        dict[str, Any],
        replay_frozen_development_result_payload(result, outcome="inconclusive"),
    )


def test_float_canonicalizes_negative_zero() -> None:
    assert math.copysign(1.0, _float(-0.0, "x")) == 1.0
    assert _float(1.5, "x") == 1.5
    assert _float(0.0, "x") == 0.0


def test_float_still_refuses_non_finite_and_negative() -> None:
    for bad in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError, match="exact bounded nonnegative float"):
            _float(bad, "x")


def test_negative_zero_hyperparameters_canonicalize() -> None:
    genuine = _receipt()
    forged = copy.deepcopy(genuine)
    hyperparameters = cast(dict[str, float], forged["hyperparameters"])
    zero_keys = [key for key, value in hyperparameters.items() if value == 0.0]
    assert {"replay_weight", "context_weight"} <= set(zero_keys)
    for key in zero_keys:
        hyperparameters[key] = -0.0
    validated = validate_replay_frozen_result(forged)
    validated_hp = cast(dict[str, float], validated["hyperparameters"])
    for key in zero_keys:
        assert math.copysign(1.0, validated_hp[key]) == 1.0
    assert _canonical(validated) == _canonical(genuine)


def test_negative_zero_metrics_and_timing_canonicalize() -> None:
    genuine = _receipt()
    forged = copy.deepcopy(genuine)
    cast(dict[str, float], forged["metrics"])["mean_loss"] = -0.0
    cast(dict[str, object], forged["resources"])["timing_seconds"] = -0.0
    expected = copy.deepcopy(genuine)
    cast(dict[str, float], expected["metrics"])["mean_loss"] = 0.0
    cast(dict[str, object], expected["resources"])["timing_seconds"] = 0.0

    validated = validate_replay_frozen_result(forged)
    validated_metrics = cast(dict[str, float], validated["metrics"])
    validated_resources = cast(dict[str, object], validated["resources"])
    assert math.copysign(1.0, validated_metrics["mean_loss"]) == 1.0
    assert math.copysign(1.0, cast(float, validated_resources["timing_seconds"])) == 1.0
    assert _canonical(validated) == _canonical(validate_replay_frozen_result(expected))


def test_matched_panel_stores_one_zero_spelling() -> None:
    payloads = [_receipt(arm, seed=9) for arm in _ARMS]
    forged = copy.deepcopy(payloads)
    cast(dict[str, float], forged[0]["hyperparameters"])["replay_weight"] = -0.0
    cast(dict[str, float], forged[0]["hyperparameters"])["context_weight"] = -0.0
    cast(dict[str, float], forged[6]["hyperparameters"])["mechanism"] = -0.0
    cast(dict[str, float], forged[4]["hyperparameters"])["method"] = -0.0
    validated = validate_matched_replay_frozen_results(forged)
    assert _canonical(list(validated)) == _canonical(payloads)


def test_shard_roundtrip_stores_canonical_receipt_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        ipmnist_screening,
        "_validated_source_provenance",
        lambda value, *, context: dict(value),
    )
    monkeypatch.setattr(
        ipmnist_screening,
        "_validated_dataset_provenance",
        lambda value, *, context: dict(value),
    )
    monkeypatch.setattr(
        ipmnist_screening,
        "_validated_runtime_environment",
        lambda value, *, context: dict(value),
    )
    monkeypatch.setattr(
        ipmnist_screening,
        "_validate_dataset_config_binding",
        lambda dataset, config, *, context: None,
    )
    x, y = _data()
    result = run_screening_config(
        x, y, screening_spec("replay_context_mechanism_off"), 11, _config()
    )
    payload = ipmnist_screening.shard_payload(
        result, source_provenance={}, dataset_provenance={}, environment={}
    )
    genuine_receipt = copy.deepcopy(payload["mechanism_receipt"])
    payload["mechanism_receipt"]["hyperparameters"]["replay_weight"] = -0.0
    payload["mechanism_receipt"]["hyperparameters"]["context_weight"] = -0.0
    path = tmp_path / "mechanism_off.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    loaded_receipt = ipmnist_screening.load_shard(path)["mechanism_receipt"]
    loaded_hp = cast(dict[str, float], loaded_receipt["hyperparameters"])
    assert math.copysign(1.0, loaded_hp["replay_weight"]) == 1.0
    assert math.copysign(1.0, loaded_hp["context_weight"]) == 1.0
    assert _canonical(loaded_receipt) == _canonical(genuine_receipt)


def test_genuine_receipt_still_validates_unchanged() -> None:
    genuine = _receipt()
    validated = validate_replay_frozen_result(copy.deepcopy(genuine))
    assert _canonical(validated) == _canonical(genuine)
