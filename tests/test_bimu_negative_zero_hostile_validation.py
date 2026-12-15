"""Negative-zero spellings must not validate as canonical BiMU zeros.

Producer zeros are always ``+0.0``: metrics are counts over example totals,
the paper metric is a mean of those ratios, timing is a clock difference,
and the zero query threshold is the literal ``0.0``. Because ``-0.0``
serializes to different canonical JSON bytes, crediting it mints a second
shard/aggregate digest for identical values. Timing spellings survive even
strict reexecution, which deliberately excludes timing from its comparison.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import pytest

import alberta_framework.evaluation.bimu_matched_campaign as campaign
import alberta_framework.evaluation.bimu_matched_nonpromoting as plan_module
from alberta_framework.benchmarks.bimu import (
    BiMUConfig,
    _finite_float,
    run_bimu_development,
    validate_bimu_result,
)
from alberta_framework.evaluation.bimu_matched_nonpromoting import _test_plan


def _tiny_config(**overrides: object) -> BiMUConfig:
    values: dict[str, object] = {
        "input_dim": 4,
        "hidden_units": 3,
        "n_classes": 2,
        "n_tasks": 5,
        "train_examples_per_task": 4,
        "test_examples_per_task": 2,
        "train_samples": 2,
        "test_samples": 3,
        "query_samples": 3,
        "temperature": 1.0,
        "likelihood_multiplier": 2.0,
        "kl_multiplier": 0.5,
        "alpha_max": 0.1,
        "memory_window": 7,
        "gradient_scale": 1.5,
        "query_threshold": 0.0,
    }
    values.update(overrides)
    return BiMUConfig(**values)


def _tiny_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_x = np.asarray(
        [
            [2.0, 1.0, -1.0, -2.0],
            [-2.0, -1.0, 1.0, 2.0],
            [1.5, -0.5, 0.5, -1.5],
            [-1.5, 0.5, -0.5, 1.5],
        ],
        dtype=np.float32,
    )
    train_y = np.asarray([0, 1, 0, 1], dtype=np.int32)
    test_x = np.asarray([[1.0, 0.5, -0.5, -1.0], [-1.0, -0.5, 0.5, 1.0]], dtype=np.float32)
    test_y = np.asarray([0, 1], dtype=np.int32)
    return train_x, train_y, test_x, test_y


def _zero_metrics(zero: float) -> dict[str, Any]:
    return {
        "paper_late_five_test_accuracy": zero,
        "asi_whole_stream_online_accuracy": zero,
        "final_five_test_accuracy": [zero] * 5,
        "online_correct": 0,
        "final_five_test_correct": [0] * 5,
    }


def _slice_data() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.arange(8 * 4, dtype=np.float32).reshape(8, 4) / np.float32(32.0)
    y = np.arange(8, dtype=np.int32) % 2
    return x[:4], y[:4], x[4:], y[4:]


def _resign(payload: dict[str, Any], field: str = "shard_sha256") -> None:
    payload[field] = campaign.digest_without(payload, field)


@pytest.fixture
def tiny_campaign(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> Any:
    plan = _test_plan(input_dim=4, n_classes=2, examples=4)
    monkeypatch.setattr(plan_module, "FROZEN_BIMU_MATCHED_PLAN", plan)
    monkeypatch.setattr(plan_module, "EXECUTION_AUTHORIZED", True)
    monkeypatch.setattr(plan_module, "AUTHORIZATION_TRANSITION_APPROVED", True)
    monkeypatch.setattr(
        plan_module,
        "FROZEN_PLAN_SHA256",
        campaign._sha256(plan_module._plan_payload(plan)),
    )
    monkeypatch.setattr(campaign, "FROZEN_BIMU_MATCHED_PLAN", plan)
    monkeypatch.setattr(campaign, "EXECUTION_AUTHORIZED", True)
    monkeypatch.setattr(campaign, "AUTHORIZATION_TRANSITION_APPROVED", True)
    monkeypatch.setattr(campaign, "REGISTERED_OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(campaign, "load_frozen_bimu_dataset", lambda _home=None: _slice_data())
    process_index = 0

    def distinct_process_identity() -> dict[str, object]:
        nonlocal process_index
        process_index += 1
        identity: dict[str, object] = {
            "schema": campaign.PROCESS_SCHEMA,
            "pid": 10_000 + process_index,
            "proc_start_ticks": 20_000 + process_index,
            "boot_id_sha256": "a" * 64,
            "invocation_nonce": f"{process_index:032x}",
            "fresh_process_required": True,
            "identity_is_not_attestation": True,
        }
        identity["execution_instance_id"] = campaign.digest_without(
            identity, "execution_instance_id"
        )
        return identity

    monkeypatch.setattr(campaign, "_process_identity", distinct_process_identity)
    return plan


def test_config_refuses_negative_zero_query_threshold() -> None:
    with pytest.raises(ValueError, match=r"query_threshold must be >= 0\.0"):
        _tiny_config(query_threshold=-0.0)
    with pytest.raises(ValueError, match="temperature must be positive"):
        _tiny_config(temperature=-0.0)
    config = _tiny_config()
    assert math.copysign(1.0, config.query_threshold) > 0.0


def test_result_validator_refuses_negative_zero_protocol() -> None:
    payload = run_bimu_development(*_tiny_data(), config=_tiny_config(), seed=37)
    validate_bimu_result(payload)

    forged = copy.deepcopy(payload)
    forged["protocol"]["query_threshold"] = -0.0
    with pytest.raises(ValueError, match=r"query_threshold must be >= 0\.0"):
        validate_bimu_result(forged)


def test_result_validator_refuses_negative_zero_metrics() -> None:
    payload = run_bimu_development(*_tiny_data(), config=_tiny_config(), seed=37)

    genuine_zero = copy.deepcopy(payload)
    genuine_zero["metrics"] = _zero_metrics(0.0)
    validate_bimu_result(genuine_zero)

    forged = copy.deepcopy(payload)
    forged["metrics"] = _zero_metrics(-0.0)
    with pytest.raises(
        ValueError, match=r"final_five_test_accuracy\[0\] must be >= 0\.0"
    ):
        validate_bimu_result(forged)

    forged = copy.deepcopy(payload)
    forged["metrics"] = _zero_metrics(0.0)
    forged["metrics"]["paper_late_five_test_accuracy"] = -0.0
    with pytest.raises(
        ValueError, match=r"paper_late_five_test_accuracy must be >= 0\.0"
    ):
        validate_bimu_result(forged)


def test_result_validator_refuses_negative_zero_timing() -> None:
    payload = run_bimu_development(*_tiny_data(), config=_tiny_config(), seed=37)

    genuine_zero = copy.deepcopy(payload)
    genuine_zero["timing"]["wall_clock_seconds"] = 0.0
    validate_bimu_result(genuine_zero)

    forged = copy.deepcopy(payload)
    forged["timing"]["wall_clock_seconds"] = -0.0
    with pytest.raises(ValueError, match=r"wall_clock_seconds must be >= 0\.0"):
        validate_bimu_result(forged)


def test_shard_validator_refuses_negative_zero_shard_timing(tiny_campaign: Any) -> None:
    shard = campaign.run_bimu_shard("memory_off", 157001)
    assert campaign.validate_bimu_shard(shard) == shard

    genuine_zero = copy.deepcopy(shard)
    genuine_zero["timing"]["wall_clock_seconds"] = 0.0
    genuine_zero["timing"]["process_cpu_seconds"] = 0.0
    _resign(genuine_zero)
    assert campaign.validate_bimu_shard(genuine_zero) == genuine_zero

    forged = copy.deepcopy(shard)
    forged["timing"]["wall_clock_seconds"] = -0.0
    _resign(forged)
    assert campaign._canonical(forged) != campaign._canonical(genuine_zero)
    with pytest.raises(ValueError, match="wall timing must be one finite nonnegative float"):
        campaign.validate_bimu_shard(forged)

    forged = copy.deepcopy(shard)
    forged["timing"]["process_cpu_seconds"] = -0.0
    _resign(forged)
    with pytest.raises(ValueError, match="CPU timing must be one finite nonnegative float"):
        campaign.validate_bimu_shard(forged)


def test_shard_validator_refuses_negative_zero_result_fields(tiny_campaign: Any) -> None:
    shard = campaign.run_bimu_shard("bimu", 157002)

    genuine_zero = copy.deepcopy(shard)
    genuine_zero["result"]["metrics"] = _zero_metrics(0.0)
    _resign(genuine_zero)
    assert campaign.validate_bimu_shard(genuine_zero) == genuine_zero

    forged = copy.deepcopy(shard)
    forged["result"]["metrics"] = _zero_metrics(-0.0)
    _resign(forged)
    with pytest.raises(
        ValueError, match=r"final_five_test_accuracy\[0\] must be >= 0\.0"
    ):
        campaign.validate_bimu_shard(forged)

    forged = copy.deepcopy(shard)
    forged["result"]["timing"]["wall_clock_seconds"] = -0.0
    _resign(forged)
    with pytest.raises(ValueError, match=r"wall_clock_seconds must be >= 0\.0"):
        campaign.validate_bimu_shard(forged)


def test_reexecution_refuses_negative_zero_timing(tiny_campaign: Any) -> None:
    arrays = _slice_data()
    shard = campaign.run_bimu_shard("bimu", 157002)
    assert campaign.validate_bimu_shard_by_reexecution(shard, *arrays) == shard

    forged = copy.deepcopy(shard)
    forged["result"]["timing"]["wall_clock_seconds"] = -0.0
    _resign(forged)
    with pytest.raises(ValueError, match=r"wall_clock_seconds must be >= 0\.0"):
        campaign.validate_bimu_shard_by_reexecution(forged, *arrays)

    forged = copy.deepcopy(shard)
    forged["timing"]["wall_clock_seconds"] = -0.0
    _resign(forged)
    with pytest.raises(ValueError, match="wall timing must be one finite nonnegative float"):
        campaign.validate_bimu_shard_by_reexecution(forged, *arrays)


def test_aggregate_refuses_negative_zero_timing_shard(tiny_campaign: Any) -> None:
    shards = [
        campaign.run_bimu_shard(arm, seed)
        for seed in (157001, 157002, 157003)
        for arm in ("memory_off", "bimu")
    ]
    aggregate = campaign.summarize_bimu_shards(shards)
    campaign.validate_bimu_aggregate(aggregate)

    forged = copy.deepcopy(shards)
    forged[0]["timing"]["wall_clock_seconds"] = -0.0
    _resign(forged[0])
    with pytest.raises(ValueError, match="wall timing must be one finite nonnegative float"):
        campaign.summarize_bimu_shards(forged)


def test_finite_float_refuses_negative_zero_at_signed_bounds() -> None:
    # The shared helper must refuse the -0.0 spelling even where the
    # lower bound is below zero (or absent): zero is spelled +0.0
    # canonically, so -0.0 would mint a second digest for one value.
    assert _finite_float(0.0, "signed", lower=-1.0) == 0.0
    assert _finite_float(-0.5, "signed", lower=-1.0) == -0.5
    with pytest.raises(ValueError, match="signed must not be negative zero"):
        _finite_float(-0.0, "signed", lower=-1.0)
    with pytest.raises(ValueError, match="signed must not be negative zero"):
        _finite_float(-0.0, "signed")
    with pytest.raises(ValueError, match=r"signed must be >= 0\.0"):
        _finite_float(-0.0, "signed", lower=0.0)
