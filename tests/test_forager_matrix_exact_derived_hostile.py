"""Hostile exact-derivation validation for forager matrix run payloads.

The run producers derive mean_reward (total / steps), the throughputs
(steps / max(duration, 1e-12) and count * steps / max(duration, 1e-12)),
duration_s (the runner execution duration itself), and final_ewm_reward
(the final curve EMA leaf itself) with single float operations or direct
copies, and emit every metric leaf as a JSON float. A within-tolerance
forgery, an int spelling, or a -0.0 duration must therefore be refused
instead of validating as a second spelling of the same run record.
"""

from __future__ import annotations

import copy
import json
import math
import random
from typing import Any

import numpy as np
import pytest

from alberta_framework.benchmarks import forager_matrix as matrix
from alberta_framework.benchmarks.forager import (
    FORAGER_ENVIRONMENT_RNG_SCHEDULE,
    AlbertaForagerConfig,
    ForagerBenchmarkConfig,
    ForagerRunResult,
    environment_rng_schedule_sha256,
    forager_metric_contract,
)

pytestmark = pytest.mark.unit

_KIND = "alberta_horde_ac"
_BATCH = (0, 1)


def _genuine_payload(rng: random.Random) -> tuple[dict[str, Any], dict[str, Any]]:
    config = AlbertaForagerConfig()
    bench = ForagerBenchmarkConfig(steps=12, record_every=12, jax_chunk_size=4)
    steps = bench.steps
    total = rng.uniform(-50.0, 50.0)
    duration = rng.uniform(0.001, 10.0)
    tail = np.array([rng.uniform(-1.0, 1.0) for _ in range(200)], dtype=np.float64)
    # Producer pair: final window mean via np.mean, curve leaf via the
    # float64 prefix-sum difference; the two may round differently.
    final_window = float(np.mean(tail))
    prefix = np.concatenate(([0.0], np.cumsum(tail, dtype=np.float64)))
    curve_window_last = float((prefix[-1] - prefix[0]) / tail.size)
    final_ewm = rng.uniform(-1.0, 1.0)
    run = ForagerRunResult(
        agent=_KIND,
        privileged=False,
        seed=0,
        steps=steps,
        total_reward=total,
        mean_reward=total / steps,
        final_window_mean_reward=final_window,
        final_ewm_reward=final_ewm,
        mean_ewm_reward=rng.uniform(-1.0, 1.0),
        fov_last_10pct_ema_auc=rng.uniform(-1.0, 1.0),
        mean_biome_regret=0.25,
        final_biome_regret=0.5,
        curve_steps=(1, steps),
        curve_ewm_reward=(rng.uniform(-1.0, 1.0), final_ewm),
        curve_window_reward=(rng.uniform(-1.0, 1.0), curve_window_last),
        duration_s=duration,
        frames_per_second=steps / max(duration, 1e-12),
        environment=bench.environment.to_dict(),
        metric_contract=forager_metric_contract(
            ewm_decay=bench.ewm_decay,
            final_window=bench.final_window,
            record_every=bench.record_every,
            steps=steps,
        ),
        agent_metadata={
            "name": _KIND,
            "privileged": False,
            "seed": 0,
            "config": config.to_dict(),
            "environment_rng_schedule": FORAGER_ENVIRONMENT_RNG_SCHEDULE,
            "environment_rng_schedule_sha256": environment_rng_schedule_sha256(),
            "runner": {
                "kind": "jax_batched_scan",
                "batch_mode": "vmap",
                "batch_seeds": list(_BATCH),
                "batch_size": len(_BATCH),
                "chunk_size": bench.jax_chunk_size,
                "overall_duration_s": duration + 0.5,
                "setup_duration_s": 0.25,
                "compile_duration_s": 0.25,
                "execution_duration_s": duration,
                "aggregate_transitions_per_second": (
                    len(_BATCH) * steps / max(duration, 1e-12)
                ),
                "per_seed_effective_frames_per_second": (
                    steps / max(duration, 1e-12)
                ),
            },
        },
    )
    payload = json.loads(json.dumps(matrix._run_to_payload(run)))
    kwargs: dict[str, Any] = {
        "path": "run",
        "expected_seed": 0,
        "expected_steps": steps,
        "expected_kind": _KIND,
        "expected_config": config.to_dict(),
        "expected_environment": bench.environment.to_dict(),
        "expected_metric_contract": run.metric_contract,
        "expected_chunk_size": bench.jax_chunk_size,
        "expected_mode": "vmap",
        "expected_batch_seeds": _BATCH,
    }
    return payload, kwargs


def _validate(payload: dict[str, Any], kwargs: dict[str, Any]) -> ForagerRunResult:
    return matrix._run_from_payload(payload, **kwargs)


def test_genuine_producer_payloads_validate() -> None:
    rng = random.Random(20261217)
    for _ in range(200):
        payload, kwargs = _genuine_payload(rng)
        result = _validate(payload, kwargs)
        assert result.mean_reward == payload["mean_reward"]


def test_within_tolerance_mean_forgery_refused() -> None:
    payload, kwargs = _genuine_payload(random.Random(1))
    payload["mean_reward"] += 5e-13
    with pytest.raises(matrix.ForagerMatrixStateError, match="mean_reward"):
        _validate(payload, kwargs)


def test_int_spelled_total_refused() -> None:
    payload, kwargs = _genuine_payload(random.Random(2))
    payload["total_reward"] = 17
    payload["mean_reward"] = 17 / payload["steps"]
    with pytest.raises(matrix.ForagerMatrixStateError, match="total_reward"):
        _validate(payload, kwargs)


def test_int_spelled_curve_leaf_refused() -> None:
    payload, kwargs = _genuine_payload(random.Random(3))
    payload["curve_ewm_reward"][0] = 1
    with pytest.raises(matrix.ForagerMatrixStateError, match="curve_ewm_reward"):
        _validate(payload, kwargs)


def test_within_tolerance_final_ewm_forgery_refused() -> None:
    payload, kwargs = _genuine_payload(random.Random(4))
    payload["final_ewm_reward"] += 5e-13
    with pytest.raises(matrix.ForagerMatrixStateError, match="final_ewm_reward"):
        _validate(payload, kwargs)


def test_respelled_duration_refused() -> None:
    payload, kwargs = _genuine_payload(random.Random(5))
    payload["duration_s"] *= 1.0 + 5e-13
    with pytest.raises(matrix.ForagerMatrixStateError, match="duration_s"):
        _validate(payload, kwargs)


def test_negative_zero_duration_refused() -> None:
    payload, kwargs = _genuine_payload(random.Random(6))
    runner = payload["agent_metadata"]["runner"]
    runner["execution_duration_s"] = 0.0
    runner["overall_duration_s"] = 0.5
    runner["per_seed_effective_frames_per_second"] = payload["steps"] / 1e-12
    runner["aggregate_transitions_per_second"] = len(_BATCH) * payload["steps"] / 1e-12
    payload["frames_per_second"] = payload["steps"] / 1e-12
    payload["duration_s"] = -0.0
    with pytest.raises(matrix.ForagerMatrixStateError, match="duration_s"):
        _validate(payload, kwargs)


def test_respelled_throughputs_refused() -> None:
    payload, kwargs = _genuine_payload(random.Random(7))
    payload["frames_per_second"] *= 1.0 + 5e-10
    with pytest.raises(matrix.ForagerMatrixStateError, match="frames_per_second"):
        _validate(payload, kwargs)

    payload, kwargs = _genuine_payload(random.Random(8))
    runner = payload["agent_metadata"]["runner"]
    runner["aggregate_transitions_per_second"] *= 1.0 + 5e-10
    with pytest.raises(matrix.ForagerMatrixStateError, match="throughput"):
        _validate(payload, kwargs)

    payload, kwargs = _genuine_payload(random.Random(9))
    runner = payload["agent_metadata"]["runner"]
    runner["per_seed_effective_frames_per_second"] *= 1.0 + 5e-10
    with pytest.raises(matrix.ForagerMatrixStateError, match="throughput"):
        _validate(payload, kwargs)


def test_int_spelled_biome_regret_refused_but_none_accepted() -> None:
    payload, kwargs = _genuine_payload(random.Random(10))
    payload["mean_biome_regret"] = 1
    with pytest.raises(matrix.ForagerMatrixStateError, match="mean_biome_regret"):
        _validate(payload, kwargs)

    payload, kwargs = _genuine_payload(random.Random(11))
    payload["mean_biome_regret"] = None
    payload["final_biome_regret"] = None
    result = _validate(payload, kwargs)
    assert math.isnan(result.mean_biome_regret)


def test_final_window_tolerance_retained_for_producer_rounding() -> None:
    # np.mean and the prefix-sum difference disagree in the last ulps for
    # most tails; the genuine pair must still validate.
    rng = random.Random(12)
    differing = 0
    for _ in range(50):
        payload, kwargs = _genuine_payload(rng)
        if payload["final_window_mean_reward"] != payload["curve_window_reward"][-1]:
            differing += 1
        _validate(copy.deepcopy(payload), kwargs)
    assert differing > 0
