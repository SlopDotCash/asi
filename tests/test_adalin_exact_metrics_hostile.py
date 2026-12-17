"""Hostile exact-derivation validation for AdaLin result metrics.

The producer derives each task accuracy as an integer correct-count over
its task total (``task_correct / examples_per_task`` online,
``test_correct / test_total`` for the paper test), the whole-stream
accuracy as ``online_correct / observations``, and the paper mean as
``float(np.mean(task_test))``, emitting every leaf as a JSON float. A
within-tolerance forgery, an off-grid task leaf, an int spelling, or a
-0.0 leaf must therefore be refused instead of validating as a second
spelling of the same result.
"""

from __future__ import annotations

import copy
import json
import random
from typing import Any

import numpy as np
import pytest

from alberta_framework.benchmarks.adalin import (
    AdaLinConfig,
    run_adalin_development,
    validate_adalin_result,
)

pytestmark = pytest.mark.unit

_CONFIG = AdaLinConfig(
    tasks=3, examples_per_task=8, batch_size=2, hidden_widths=(3, 2), classes=2
)
_TEST_EXAMPLES = 8


def _genuine_result(train_y: np.ndarray, test_y: np.ndarray) -> dict[str, Any]:
    inputs = np.zeros((8, 4), np.float32)
    result = run_adalin_development(
        inputs, train_y, inputs, test_y, config=_CONFIG, seed=3
    )
    return json.loads(json.dumps(result))


def _mixed_result() -> dict[str, Any]:
    # Online leaves [0.75, 1.0, 1.0]; test leaves [0.5, 0.5, 0.5].
    return _genuine_result(
        np.ones(8, np.int32), np.array([0, 1, 0, 1, 0, 1, 0, 1], np.int32)
    )


def _zero_result() -> dict[str, Any]:
    # Online leaves [1.0, 1.0, 1.0]; test leaves [0.0, 0.0, 0.0].
    return _genuine_result(np.zeros(8, np.int32), np.ones(8, np.int32))


def _canonical(payload: dict[str, Any]) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _refused(payload: dict[str, Any], genuine: dict[str, Any]) -> None:
    assert _canonical(payload) != _canonical(genuine)
    with pytest.raises(ValueError):
        validate_adalin_result(payload)


def test_genuine_producer_results_validate() -> None:
    validate_adalin_result(_mixed_result())
    validate_adalin_result(_zero_result())


def test_paper_mean_within_former_tolerance_is_refused() -> None:
    genuine = _mixed_result()
    forged = copy.deepcopy(genuine)
    forged["metrics"]["paper_current_task_test_accuracy_mean"] += 5e-16
    _refused(forged, genuine)


def test_whole_stream_np_mean_respelling_is_refused() -> None:
    genuine = _mixed_result()
    forged = copy.deepcopy(genuine)
    online = forged["metrics"]["task_preupdate_online_accuracy"]
    forged["metrics"]["asi_whole_stream_preupdate_online_accuracy"] = (
        float(np.mean(online)) + 9e-16
    )
    _refused(forged, genuine)


def test_off_grid_online_leaf_with_adjusted_mean_is_refused() -> None:
    genuine = _mixed_result()
    forged = copy.deepcopy(genuine)
    forged["metrics"]["task_preupdate_online_accuracy"][0] += 5e-16
    forged["metrics"]["asi_whole_stream_preupdate_online_accuracy"] = float(
        np.mean(forged["metrics"]["task_preupdate_online_accuracy"])
    )
    _refused(forged, genuine)


def test_off_grid_test_leaf_with_adjusted_mean_is_refused() -> None:
    genuine = _mixed_result()
    forged = copy.deepcopy(genuine)
    forged["metrics"]["task_postupdate_test_accuracy"][0] += 5e-16
    forged["metrics"]["paper_current_task_test_accuracy_mean"] = float(
        np.mean(forged["metrics"]["task_postupdate_test_accuracy"])
    )
    _refused(forged, genuine)


def test_negative_zero_leaves_are_refused() -> None:
    genuine = _zero_result()
    forged = copy.deepcopy(genuine)
    forged["metrics"]["task_postupdate_test_accuracy"][0] = -0.0
    _refused(forged, genuine)
    forged = copy.deepcopy(genuine)
    forged["metrics"]["paper_current_task_test_accuracy_mean"] = -0.0
    _refused(forged, genuine)


def test_int_spellings_are_refused() -> None:
    genuine = _zero_result()
    for mutate in (
        lambda m: m["task_postupdate_test_accuracy"].__setitem__(0, 0),
        lambda m: m["task_preupdate_online_accuracy"].__setitem__(0, 1),
        lambda m: m.__setitem__("paper_current_task_test_accuracy_mean", 0),
        lambda m: m.__setitem__("asi_whole_stream_preupdate_online_accuracy", 1),
    ):
        forged = copy.deepcopy(genuine)
        mutate(forged["metrics"])
        _refused(forged, genuine)


def test_randomized_producer_grid_payloads_validate() -> None:
    # Genuine control: every payload on the producer's count grid with
    # producer-derived means must validate, so the exact bindings reject
    # no genuine result.
    rng = random.Random(20261217)
    genuine = _mixed_result()
    for _ in range(200):
        online_counts = [
            rng.randint(0, _CONFIG.examples_per_task) for _ in range(_CONFIG.tasks)
        ]
        tested_counts = [
            rng.randint(0, _TEST_EXAMPLES) for _ in range(_CONFIG.tasks)
        ]
        payload = copy.deepcopy(genuine)
        payload["metrics"]["task_preupdate_online_accuracy"] = [
            count / _CONFIG.examples_per_task for count in online_counts
        ]
        payload["metrics"]["task_postupdate_test_accuracy"] = [
            count / _TEST_EXAMPLES for count in tested_counts
        ]
        payload["metrics"]["asi_whole_stream_preupdate_online_accuracy"] = sum(
            online_counts
        ) / (_CONFIG.tasks * _CONFIG.examples_per_task)
        payload["metrics"]["paper_current_task_test_accuracy_mean"] = float(
            np.mean(payload["metrics"]["task_postupdate_test_accuracy"])
        )
        validate_adalin_result(json.loads(json.dumps(payload)))
