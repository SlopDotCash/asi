"""Negative zero must not split L2-ER receipt or matched-report identity."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from typing import cast

import numpy as np
import pytest

from alberta_framework.benchmarks import l2er_matched_development as matched
from alberta_framework.benchmarks.ipmnist_screening import (
    ScreeningRunResult,
    l2er_development_result_payload,
    screening_spec,
)
from alberta_framework.benchmarks.upgd_ipmnist import IPMNISTConfig
from alberta_framework.evaluation.l2er_ipmnist_nonpromoting import (
    validate_l2er_development_result,
    validate_matched_l2er_development_results,
)


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _result(name: str) -> ScreeningRunResult:
    return ScreeningRunResult(
        config_name=name,
        base_learner="upgd_w",
        hyperparameters=dict(screening_spec(name).hyperparameters),
        seed=7,
        config=IPMNISTConfig(
            n_tasks=1, task_length=100, input_dim=2, hidden1=2, hidden2=2, n_classes=2
        ),
        per_task_accuracy=np.asarray([0.6], dtype=np.float64),
        per_task_loss=np.asarray([0.0], dtype=np.float64),
        per_task_plasticity=np.asarray([0.1], dtype=np.float64),
        wall_clock_seconds=0.0,
    )


def _genuine() -> dict[str, object]:
    return l2er_development_result_payload(_result("l2er_mechanism_off"), outcome="inconclusive")


def test_negative_zero_hyperparameters_metrics_and_timing_canonicalize() -> None:
    genuine = _genuine()
    forged = deepcopy(genuine)
    hp = cast(dict[str, float], forged["hyperparameters"])
    hp["weight_decay"] = -0.0
    hp["er_step_size"] = -0.0
    hp["er_enabled"] = -0.0
    metrics = cast(dict[str, float], forged["metrics"])
    metrics["mean_loss"] = -0.0
    resources = cast(dict[str, object], forged["resources"])
    resources["timing_seconds"] = -0.0

    validated = validate_l2er_development_result(forged)
    validated_hp = cast(dict[str, float], validated["hyperparameters"])
    validated_metrics = cast(dict[str, float], validated["metrics"])
    validated_resources = cast(dict[str, object], validated["resources"])
    for value in (
        validated_hp["weight_decay"],
        validated_hp["er_step_size"],
        validated_hp["er_enabled"],
        validated_metrics["mean_loss"],
        cast(float, validated_resources["timing_seconds"]),
    ):
        assert math.copysign(1.0, value) == 1.0
    assert _canonical(validated) == _canonical(genuine)


def test_negative_zero_accuracy_still_on_lattice_and_canonicalizes() -> None:
    result = ScreeningRunResult(
        config_name="l2er_mechanism_off",
        base_learner="upgd_w",
        hyperparameters=dict(screening_spec("l2er_mechanism_off").hyperparameters),
        seed=7,
        config=IPMNISTConfig(
            n_tasks=1, task_length=100, input_dim=2, hidden1=2, hidden2=2, n_classes=2
        ),
        per_task_accuracy=np.asarray([0.0], dtype=np.float64),
        per_task_loss=np.asarray([0.7], dtype=np.float64),
        per_task_plasticity=np.asarray([0.1], dtype=np.float64),
        wall_clock_seconds=1.5,
    )
    genuine = l2er_development_result_payload(result, outcome="inconclusive")
    forged = deepcopy(genuine)
    cast(dict[str, float], forged["metrics"])["mean_online_accuracy"] = -0.0
    validated = validate_l2er_development_result(forged)
    accuracy = cast(dict[str, float], validated["metrics"])["mean_online_accuracy"]
    assert math.copysign(1.0, accuracy) == 1.0
    assert _canonical(validated) == _canonical(genuine)


def test_matched_panel_stores_one_zero_spelling() -> None:
    payloads = [
        l2er_development_result_payload(_result(arm), outcome="inconclusive")
        for arm in (
            "l2er_mechanism_off",
            "l2er_l2_only",
            "l2er_er_only",
            "l2er_combined",
        )
    ]
    forged = deepcopy(payloads)
    cast(dict[str, float], forged[0]["hyperparameters"])["weight_decay"] = -0.0
    cast(dict[str, float], forged[1]["metrics"])["mean_loss"] = -0.0
    validated = validate_matched_l2er_development_results(forged)
    assert _canonical(list(validated)) == _canonical(payloads)


def test_nonfinite_and_negative_values_still_refused() -> None:
    genuine = _genuine()
    for bad in (float("nan"), float("inf"), -1.0):
        forged = deepcopy(genuine)
        cast(dict[str, float], forged["metrics"])["mean_loss"] = bad
        with pytest.raises(ValueError, match="mean_loss"):
            validate_l2er_development_result(forged)
    assert validate_l2er_development_result(deepcopy(genuine)) == genuine


def _report_results() -> list[ScreeningRunResult]:
    offsets = {
        "l2er_mechanism_off": 0.0,
        "l2er_l2_only": 0.0,
        "l2er_er_only": -0.02,
        "l2er_combined": 0.03,
    }
    results = []
    for seed in matched.SEEDS:
        for arm in matched.ARMS:
            spec = screening_spec(arm)
            accuracy = 0.5 + offsets[arm]
            results.append(
                ScreeningRunResult(
                    config_name=arm,
                    base_learner=spec.base_learner,
                    hyperparameters=dict(spec.hyperparameters),
                    seed=seed,
                    config=matched.CONFIG,
                    per_task_accuracy=np.asarray([accuracy, accuracy], dtype=np.float64),
                    per_task_loss=np.asarray([0.8, 0.7], dtype=np.float64),
                    per_task_plasticity=np.asarray([0.1, 0.2], dtype=np.float64),
                    wall_clock_seconds=1.0,
                )
            )
    return results


def test_matched_report_negative_zero_spellings_canonicalize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(matched, "_validated_source_provenance", lambda value, **_: value)
    monkeypatch.setattr(matched, "_validated_dataset_provenance", lambda value, **_: value)
    monkeypatch.setattr(matched, "_validated_runtime_environment", lambda value, **_: value)
    report = matched.build_report(
        _report_results(), source_provenance={}, dataset_provenance={}, environment={}
    )
    forged = deepcopy(report)
    cast(dict[str, object], forged["plan"])["null_delta"] = -0.0
    records = cast(list[dict[str, object]], forged["records"])
    cast(dict[str, float], records[0]["hyperparameters"])["weight_decay"] = -0.0
    paired = cast(dict[str, dict[str, object]], forged["paired_comparisons"])
    paired["l2er_l2_only"]["deltas"] = [-0.0, -0.0, -0.0]
    paired["l2er_l2_only"]["mean_delta"] = -0.0
    paired["l2er_l2_only"]["ci95_lower"] = -0.0
    paired["l2er_l2_only"]["ci95_upper"] = -0.0

    validated = matched.validate_report(forged, require_current_source=False)
    encoded = (
        json.dumps(validated, allow_nan=False, indent=1, sort_keys=True) + "\n"
    ).encode("utf-8")
    genuine_encoded = (
        json.dumps(report, allow_nan=False, indent=1, sort_keys=True) + "\n"
    ).encode("utf-8")
    # Walk the validated values rather than substring-matching the encoding:
    # legitimate negative deltas such as -0.02 contain the bytes b"-0.0".
    def assert_no_negative_zero(value: object) -> None:
        if type(value) is float:
            assert math.copysign(1.0, value) == 1.0 or value != 0.0
        elif type(value) is dict:
            for item in cast(dict[str, object], value).values():
                assert_no_negative_zero(item)
        elif type(value) is list:
            for item in cast(list[object], value):
                assert_no_negative_zero(item)

    assert_no_negative_zero(validated)
    record_hp = cast(
        dict[str, float],
        cast(list[dict[str, object]], validated["records"])[0]["hyperparameters"],
    )
    assert math.copysign(1.0, record_hp["weight_decay"]) == 1.0
    assert encoded == genuine_encoded
    assert matched.validate_report(report, require_current_source=False) == report
