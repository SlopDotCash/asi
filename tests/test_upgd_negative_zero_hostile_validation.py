"""Negative-zero spellings must not alias producer zeros in UPGD evidence.

Producer zeros are +0.0 (accuracy counts over task_length, clipped
plasticity, literal 0.0 hyperparameters). A -0.0 respelling serializes to
different canonical JSON bytes, so crediting it mints a second evidence
digest for identical values.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from alberta_framework.benchmarks.upgd_ipmnist import (
    NONPROMOTING_POLICY,
    PARTIAL_SCHEMA,
    PROTOCOL_DEVIATIONS,
)
from alberta_framework.evaluation.upgd_ipmnist_nonpromoting import (
    EXPECTED_CONFIG,
    EXPECTED_HYPERPARAMETERS,
    UPGD_IPMNIST_PARTIAL_SCHEMA,
    validate_upgd_ipmnist_artifact,
    validate_upgd_ipmnist_partials,
    validate_upgd_ipmnist_v2_partials,
)

pytestmark = pytest.mark.unit


def _partial_payload(learner: str, seed: int) -> dict[str, object]:
    task_length = EXPECTED_CONFIG["task_length"]
    accuracy = [
        float(np.float32((3300 + ((seed + task) % 101)) / task_length))
        for task in range(EXPECTED_CONFIG["n_tasks"])
    ]
    return {
        "schema": UPGD_IPMNIST_PARTIAL_SCHEMA,
        "learner": learner,
        "hyperparameters": dict(EXPECTED_HYPERPARAMETERS[learner]),
        "seeds": [seed],
        "config": dict(EXPECTED_CONFIG),
        "per_task_accuracy": [accuracy],
        "per_task_loss": [[1.0 + 0.001 * task for task in range(200)]],
        "per_task_plasticity": [[0.4 + 0.0001 * task for task in range(200)]],
        "wall_clock_seconds": 1000.0 + seed,
    }


def _write_shards(tmp_path: Path, mutate=None) -> list[Path]:
    paths: list[Path] = []
    for learner in EXPECTED_HYPERPARAMETERS:
        payload = _partial_payload(learner, 0)
        if mutate is not None:
            mutate(learner, payload)
        path = tmp_path / f"{learner}_seed0.json"
        path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        paths.append(path)
    return paths


def _v2_partial_payload(learner: str, seed: int) -> dict[str, object]:
    legacy = _partial_payload(learner, seed)
    return {
        "schema": PARTIAL_SCHEMA,
        "schema_version": 2,
        "evidence_policy": dict(NONPROMOTING_POLICY),
        "learner": learner,
        "hyperparameters": legacy["hyperparameters"],
        "seed_id": seed,
        "seed_count": 1,
        "config": legacy["config"],
        "matches_selected_publication_configuration": True,
        "selected_publication_configuration_match_scope": (
            "network_task_shape_and_horizon_only"
        ),
        "deviations": [dict(deviation) for deviation in PROTOCOL_DEVIATIONS],
        "per_task_accuracy": legacy["per_task_accuracy"],
        "per_task_loss": legacy["per_task_loss"],
        "per_task_plasticity": legacy["per_task_plasticity"],
        "wall_clock_seconds": legacy["wall_clock_seconds"],
    }


def _write_v2_shards(tmp_path: Path, mutate=None) -> list[Path]:
    paths: list[Path] = []
    for learner in EXPECTED_HYPERPARAMETERS:
        payload = _v2_partial_payload(learner, 0)
        if mutate is not None:
            mutate(learner, payload)
        path = tmp_path / f"{learner}_seed0.v2.json"
        path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        paths.append(path)
    return paths


def test_genuine_shards_validate(tmp_path: Path) -> None:
    validation = validate_upgd_ipmnist_partials(
        _write_shards(tmp_path), expected_seeds=(0,)
    )
    assert validation.valid, validation.errors


def test_negative_zero_accuracy_entry_refused(tmp_path: Path) -> None:
    def mutate(learner: str, payload: dict[str, object]) -> None:
        if learner == "upgd_w":
            payload["per_task_accuracy"][0][0] = -0.0  # type: ignore[index]

    validation = validate_upgd_ipmnist_partials(
        _write_shards(tmp_path, mutate), expected_seeds=(0,)
    )
    assert not validation.valid
    assert any("finite JSON numbers" in error for error in validation.errors)


def test_negative_zero_plasticity_entry_refused(tmp_path: Path) -> None:
    def mutate(learner: str, payload: dict[str, object]) -> None:
        if learner == "adamw":
            payload["per_task_plasticity"][0][5] = -0.0  # type: ignore[index]

    validation = validate_upgd_ipmnist_partials(
        _write_shards(tmp_path, mutate), expected_seeds=(0,)
    )
    assert not validation.valid
    assert any("finite JSON numbers" in error for error in validation.errors)


def test_negative_zero_hyperparameter_refused(tmp_path: Path) -> None:
    def mutate(learner: str, payload: dict[str, object]) -> None:
        if learner == "adamw":
            payload["hyperparameters"]["beta1"] = -0.0  # type: ignore[index]

    validation = validate_upgd_ipmnist_partials(
        _write_shards(tmp_path, mutate), expected_seeds=(0,)
    )
    assert not validation.valid
    assert any("hyperparameters.beta1 must equal 0.0" in e for e in validation.errors)


def test_artifact_summary_negative_zero_refused(tmp_path: Path) -> None:
    from alberta_framework.benchmarks.upgd_ipmnist import (
        IPMNISTConfig,
        build_legacy_v1_artifact,
        merge_legacy_v1_partial_results,
    )
    from alberta_framework.evaluation.upgd_ipmnist_nonpromoting import EXPECTED_NOTE

    paths = _write_shards(tmp_path)
    results = merge_legacy_v1_partial_results(paths)
    artifact = build_legacy_v1_artifact(
        results, IPMNISTConfig(), tmp_path / "openml-cache", notes=(EXPECTED_NOTE,)
    )
    historical = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "outputs/upgd_ipmnist/results.v1.json"
        ).read_text(encoding="utf-8")
    )
    artifact["environment"] = historical["environment"]
    genuine_path = tmp_path / "results.v1.json"
    genuine_path.write_text(json.dumps(artifact, sort_keys=True), encoding="utf-8")
    genuine = validate_upgd_ipmnist_artifact(genuine_path, paths, expected_seeds=(0,))
    assert genuine.valid, genuine.errors

    artifact["learners"]["adamw"]["hyperparameters"]["beta1"] = -0.0
    forged_path = tmp_path / "results.forged.json"
    forged_path.write_text(json.dumps(artifact, sort_keys=True), encoding="utf-8")
    forged = validate_upgd_ipmnist_artifact(forged_path, paths, expected_seeds=(0,))
    assert not forged.valid
    assert any("do not recompute exactly" in error for error in forged.errors)


def test_artifact_protocol_alias_spellings_refused(tmp_path: Path) -> None:
    # Sections outside learners/comparison are compared exactly too: a
    # float spelling of the int step count, or 1 for the recorded true
    # marker, aliases the producer record under plain equality.
    from alberta_framework.benchmarks.upgd_ipmnist import (
        IPMNISTConfig,
        build_legacy_v1_artifact,
        merge_legacy_v1_partial_results,
    )
    from alberta_framework.evaluation.upgd_ipmnist_nonpromoting import EXPECTED_NOTE

    paths = _write_shards(tmp_path)
    results = merge_legacy_v1_partial_results(paths)
    artifact = build_legacy_v1_artifact(
        results, IPMNISTConfig(), tmp_path / "openml-cache", notes=(EXPECTED_NOTE,)
    )
    historical = json.loads(
        (
            Path(__file__).resolve().parents[1]
            / "outputs/upgd_ipmnist/results.v1.json"
        ).read_text(encoding="utf-8")
    )
    artifact["environment"] = historical["environment"]

    for field, alias in (("n_steps", 1_000_000.0), ("is_protocol_exact", 1)):
        forged_artifact = json.loads(json.dumps(artifact))
        forged_artifact["protocol"][field] = alias
        forged_path = tmp_path / f"results.{field}.json"
        forged_path.write_text(
            json.dumps(forged_artifact, sort_keys=True), encoding="utf-8"
        )
        forged = validate_upgd_ipmnist_artifact(
            forged_path, paths, expected_seeds=(0,)
        )
        assert not forged.valid, field
        assert any("protocol payload" in error for error in forged.errors), field


def test_v2_negative_zero_accuracy_refused(tmp_path: Path) -> None:
    genuine = validate_upgd_ipmnist_v2_partials(_write_v2_shards(tmp_path))
    assert genuine.valid, genuine.errors

    def mutate(learner: str, payload: dict[str, object]) -> None:
        if learner == "upgd_w":
            payload["per_task_accuracy"][0][0] = -0.0  # type: ignore[index]

    forged = validate_upgd_ipmnist_v2_partials(_write_v2_shards(tmp_path, mutate))
    assert not forged.valid
    assert any("outside the allowed range" in error for error in forged.errors)


def test_v2_negative_zero_hyperparameter_refused(tmp_path: Path) -> None:
    def mutate(learner: str, payload: dict[str, object]) -> None:
        if learner == "adamw":
            payload["hyperparameters"]["weight_decay"] = -0.0  # type: ignore[index]

    forged = validate_upgd_ipmnist_v2_partials(_write_v2_shards(tmp_path, mutate))
    assert not forged.valid
    assert any("finite named numbers" in error for error in forged.errors)
