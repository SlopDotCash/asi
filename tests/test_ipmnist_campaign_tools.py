"""Contracts for maintained campaign tools that supersede output-local scripts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pytest

import alberta_framework.benchmarks.ipmnist_campaign_tools as campaign_tools_module
from alberta_framework.benchmarks.ipmnist_campaign_tools import (
    CONFIRM_ALIGNMENT_ATOL,
    across_seed_spread,
    build_ceiling_summary,
    build_frontier,
    seed_means,
    validate_confirm_alignment,
)
from alberta_framework.benchmarks.ipmnist_ceiling import (
    _atomic_publish,
    _publish_run,
    run_arm_per_step,
    run_batch_reference,
)
from alberta_framework.benchmarks.rule_discovery_summary import (
    CHAMPION,
    SCREEN_ARMS,
    build_legacy_rule_discovery_summary,
    build_rule_discovery_summary,
)
from alberta_framework.benchmarks.upgd_ipmnist import IPMNISTConfig

pytestmark = pytest.mark.unit
_REPO_ROOT = Path(__file__).resolve().parents[1]


class _HostileSeed(int):
    def __index__(self) -> int:  # pragma: no cover
        raise AssertionError("seed conversion hook executed")

    def __repr__(self) -> str:  # pragma: no cover
        raise AssertionError("seed representation hook executed")


class _StringSubclass(str):
    pass


def _shard(
    path: Path,
    *,
    seed: int,
    accuracy: float,
    n_tasks: int = 2,
    noise_mode: str | None = "step",
    noise_pool_steps: int | None = None,
    schema: str = "alberta.ipmnist_screening.shard.v1",
    base_learner: str | None = None,
    hyperparameters: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": schema,
        "seed": seed,
        "config": {
            "hidden1": 300,
            "hidden2": 150,
            "input_dim": 784,
            "n_classes": 10,
            "n_tasks": n_tasks,
            "task_length": 5000,
        },
        "per_task_accuracy": [accuracy] * n_tasks,
    }
    if noise_mode is not None:
        payload["noise_mode"] = noise_mode
    if noise_pool_steps is not None:
        payload["noise_pool_steps"] = noise_pool_steps
    if base_learner is not None:
        payload["base_learner"] = base_learner
    if hyperparameters is not None:
        payload["hyperparameters"] = hyperparameters
    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )


def _rule_shard_payload(
    name: str,
    *,
    seed: int,
    accuracy: float,
    n_tasks: int = 60,
) -> dict[str, Any]:
    source_dir = "confirm_full" if n_tasks == 200 else "shards"
    source = (
        _REPO_ROOT
        / "outputs"
        / "ipmnist_screening"
        / source_dir
        / f"{name}_seed0.json"
    )
    payload = json.loads(source.read_text(encoding="utf-8"))
    payload["seed"] = seed
    payload["config"]["n_tasks"] = n_tasks
    payload["per_task_accuracy"] = [accuracy] * n_tasks
    payload["per_task_loss"] = [0.5] * n_tasks
    payload["per_task_plasticity"] = [0.5] * n_tasks
    return payload


def _rule_shard(
    path: Path,
    *,
    name: str,
    seed: int,
    accuracy: float,
    n_tasks: int = 60,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            _rule_shard_payload(
                name,
                seed=seed,
                accuracy=accuracy,
                n_tasks=n_tasks,
            )
        ),
        encoding="utf-8",
    )


def _ceiling_run(
    root: Path,
    *,
    prefix: str,
    seed: int,
    mean_accuracy: float,
    tasks: int = 1,
) -> None:
    tag = prefix
    family, spec_name = prefix.split("_", 1)
    permutation_mode = {"stationary": "identity", "carried": "same", "full": "protocol"}[
        family
    ]
    correct = int(round(mean_accuracy * 5000))
    row = np.concatenate(
        (np.ones(correct, dtype=np.uint8), np.zeros(5000 - correct, dtype=np.uint8))
    )
    per_step = np.tile(row, (tasks, 1))
    per_task = per_step.astype(np.float64).mean(axis=1).tolist()
    (root / f"{prefix}_seed{seed}.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "tag": tag,
                "spec_name": spec_name,
                "perm_mode": permutation_mode,
                "n_tasks": tasks,
                "task_length": 5000,
                "mean_accuracy": float(np.mean(per_task)),
                "per_task_accuracy": per_task,
            }
        ),
        encoding="utf-8",
    )
    np.save(
        root / f"{tag}_seed{seed}_per_step.npy",
        per_step,
        allow_pickle=False,
    )


@pytest.mark.parametrize(
    "seed",
    [True, False, _HostileSeed(1), -1, 2**32],
    ids=("true", "false", "hostile-int", "negative", "above-uint32"),
)
def test_ceiling_runner_rejects_noncanonical_seed_before_work(seed: object) -> None:
    with pytest.raises(ValueError, match="built-in integer.*uint32"):
        run_arm_per_step("unused", seed, 1, "identity")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "seed",
    [True, False, _HostileSeed(1), -1, 2**32],
    ids=("true", "false", "hostile-int", "negative", "above-uint32"),
)
def test_batch_reference_rejects_noncanonical_seed_before_publication(
    tmp_path: Path, seed: object
) -> None:
    output_dir = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="built-in integer.*uint32"):
        run_batch_reference(output_dir, seed=seed)  # type: ignore[arg-type]
    assert not output_dir.exists()


@pytest.mark.parametrize(
    ("epochs", "batch_size"),
    [
        (True, 128),
        (0, 128),
        (31, 128),
        (1, True),
        (1, 31),
        (1, 60_001),
        (30, 32),
    ],
)
def test_batch_reference_preflights_exact_bounded_work_before_io(
    tmp_path: Path, epochs: object, batch_size: object
) -> None:
    output_dir = tmp_path / "must-not-exist"
    with pytest.raises(ValueError):
        run_batch_reference(
            output_dir,
            seed=0,
            epochs=epochs,  # type: ignore[arg-type]
            batch_size=batch_size,  # type: ignore[arg-type]
        )
    assert not output_dir.exists()


@pytest.mark.parametrize(
    ("base", "arms", "threshold", "created_unix"),
    [
        ("../base", ("candidate",), 0.0, 0.0),
        ("base", (), 0.0, 0.0),
        ("base", ("candidate", "candidate"), 0.0, 0.0),
        ("base", ("base",), 0.0, 0.0),
        ("base", (_StringSubclass("candidate"),), 0.0, 0.0),
        ("base", ("../candidate",), 0.0, 0.0),
        ("base", ("candidate",), True, 0.0),
        ("base", ("candidate",), float("nan"), 0.0),
        ("base", ("candidate",), 0.0, -1.0),
        ("base", ("candidate",), 0.0, float("inf")),
    ],
)
def test_frontier_rejects_hostile_identifiers_and_nonfinite_controls(
    tmp_path: Path,
    base: object,
    arms: object,
    threshold: object,
    created_unix: object,
) -> None:
    with pytest.raises(ValueError):
        build_frontier(
            tmp_path / "screen",
            tmp_path / "confirm",
            base=base,  # type: ignore[arg-type]
            arms=arms,  # type: ignore[arg-type]
            threshold=threshold,  # type: ignore[arg-type]
            created_unix=created_unix,  # type: ignore[arg-type]
        )


def test_frontier_requires_distinct_resolved_directories(tmp_path: Path) -> None:
    directory = tmp_path / "campaign"
    with pytest.raises(ValueError, match="distinct paths"):
        build_frontier(directory, directory, base="base", arms=("candidate",))


def test_frontier_seed_filename_must_bind_payload_seed(tmp_path: Path) -> None:
    screen = tmp_path / "screen"
    confirm = tmp_path / "confirm"
    _shard(screen / "base_seed0.json", seed=1, accuracy=0.8)
    with pytest.raises(ValueError, match="filename disagrees"):
        build_frontier(screen, confirm, base="base", arms=("candidate",))


def test_seed_means_rejects_payload_arm_substitution(tmp_path: Path) -> None:
    source = (
        _REPO_ROOT
        / "outputs"
        / "ipmnist_screening"
        / "replication_r1"
        / "shards"
        / "sigma0_shiftnorm_d099_seed0.json"
    )
    (tmp_path / "disc_r1_seed0.json").write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="config_name.*expected arm.*disc_r1"):
        seed_means(tmp_path, "disc_r1")


def test_seed_means_rejects_mixed_base_learner_across_seeds(tmp_path: Path) -> None:
    # Failing-test-first for the campaign-tools gap: merge_shards rejects
    # base_learner drift within one arm, but seed_means did not, so two
    # different mechanisms could be averaged under one arm name.
    _shard(
        tmp_path / "candidate_seed0.json",
        seed=0,
        accuracy=0.9,
        base_learner="adamw",
        hyperparameters={"lr": 0.01},
    )
    _shard(
        tmp_path / "candidate_seed1.json",
        seed=1,
        accuracy=0.9,
        base_learner="upgd_w",
        hyperparameters={"lr": 0.99},
    )
    with pytest.raises(ValueError, match="inconsistent base_learner"):
        seed_means(tmp_path, "candidate")


def test_seed_means_rejects_mixed_hyperparameters_across_seeds(tmp_path: Path) -> None:
    _shard(
        tmp_path / "candidate_seed0.json",
        seed=0,
        accuracy=0.9,
        base_learner="adamw",
        hyperparameters={"lr": 0.01},
    )
    _shard(
        tmp_path / "candidate_seed1.json",
        seed=1,
        accuracy=0.9,
        base_learner="adamw",
        hyperparameters={"lr": 0.99},
    )
    with pytest.raises(ValueError, match="inconsistent base_learner"):
        seed_means(tmp_path, "candidate")


def test_seed_means_accepts_consistent_learner_across_seeds(tmp_path: Path) -> None:
    _shard(
        tmp_path / "candidate_seed0.json",
        seed=0,
        accuracy=0.9,
        base_learner="adamw",
        hyperparameters={"lr": 0.01},
    )
    _shard(
        tmp_path / "candidate_seed1.json",
        seed=1,
        accuracy=0.9,
        base_learner="adamw",
        hyperparameters={"lr": 0.01},
    )
    assert seed_means(tmp_path, "candidate") == {0: 0.9, 1: 0.9}


def test_campaign_cli_uses_strict_json_serialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        campaign_tools_module,
        "build_frontier",
        lambda *args, **kwargs: {"nonfinite": float("nan")},
    )
    with pytest.raises(ValueError, match="Out of range float values"):
        campaign_tools_module.main(
            [
                "frontier",
                "--screen-dir",
                str(tmp_path / "screen"),
                "--confirm-dir",
                str(tmp_path / "confirm"),
            ]
        )


def test_across_seed_spread_uses_sample_estimator() -> None:
    values = [0.7814, 0.7842, 0.7870]
    assert across_seed_spread(values) == pytest.approx(np.std(values, ddof=1))
    assert across_seed_spread(values) > float(np.std(values))
    assert across_seed_spread([]) == 0.0
    assert across_seed_spread([0.5]) == 0.0


@pytest.mark.parametrize(
    "values",
    [
        [float("nan")],
        [float("inf")],
        [float("nan"), 0.5],
        [float("inf"), 0.5],
        [float("-inf"), 0.5],
        np.asarray([0.5, np.nan, 0.75]),
    ],
)
def test_across_seed_spread_rejects_non_finite_observations(values: Any) -> None:
    with pytest.raises(ValueError, match="values must be finite"):
        across_seed_spread(values)


def test_across_seed_spread_rejects_an_unrepresentable_spread() -> None:
    with pytest.raises(ValueError, match="spread must be finite"):
        across_seed_spread([1e308, -1e308])


def test_frontier_rejects_duplicate_json_object_keys(tmp_path: Path) -> None:
    """Plain json.loads kept the last per_task_accuracy and scored a poisoned shard."""
    screen = tmp_path / "screen"
    confirm = tmp_path / "confirm"
    screen.mkdir(parents=True)
    confirm.mkdir(parents=True)
    (screen / "base_seed0.json").write_text(
        '{"seed":0,"per_task_accuracy":[0.1,0.1],"per_task_accuracy":[0.9,0.9]}',
        encoding="utf-8",
    )
    _shard(screen / "candidate_seed0.json", seed=0, accuracy=0.81)
    _shard(confirm / "base_seed0.json", seed=0, accuracy=0.80)
    _shard(confirm / "candidate_seed0.json", seed=0, accuracy=0.82)
    with pytest.raises(ValueError, match="duplicate"):
        build_frontier(screen, confirm, base="base", arms=["candidate"], created_unix=0.0)


@pytest.mark.parametrize("accuracy", [True, "1.0"], ids=("bool", "numeric-string"))
def test_frontier_rejects_non_numeric_accuracy_aliases(
    tmp_path: Path, accuracy: object
) -> None:
    screen = tmp_path / "screen"
    confirm = tmp_path / "confirm"
    for seed in (0, 1):
        _shard(screen / f"base_seed{seed}.json", seed=seed, accuracy=0.0)
        candidate = screen / f"candidate_seed{seed}.json"
        _shard(candidate, seed=seed, accuracy=0.0)
        payload = json.loads(candidate.read_text(encoding="utf-8"))
        payload["per_task_accuracy"] = [accuracy] * 2
        candidate.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="per_task_accuracy must contain JSON numbers"):
        build_frontier(
            screen,
            confirm,
            base="base",
            arms=["candidate"],
            threshold=0.5,
            created_unix=0.0,
        )


def test_ceiling_npz_metadata_rejects_duplicate_json_object_keys(tmp_path: Path) -> None:
    ceiling = tmp_path / "ceiling"
    ceiling.mkdir()
    valid_payload: dict[str, object] = {
        "schema": "asi.ipmnist_ceiling.run.v2",
        "evidence_class": "development_screening_diagnostic",
        "development_only": True,
        "scientific_promotion_allowed": False,
        "tag": "stationary_sigma0_ndecay099",
        "spec_name": "sigma0_ndecay099",
        "seed": 0,
        "perm_mode": "identity",
        "n_tasks": 1,
        "task_length": 5000,
        "per_task_accuracy": [1.0],
        "mean_accuracy": 1.0,
        "wall_clock_seconds": 1.0,
        "provenance": {"schema": "asi.ipmnist.ceiling_run_provenance.v1"},
    }
    hostile_metadata = json.dumps(valid_payload).replace(
        "{", '{"evidence_class":"bogus",', 1
    )
    np.savez_compressed(
        ceiling / "stationary_sigma0_ndecay099_seed0.npz",
        metadata=np.asarray(hostile_metadata),
        per_step=np.ones((1, 5000), dtype=np.uint8),
    )
    with pytest.raises(ValueError, match="duplicate"):
        build_ceiling_summary(ceiling, tmp_path / "confirm")


@pytest.mark.parametrize("accuracy", [True, "1.0"], ids=("bool", "numeric-string"))
def test_ceiling_analyzer_rejects_non_numeric_accuracy_aliases(
    tmp_path: Path, accuracy: object
) -> None:
    ceiling = tmp_path / "ceiling"
    ceiling.mkdir()
    payload = {
        "schema": "asi.ipmnist_ceiling.run.v2",
        "evidence_class": "development_screening_diagnostic",
        "development_only": True,
        "scientific_promotion_allowed": False,
        "tag": "stationary_sigma0_ndecay099",
        "spec_name": "sigma0_ndecay099",
        "seed": 0,
        "perm_mode": "identity",
        "n_tasks": 1,
        "task_length": 5000,
        "per_task_accuracy": [accuracy],
        "mean_accuracy": 1.0,
        "wall_clock_seconds": 1.0,
        "provenance": {"schema": "asi.ipmnist.ceiling_run_provenance.v1"},
    }
    np.savez_compressed(
        ceiling / "stationary_sigma0_ndecay099_seed0.npz",
        metadata=np.asarray(json.dumps(payload)),
        per_step=np.ones((1, 5000), dtype=np.uint8),
    )

    with pytest.raises(ValueError, match="per_task_accuracy must be a finite numeric vector"):
        build_ceiling_summary(ceiling, tmp_path / "confirm")


def test_frontier_requires_and_uses_exact_paired_seed_sets(tmp_path: Path) -> None:
    screen = tmp_path / "screen"
    confirm = tmp_path / "confirm"
    for seed in (0, 1):
        _shard(screen / f"base_seed{seed}.json", seed=seed, accuracy=0.80)
        _shard(screen / f"candidate_seed{seed}.json", seed=seed, accuracy=0.81)
        _shard(confirm / f"base_seed{seed}.json", seed=seed, accuracy=0.80)
        _shard(confirm / f"candidate_seed{seed}.json", seed=seed, accuracy=0.82)
    frontier = build_frontier(
        screen,
        confirm,
        base="base",
        arms=["candidate"],
        created_unix=0.0,
    )
    row = frontier["results"][0]

    assert row["n_confirm_seeds"] == 2
    assert row["confirm_mean"] == pytest.approx(0.82)
    assert row["confirm_paired_delta_vs_base"] == pytest.approx(0.02)

    assert frontier["schema"] == "asi.ipmnist.frontier.v2"
    assert len(frontier["provenance"]["inputs"]) == 8
    assert len(frontier["provenance"]["sources"]["campaign_tools"]["sha256"]) == 64
    assert "ipmnist_provenance" in frontier["provenance"]["sources"]
    assert {
        item["path"] for item in frontier["provenance"]["environment_specifications"]
    } == {"pyproject.toml", "uv.lock"}


@pytest.mark.parametrize(
    "candidate_protocol",
    ({"n_tasks": 1}, {"noise_mode": "pool", "noise_pool_steps": 64}),
    ids=("config", "noise-mode"),
)
@pytest.mark.parametrize("phase", ("screen", "confirm"))
def test_frontier_rejects_mixed_phase_protocols(
    tmp_path: Path,
    candidate_protocol: dict[str, object],
    phase: str,
) -> None:
    screen = tmp_path / "screen"
    confirm = tmp_path / "confirm"
    for seed in (0, 1):
        _shard(screen / f"base_seed{seed}.json", seed=seed, accuracy=0.80)
        _shard(screen / f"candidate_seed{seed}.json", seed=seed, accuracy=0.81)
    target = screen if phase == "screen" else confirm
    for seed in (0, 1):
        _shard(target / f"base_seed{seed}.json", seed=seed, accuracy=0.80)
        _shard(
            target / f"candidate_seed{seed}.json",
            seed=seed,
            accuracy=1.0,
            **candidate_protocol,  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match=rf"{phase} protocol signatures differ"):
        build_frontier(
            screen,
            confirm,
            base="base",
            arms=["candidate"],
            threshold=0.1,
        )


def test_frontier_rejects_curve_length_that_disagrees_with_config(tmp_path: Path) -> None:
    screen = tmp_path / "screen"
    confirm = tmp_path / "confirm"
    _shard(screen / "base_seed0.json", seed=0, accuracy=0.80)
    path = screen / "base_seed0.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["config"]["n_tasks"] = 3
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="length disagrees with config n_tasks"):
        build_frontier(screen, confirm, base="base", arms=["candidate"])


def test_frontier_rejects_mixed_pool_sizes(tmp_path: Path) -> None:
    screen = tmp_path / "screen"
    confirm = tmp_path / "confirm"
    for seed in (0, 1):
        _shard(
            screen / f"base_seed{seed}.json",
            seed=seed,
            accuracy=0.80,
            noise_mode="pool",
            noise_pool_steps=64,
        )
        _shard(
            screen / f"candidate_seed{seed}.json",
            seed=seed,
            accuracy=1.0,
            noise_mode="pool",
            noise_pool_steps=128,
        )

    with pytest.raises(ValueError, match="screen protocol signatures differ"):
        build_frontier(screen, confirm, base="base", arms=["candidate"])


def test_frontier_rejects_pool_size_drift_within_one_arm(tmp_path: Path) -> None:
    screen = tmp_path / "screen"
    confirm = tmp_path / "confirm"
    for seed, pool_steps in ((0, 64), (1, 128)):
        _shard(
            screen / f"base_seed{seed}.json",
            seed=seed,
            accuracy=0.80,
            noise_mode="pool",
            noise_pool_steps=pool_steps,
        )

    with pytest.raises(ValueError, match="base shards span multiple protocol signatures"):
        build_frontier(screen, confirm, base="base", arms=["candidate"])


def test_frontier_treats_legacy_missing_noise_mode_as_step(tmp_path: Path) -> None:
    screen = tmp_path / "screen"
    confirm = tmp_path / "confirm"
    _shard(screen / "base_seed0.json", seed=0, accuracy=0.80, noise_mode=None)
    _shard(screen / "candidate_seed0.json", seed=0, accuracy=0.81)

    frontier = build_frontier(screen, confirm, base="base", arms=["candidate"])

    assert frontier["results"][0]["screen_paired_delta_vs_base"] == pytest.approx(0.01)


def test_frontier_keeps_screen_and_confirm_protocols_independent(tmp_path: Path) -> None:
    screen = tmp_path / "screen"
    confirm = tmp_path / "confirm"
    for seed in (0, 1):
        _shard(screen / f"base_seed{seed}.json", seed=seed, accuracy=0.80, n_tasks=2)
        _shard(screen / f"candidate_seed{seed}.json", seed=seed, accuracy=0.81, n_tasks=2)
        _shard(confirm / f"base_seed{seed}.json", seed=seed, accuracy=0.82, n_tasks=3)
        _shard(
            confirm / f"candidate_seed{seed}.json",
            seed=seed,
            accuracy=0.83,
            n_tasks=3,
        )

    frontier = build_frontier(screen, confirm, base="base", arms=["candidate"])

    assert frontier["results"][0]["n_confirm_seeds"] == 2


def test_frontier_requires_every_paired_seed_to_improve(tmp_path: Path) -> None:
    screen = tmp_path / "screen"
    confirm = tmp_path / "confirm"
    for seed, accuracy in enumerate((0.79, 0.81, 0.81)):
        _shard(screen / f"base_seed{seed}.json", seed=seed, accuracy=0.80)
        _shard(screen / f"candidate_seed{seed}.json", seed=seed, accuracy=accuracy)

    frontier = build_frontier(
        screen,
        confirm,
        base="base",
        arms=["candidate"],
        threshold=0.002,
        created_unix=0.0,
    )
    row = frontier["results"][0]

    assert row["screen_per_seed_delta"] == pytest.approx([-0.01, 0.01, 0.01])
    assert row["screen_paired_delta_vs_base"] > 0.002
    assert row["confirmation_candidate"] is False


def test_frontier_rejects_mismatched_confirm_seed_sets(tmp_path: Path) -> None:
    screen = tmp_path / "screen"
    confirm = tmp_path / "confirm"
    _shard(screen / "base_seed0.json", seed=0, accuracy=0.80)
    _shard(screen / "candidate_seed0.json", seed=0, accuracy=0.81)
    _shard(confirm / "base_seed0.json", seed=0, accuracy=0.80)
    _shard(confirm / "candidate_seed7.json", seed=7, accuracy=0.99)

    with pytest.raises(ValueError, match="confirm seed sets differ"):
        build_frontier(
            screen,
            confirm,
            base="base",
            arms=["candidate"],
            created_unix=0.0,
        )


def test_frontier_rejects_empty_or_no_overlap_screen_seed_sets(tmp_path: Path) -> None:
    screen = tmp_path / "screen"
    confirm = tmp_path / "confirm"
    _shard(screen / "base_seed0.json", seed=0, accuracy=0.80)
    _shard(screen / "candidate_seed7.json", seed=7, accuracy=0.81)

    with pytest.raises(ValueError, match="screen seed sets differ"):
        build_frontier(screen, confirm, base="base", arms=["candidate"])

    with pytest.raises(ValueError, match="has no seeds"):
        build_frontier(tmp_path / "empty", confirm, base="base", arms=["candidate"])


def test_current_frontier_legacy_numeric_payload_reconstructs() -> None:
    campaign = _REPO_ROOT / "outputs" / "ipmnist_screening"
    expected = json.loads((campaign / "frontier_results.json").read_text())
    actual = build_frontier(
        campaign / "shards",
        campaign / "confirm_full",
        created_unix=float(expected["created_unix"]),
    )
    actual.pop("schema")
    actual.pop("provenance")

    assert actual == expected


def test_ceiling_summary_records_sample_spread_from_explicit_paths(tmp_path: Path) -> None:
    ceiling = tmp_path / "ceiling"
    confirm = tmp_path / "confirm"
    ceiling.mkdir()
    confirm.mkdir()
    for seed, accuracy in enumerate((0.78, 0.82)):
        _ceiling_run(
            ceiling,
            prefix="stationary_sigma0_ndecay099",
            seed=seed,
            mean_accuracy=accuracy,
        )

    summary = build_ceiling_summary(ceiling, confirm)
    result = summary["stationary_sigma0_ndecay099"]

    assert result["sample_standard_deviation"] == pytest.approx(
        np.std([0.78, 0.82], ddof=1)
    )
    assert summary["schema"] == "asi.ipmnist.ceiling_summary.v2"
    assert len(summary["provenance"]["inputs"]) == 4
    assert summary["provenance"]["runtime"]["dependencies"]["numpy"] is not None


def test_current_stored_ceiling_reconstructs_with_rounded_confirmation() -> None:
    campaign = _REPO_ROOT / "outputs" / "ipmnist_screening"

    summary = build_ceiling_summary(campaign / "ceiling", campaign / "confirm_full")
    alignment = summary["error_budget"]["confirm_alignment"]

    assert alignment["relative_tolerance"] == 0.0
    assert alignment["absolute_tolerance"] == CONFIRM_ALIGNMENT_ATOL
    assert alignment["max_abs_delta"] == pytest.approx(6.000000007944095e-08)


def test_ceiling_confirm_alignment_rejects_delta_above_frozen_tolerance(
    tmp_path: Path,
) -> None:
    confirm = tmp_path / "confirm"
    _shard(confirm / "sigma0_ndecay099_seed0.json", seed=0, accuracy=0.8)
    run = {"seed": 0, "per_task_accuracy": [0.8, 0.8 + 2 * CONFIRM_ALIGNMENT_ATOL]}

    with pytest.raises(ValueError, match="exceeds atol"):
        validate_confirm_alignment([run], confirm)


def test_ceiling_publication_refuses_to_replace_existing_bytes(tmp_path: Path) -> None:
    per_step = np.ones((1, 5000), dtype=np.uint8)
    per_task = np.asarray([1.0], dtype=np.float64)
    artifact_path = _publish_run(
        tmp_path,
        tag="stationary_sigma0_ndecay099",
        spec_name="sigma0_ndecay099",
        seed=0,
        permutation_mode="identity",
        n_tasks=1,
        per_step=per_step,
        per_task=per_task,
        wall_seconds=1.0,
        provenance={"schema": "asi.ipmnist.ceiling_run_provenance.v1"},
    )
    before = artifact_path.read_bytes()
    with np.load(artifact_path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
        assert np.array_equal(archive["per_step"], per_step)
    assert metadata["schema"] == "asi.ipmnist_ceiling.run.v2"
    assert metadata["provenance"]["schema"] == (
        "asi.ipmnist.ceiling_run_provenance.v1"
    )
    reconstructed = build_ceiling_summary(tmp_path, tmp_path / "confirm")
    assert reconstructed["stationary_sigma0_ndecay099"]["avg_online_mean"] == 1.0

    with pytest.raises(FileExistsError, match="refusing to replace"):
        _publish_run(
            tmp_path,
            tag="stationary_sigma0_ndecay099",
            spec_name="sigma0_ndecay099",
            seed=0,
            permutation_mode="identity",
            n_tasks=1,
            per_step=per_step,
            per_task=per_task,
            wall_seconds=1.0,
            provenance={"schema": "asi.ipmnist.ceiling_run_provenance.v1"},
        )

    assert artifact_path.read_bytes() == before


@pytest.mark.parametrize(
    "override",
    [
        {"tag": "../escape"},
        {"tag": _StringSubclass("stationary_sigma0_ndecay099")},
        {"spec_name": "other"},
        {"permutation_mode": "protocol"},
        {"n_tasks": 2},
        {"wall_seconds": float("nan")},
        {"provenance": {"schema": "wrong"}},
    ],
)
def test_ceiling_publisher_rejects_hostile_identity_and_scalar_contracts(
    tmp_path: Path, override: dict[str, object]
) -> None:
    arguments: dict[str, object] = {
        "tag": "stationary_sigma0_ndecay099",
        "spec_name": "sigma0_ndecay099",
        "seed": 0,
        "permutation_mode": "identity",
        "n_tasks": 1,
        "per_step": np.ones((1, 5000), dtype=np.uint8),
        "per_task": np.ones(1, dtype=np.float64),
        "wall_seconds": 1.0,
        "provenance": {"schema": "asi.ipmnist.ceiling_run_provenance.v1"},
    }
    arguments.update(override)
    with pytest.raises(ValueError):
        _publish_run(tmp_path / "out", **arguments)  # type: ignore[arg-type]
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("per_step", "per_task"),
    [
        (np.ones((1, 5000), dtype=np.float32), np.ones(1, dtype=np.float64)),
        (np.full((1, 5000), 2, dtype=np.uint8), np.ones(1, dtype=np.float64)),
        (np.ones((1, 4999), dtype=np.uint8), np.ones(1, dtype=np.float64)),
        (np.ones((1, 5000), dtype=np.uint8), np.asarray([np.nan])),
        (np.ones((1, 5000), dtype=np.uint8), np.asarray([0.5])),
    ],
)
def test_ceiling_publisher_rejects_invalid_accuracy_arrays(
    tmp_path: Path, per_step: np.ndarray, per_task: np.ndarray
) -> None:
    with pytest.raises(ValueError):
        _publish_run(
            tmp_path / "out",
            tag="stationary_sigma0_ndecay099",
            spec_name="sigma0_ndecay099",
            seed=0,
            permutation_mode="identity",
            n_tasks=1,
            per_step=per_step,
            per_task=per_task,
            wall_seconds=1.0,
            provenance={"schema": "asi.ipmnist.ceiling_run_provenance.v1"},
        )
    assert not (tmp_path / "out").exists()


def _write_legacy_ceiling_run(
    root: Path,
    *,
    filename: str,
    seed: int = 0,
    task_length: int = 5000,
    n_tasks: int = 1,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    tag = "stationary_sigma0_ndecay099"
    payload = {
        "tag": tag,
        "spec_name": "sigma0_ndecay099",
        "seed": seed,
        "perm_mode": "identity",
        "n_tasks": n_tasks,
        "task_length": task_length,
        "per_task_accuracy": [1.0] * n_tasks,
        "mean_accuracy": 1.0,
    }
    (root / filename).write_text(json.dumps(payload), encoding="utf-8")
    np.save(
        root / f"{tag}_seed{seed}_per_step.npy",
        np.ones((n_tasks, task_length), dtype=np.uint8),
        allow_pickle=False,
    )


def test_ceiling_analyzer_rejects_short_task_dimension(tmp_path: Path) -> None:
    ceiling = tmp_path / "ceiling"
    _write_legacy_ceiling_run(
        ceiling,
        filename="stationary_sigma0_ndecay099_seed0.json",
        task_length=1,
    )
    with pytest.raises(ValueError, match="task_length must equal 5000"):
        build_ceiling_summary(ceiling, tmp_path / "confirm")


def test_ceiling_analyzer_rejects_duplicate_legacy_seed(tmp_path: Path) -> None:
    ceiling = tmp_path / "ceiling"
    _write_legacy_ceiling_run(
        ceiling, filename="stationary_sigma0_ndecay099_seed0.json"
    )
    _write_legacy_ceiling_run(
        ceiling, filename="stationary_sigma0_ndecay099_seed0_duplicate.json"
    )
    with pytest.raises(ValueError, match="duplicate ceiling seed"):
        build_ceiling_summary(ceiling, tmp_path / "confirm")


@pytest.mark.parametrize(
    "override",
    [
        {"development_only": False},
        {"scientific_promotion_allowed": True},
        {"evidence_class": "scientific_evidence"},
        {"wall_clock_seconds": float("nan")},
        {"provenance": {"schema": "wrong"}},
    ],
)
def test_ceiling_analyzer_rejects_tampered_maintained_metadata(
    tmp_path: Path, override: dict[str, object]
) -> None:
    ceiling = tmp_path / "ceiling"
    ceiling.mkdir()
    payload: dict[str, object] = {
        "schema": "asi.ipmnist_ceiling.run.v2",
        "evidence_class": "development_screening_diagnostic",
        "development_only": True,
        "scientific_promotion_allowed": False,
        "tag": "stationary_sigma0_ndecay099",
        "spec_name": "sigma0_ndecay099",
        "seed": 0,
        "perm_mode": "identity",
        "n_tasks": 1,
        "task_length": 5000,
        "per_task_accuracy": [1.0],
        "mean_accuracy": 1.0,
        "wall_clock_seconds": 1.0,
        "provenance": {"schema": "asi.ipmnist.ceiling_run_provenance.v1"},
    }
    payload.update(override)
    np.savez_compressed(
        ceiling / "stationary_sigma0_ndecay099_seed0.npz",
        metadata=np.asarray(json.dumps(payload)),
        per_step=np.ones((1, 5000), dtype=np.uint8),
    )
    with pytest.raises(ValueError):
        build_ceiling_summary(ceiling, tmp_path / "confirm")


def test_confirm_alignment_requires_matching_canonical_reference_seed(
    tmp_path: Path,
) -> None:
    confirm = tmp_path / "confirm"
    _shard(confirm / "sigma0_ndecay099_seed0.json", seed=1, accuracy=0.8)
    with pytest.raises(ValueError, match="does not match ceiling seed"):
        validate_confirm_alignment(
            [{"seed": 0, "per_task_accuracy": [0.8, 0.8]}], confirm
        )


@pytest.mark.parametrize(
    "payload",
    [
        {"seed": 1, "test_accuracy_best": 0.9},
        {"seed": -1, "test_accuracy_best": 0.9},
        {"seed": 0, "test_accuracy_best": float("nan")},
        {"seed": 0, "test_accuracy_best": 1.1},
    ],
)
def test_ceiling_analyzer_rejects_invalid_batch_summary(
    tmp_path: Path, payload: dict[str, object]
) -> None:
    ceiling = tmp_path / "ceiling"
    ceiling.mkdir()
    (ceiling / "batch_reference_seed0.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    with pytest.raises(ValueError):
        build_ceiling_summary(ceiling, tmp_path / "confirm")


def _batch_reference_payload(*, maintained: bool = False) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema": "alberta.ipmnist_ceiling.batch_reference.v1",
        "evidence_class": "development_screening_diagnostic",
        "development_only": True,
        "seed": 0,
        "epochs": 3,
        "batch_size": 128,
        "optimizer": "adam(1e-3)",
        "architecture": "784-300-150-10 ReLU (protocol init)",
        "test_accuracy_final": 0.97,
        "test_accuracy_best": 0.98,
        "train_accuracy_20k": 0.99,
        "test_curve": [0.90, 0.98, 0.97],
        "wall_clock_seconds": 42.0,
    }
    if maintained:
        payload["schema"] = "asi.ipmnist_ceiling.batch_reference.v2"
        payload["scientific_promotion_allowed"] = False
        payload["provenance"] = {
            "schema": "asi.ipmnist.ceiling_batch_provenance.v1",
            "runtime": {"python": "3.12"},
            "sources": {"ceiling_runner": {"sha256": "0" * 64}},
            "environment_specifications": {"pyproject.toml": {"sha256": "0" * 64}},
            "dataset": {
                "name": "mnist_784",
                "version": 1,
                "observations": {"sha256": "0" * 64},
                "labels": {"sha256": "0" * 64},
                "split": {"train_rows": 60_000, "test_rows": 10_000},
            },
            "schedule": {
                "kind": "numpy.default_rng epoch permutation",
                "seed": 0,
                "epochs": 3,
                "batch_size": 128,
                "epoch_order_sha256": "0" * 64,
            },
            "inputs": {
                "config": IPMNISTConfig(n_tasks=1).to_config(),
                "optimizer": "adam(1e-3)",
            },
        }
    return payload


@pytest.mark.parametrize("maintained", [False, True])
def test_ceiling_analyzer_accepts_bound_batch_reference(
    tmp_path: Path, maintained: bool
) -> None:
    ceiling = tmp_path / "ceiling"
    ceiling.mkdir()
    (ceiling / "batch_reference_seed0.json").write_text(
        json.dumps(_batch_reference_payload(maintained=maintained)),
        encoding="utf-8",
    )
    report = build_ceiling_summary(ceiling, tmp_path / "confirm")
    assert report["batch_reference"]["per_seed"] == [0.98]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda run: run.update(test_accuracy_best=0.99),
        lambda run: run.update(test_accuracy_final=0.98),
        lambda run: run.update(test_curve=[0.90, 0.98]),
        lambda run: run.update(test_curve=[0.90, True, 0.97]),
        lambda run: run.update(epochs=30),
        lambda run: run.update(
            batch_size=32, epochs=30, test_curve=[0.98] + [0.97] * 29
        ),
        lambda run: run.update(optimizer="sgd"),
        lambda run: run.update(architecture="other"),
        lambda run: run.update(evidence_class="scientific_evidence"),
        lambda run: run.update(extra=1),
        lambda run: run.pop("test_curve"),
        lambda run: run.update(train_accuracy_20k=1.1),
        lambda run: run.update(wall_clock_seconds=-1.0),
    ],
)
def test_ceiling_analyzer_rejects_unbound_batch_reference(
    tmp_path: Path, mutate: Any
) -> None:
    ceiling = tmp_path / "ceiling"
    ceiling.mkdir()
    payload = _batch_reference_payload()
    mutate(payload)
    (ceiling / "batch_reference_seed0.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    with pytest.raises(ValueError):
        build_ceiling_summary(ceiling, tmp_path / "confirm")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda run: run["provenance"]["schedule"].update(seed=999),
        lambda run: run["provenance"]["schedule"].update(epochs=30),
        lambda run: run["provenance"]["schedule"].update(epoch_order_sha256="zz"),
        lambda run: run["provenance"]["inputs"].update(optimizer="sgd"),
        lambda run: run["provenance"]["inputs"]["config"].update(n_tasks=200),
        lambda run: run["provenance"]["dataset"].update(
            split={"train_rows": 1, "test_rows": 1}
        ),
        lambda run: run.update(scientific_promotion_allowed=True),
        lambda run: run.pop("provenance"),
    ],
)
def test_ceiling_analyzer_rejects_unbound_maintained_batch_provenance(
    tmp_path: Path, mutate: Any
) -> None:
    ceiling = tmp_path / "ceiling"
    ceiling.mkdir()
    payload = _batch_reference_payload(maintained=True)
    mutate(payload)
    (ceiling / "batch_reference_seed0.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    with pytest.raises(ValueError):
        build_ceiling_summary(ceiling, tmp_path / "confirm")


def test_atomic_publication_cleans_up_writer_failure(tmp_path: Path) -> None:
    destination = tmp_path / "result.bin"

    def fail_after_write(stream: BinaryIO) -> None:
        stream.write(b"partial")
        raise RuntimeError("injected writer fault")

    with pytest.raises(RuntimeError, match="injected writer fault"):
        _atomic_publish(destination, fail_after_write)

    assert not destination.exists()
    assert list(tmp_path.iterdir()) == []


def test_atomic_publication_cleans_up_link_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "result.bin"

    def fail_link(source: object, target: object) -> None:
        del source, target
        raise OSError("injected link fault")

    monkeypatch.setattr("alberta_framework.benchmarks.ipmnist_ceiling.os.link", fail_link)
    with pytest.raises(OSError, match="injected link fault"):
        _atomic_publish(destination, lambda stream: stream.write(b"complete"))

    assert not destination.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(
    os.name == "nt", reason="Windows does not support directory fsync through os.open"
)
def test_atomic_publication_rolls_back_directory_sync_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "result.bin"
    real_fsync = os.fsync
    calls = 0

    def fail_second_fsync(descriptor: int) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected directory sync fault")
        real_fsync(descriptor)

    monkeypatch.setattr("alberta_framework.benchmarks.ipmnist_ceiling.os.fsync", fail_second_fsync)
    with pytest.raises(OSError, match="injected directory sync fault"):
        _atomic_publish(destination, lambda stream: stream.write(b"complete"))

    assert not destination.exists()
    assert list(tmp_path.iterdir()) == []


def test_rule_discovery_summary_uses_explicit_directories(tmp_path: Path) -> None:
    screen = tmp_path / "screen"
    confirm = tmp_path / "confirm"
    for name in SCREEN_ARMS:
        for seed in (0, 1, 2):
            accuracy = 0.8 if name == CHAMPION else 0.79
            _rule_shard(
                screen / f"{name}_seed{seed}.json",
                name=name,
                seed=seed,
                accuracy=accuracy,
            )

    summary = build_rule_discovery_summary(screen, confirm)

    assert summary["schema"] == "asi.rule_discovery.real_screen.v2"
    assert summary["legacy_compatibility"]["schema"] == (
        "alberta.rule_discovery.real_screen.v1"
    )
    assert summary["screen_60_task"][CHAMPION]["mean"] == pytest.approx(0.8)
    assert summary["paired_vs_champion_60_task"]["disc_r1"]["mean"] == pytest.approx(
        -0.01
    )
    assert summary["provenance"]["schema"] == "asi.ipmnist.analysis_provenance.v1"
    assert len(summary["provenance"]["inputs"]) == 24
    assert "ipmnist_screening" in summary["provenance"]["sources"]
    assert "rule_discovery" in summary["provenance"]["sources"]
    assert "ipmnist_provenance" in summary["provenance"]["sources"]


def test_rule_summary_rejects_v2_payload_arm_substitution(tmp_path: Path) -> None:
    screen = tmp_path / "screen"
    screen.mkdir()
    source = (
        _REPO_ROOT
        / "outputs"
        / "ipmnist_screening"
        / "replication_r1"
        / "shards"
        / "sigma0_shiftnorm_d099_seed0.json"
    )
    source_bytes = source.read_bytes()
    for name in SCREEN_ARMS:
        (screen / f"{name}_seed0.json").write_bytes(source_bytes)

    with pytest.raises(ValueError, match="config_name.*expected arm.*disc_r1"):
        build_legacy_rule_discovery_summary(
            screen,
            tmp_path / "confirm",
            seeds=(0,),
        )


def test_rule_summary_rejects_hyperparameter_drift_within_an_arm(
    tmp_path: Path,
) -> None:
    screen = tmp_path / "screen"
    for name in SCREEN_ARMS:
        for seed in (0, 1):
            _rule_shard(
                screen / f"{name}_seed{seed}.json",
                name=name,
                seed=seed,
                accuracy=0.8,
            )
    path = screen / f"{SCREEN_ARMS[0]}_seed1.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["hyperparameters"]["step_size"] *= 2.0
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="inconsistent hyperparameters across seeds"):
        build_legacy_rule_discovery_summary(
            screen,
            tmp_path / "confirm",
            seeds=(0, 1),
        )


def test_rule_summary_rejects_shape_drift_within_an_arm(tmp_path: Path) -> None:
    screen = tmp_path / "screen"
    for name in SCREEN_ARMS:
        for seed in (0, 1):
            _rule_shard(
                screen / f"{name}_seed{seed}.json",
                name=name,
                seed=seed,
                accuracy=0.8,
            )
    path = screen / f"{SCREEN_ARMS[0]}_seed1.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["config"]["hidden1"] = 16
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="protocol config"):
        build_legacy_rule_discovery_summary(
            screen,
            tmp_path / "confirm",
            seeds=(0, 1),
        )


def test_rule_summary_rejects_shape_drift_across_arms(tmp_path: Path) -> None:
    screen = tmp_path / "screen"
    for name in SCREEN_ARMS:
        for seed in (0, 1):
            _rule_shard(
                screen / f"{name}_seed{seed}.json",
                name=name,
                seed=seed,
                accuracy=0.8,
            )
    for seed in (0, 1):
        path = screen / f"{SCREEN_ARMS[0]}_seed{seed}.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["config"]["hidden1"] = 16
        path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="protocol config"):
        build_legacy_rule_discovery_summary(
            screen,
            tmp_path / "confirm",
            seeds=(0, 1),
        )


def test_rule_summary_rejects_screen_shards_as_confirmation(tmp_path: Path) -> None:
    campaign = _REPO_ROOT / "outputs" / "ipmnist_screening"
    confirm = tmp_path / "confirm"
    confirm.mkdir()
    for name in ("disc_r1_pscale_norms", CHAMPION):
        source = campaign / "shards" / f"{name}_seed0.json"
        (confirm / source.name).write_bytes(source.read_bytes())

    with pytest.raises(ValueError, match="n_tasks.*expected 200"):
        build_legacy_rule_discovery_summary(
            campaign / "shards",
            confirm,
            seeds=(0,),
        )


def test_rule_summary_rejects_pool_noise_mode_shards(tmp_path: Path) -> None:
    screen = tmp_path / "screen"
    _rule_shard(
        screen / f"{SCREEN_ARMS[0]}_seed0.json",
        name=SCREEN_ARMS[0],
        seed=0,
        accuracy=0.8,
    )
    path = screen / f"{SCREEN_ARMS[0]}_seed0.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["noise_mode"] = "pool"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="noise_mode"):
        build_legacy_rule_discovery_summary(screen, tmp_path / "confirm", seeds=(0,))


def test_rule_discovery_summary_verdicts_follow_explicit_inputs(tmp_path: Path) -> None:
    screen = tmp_path / "screen"
    for name in SCREEN_ARMS:
        accuracy = 0.95 if name == CHAMPION else 0.1
        _rule_shard(screen / f"{name}_seed0.json", name=name, seed=0, accuracy=accuracy)

    summary = build_rule_discovery_summary(screen, tmp_path / "confirm", seeds=(0,))

    assert summary["verdicts"]["disc_r1_verbatim"] == (
        "screen mean 0.10000; paired vs champion -0.85000; development screen only"
    )
    assert summary["verdicts"]["disc_r1_pscale_norms"] == (
        "screen mean 0.10000; paired vs champion -0.85000; development screen only"
    )


@pytest.mark.parametrize("seeds", [(), (0, 0), (True,), (-1,), (2**32,)])
def test_rule_summary_rejects_noncanonical_or_duplicate_seeds_before_io(
    tmp_path: Path, seeds: object
) -> None:
    with pytest.raises(ValueError):
        build_legacy_rule_discovery_summary(
            tmp_path / "screen",
            tmp_path / "confirm",
            seeds=seeds,  # type: ignore[arg-type]
        )


def test_rule_summary_rejects_duplicate_json_object_keys(tmp_path: Path) -> None:
    screen = tmp_path / "screen"
    screen.mkdir(parents=True)
    for name in SCREEN_ARMS[1:]:
        _rule_shard(
            screen / f"{name}_seed0.json",
            name=name,
            seed=0,
            accuracy=0.8,
        )
    (screen / f"{SCREEN_ARMS[0]}_seed0.json").write_text(
        '{"seed":0,"per_task_accuracy":[0.1],"per_task_accuracy":[0.9]}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        build_legacy_rule_discovery_summary(screen, tmp_path / "confirm", seeds=(0,))


@pytest.mark.parametrize("accuracy", [[], [float("nan")], [-0.1], [1.1]])
def test_rule_summary_rejects_invalid_accuracy_payloads(
    tmp_path: Path, accuracy: list[float]
) -> None:
    screen = tmp_path / "screen"
    path = screen / f"{SCREEN_ARMS[0]}_seed0.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _rule_shard_payload(
        SCREEN_ARMS[0],
        seed=0,
        accuracy=0.8,
    )
    payload["per_task_accuracy"] = accuracy
    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        build_legacy_rule_discovery_summary(
            screen, tmp_path / "confirm", seeds=(0,)
        )


def test_rule_summary_requires_payload_seed_to_match_requested_seed(
    tmp_path: Path,
) -> None:
    screen = tmp_path / "screen"
    _rule_shard(
        screen / f"{SCREEN_ARMS[0]}_seed0.json",
        name=SCREEN_ARMS[0],
        seed=1,
        accuracy=0.8,
    )
    with pytest.raises(ValueError, match="does not match requested seed"):
        build_legacy_rule_discovery_summary(
            screen, tmp_path / "confirm", seeds=(0,)
        )


def test_rule_summary_rejects_partial_confirmation_seed_set(tmp_path: Path) -> None:
    screen = tmp_path / "screen"
    confirm = tmp_path / "confirm"
    for name in SCREEN_ARMS:
        for seed in (0, 1):
            _rule_shard(
                screen / f"{name}_seed{seed}.json",
                name=name,
                seed=seed,
                accuracy=0.8,
            )
    _rule_shard(
        confirm / "disc_r1_pscale_norms_seed0.json",
        name="disc_r1_pscale_norms",
        seed=0,
        accuracy=0.8,
        n_tasks=200,
    )
    with pytest.raises(ValueError, match="confirmation seeds are incomplete"):
        build_legacy_rule_discovery_summary(screen, confirm, seeds=(0, 1))


def test_current_rule_discovery_legacy_payload_reconstructs_exactly() -> None:
    campaign = _REPO_ROOT / "outputs" / "ipmnist_screening"
    expected = json.loads(
        (_REPO_ROOT / "outputs" / "rule_discovery" / "real_screen_v1.json").read_text()
    )

    actual = build_legacy_rule_discovery_summary(
        campaign / "shards", campaign / "confirm_full"
    )

    assert actual == expected
