"""End-to-end and hostile contracts for the bounded NaP comparator."""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Mapping
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework.benchmarks.nap_ipmnist import (
    ARM_IDS,
    DEPENDENCY_COMMIT,
    FROZEN_SEEDS,
    PAPER_IDENTITY,
    PAPER_REVISION,
    PLASTICINE_COMMIT,
    NaPCatalogEntry,
    NaPResult,
    _normalize,
    _run_arm,
    main,
    qualification_gates,
    run_comparator,
    validate_result,
)
from alberta_framework.benchmarks.plasticity_diagnostics import INPUT_DIM, PROFILES

pytestmark = pytest.mark.integration


def _fixture() -> tuple[np.ndarray, np.ndarray]:
    rows = 12
    values = np.arange(rows * INPUT_DIM, dtype=np.float32).reshape(rows, INPUT_DIM)
    images = (values % 256) / 255.0
    labels = np.asarray([index % 10 for index in range(rows)], dtype=np.int32)
    return images, labels


def _result(seed: int = FROZEN_SEEDS[0]) -> NaPResult:
    return run_comparator(*_fixture(), seed=seed)


def test_catalog_pins_final_paper_and_secondary_code_without_mislabeling() -> None:
    catalog = NaPCatalogEntry()
    catalog.validate()
    assert catalog.paper_revision == PAPER_REVISION
    assert catalog.final_paper_identity == PAPER_IDENTITY
    assert catalog.official_nap_code_available is False
    assert catalog.disclosed_baseline_revision is None
    assert catalog.secondary_implementation_commit == PLASTICINE_COMMIT
    assert catalog.secondary_implementation_official is False
    assert catalog.asi_dependency_commit == DEPENDENCY_COMMIT


def test_real_hidden_lane_runs_all_causal_arms_and_exact_off_reduction() -> None:
    result = _result()
    assert tuple(arm.arm_id for arm in result.arms) == ARM_IDS
    current, off, normalization, projection, nap = result.arms
    assert current.task_accuracy == off.task_accuracy
    assert current.task_loss == off.task_loss
    assert current.dead_unit_fraction == off.dead_unit_fraction
    assert current.effective_rank == off.effective_rank
    assert current.final_state_sha256 == off.final_state_sha256
    assert dataclasses.replace(current.receipt, elapsed_ns=0) == dataclasses.replace(
        off.receipt, elapsed_ns=0
    )
    assert normalization.final_state_sha256 != off.final_state_sha256
    assert projection.final_state_sha256 != off.final_state_sha256
    assert nap.final_state_sha256 != off.final_state_sha256


def test_projection_arms_restore_each_hidden_weight_radius() -> None:
    result = _result(FROZEN_SEEDS[1])
    for arm in result.arms:
        if arm.projection_enabled:
            np.testing.assert_allclose(
                arm.final_hidden_norms,
                arm.initial_hidden_norms,
                rtol=2e-6,
                atol=2e-6,
            )
            assert arm.receipt.projection_events == 8
            assert arm.receipt.projected_tensor_queries == 16
            assert arm.receipt.projection_target_persistent_bytes == 8
        else:
            assert arm.receipt.projection_events == 0
            assert arm.receipt.projected_tensor_queries == 0
            assert arm.receipt.projection_target_persistent_bytes == 0


def test_exact_matched_and_logical_compute_receipts() -> None:
    result = _result(FROZEN_SEEDS[2])
    common = {
        (arm.receipt.data_steps, arm.receipt.observations, arm.receipt.data_bytes_read)
        for arm in result.arms
    }
    assert common == {(8, 8, 8 * (INPUT_DIM * 4 + 4))}
    assert {arm.receipt.training_model_queries for arm in result.arms} == {16}
    assert {arm.receipt.diagnostic_model_queries for arm in result.arms} == {8}
    assert {arm.receipt.model_queries for arm in result.arms} == {24}
    assert {arm.receipt.parameter_updates for arm in result.arms} == {8}
    assert len({arm.receipt.logical_forward_macs for arm in result.arms}) == 1
    assert len({arm.receipt.logical_gradient_macs for arm in result.arms}) == 1
    for arm in result.arms:
        assert arm.receipt.state_persistent_bytes > 0
        assert arm.receipt.logical_auxiliary_scalar_ops >= 0
        assert arm.receipt.elapsed_ns >= 0
        assert arm.receipt.timing_telemetry_only


def test_jit_and_eager_paths_match_except_timing_and_roundoff() -> None:
    compiled = _result(FROZEN_SEEDS[3])
    with jax.disable_jit():
        eager = _result(FROZEN_SEEDS[3])
    for left, right in zip(compiled.arms, eager.arms, strict=True):
        assert left.task_accuracy == right.task_accuracy
        np.testing.assert_allclose(left.task_loss, right.task_loss, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(left.dead_unit_fraction, right.dead_unit_fraction)
        np.testing.assert_allclose(left.effective_rank, right.effective_rank, rtol=1e-5)
        np.testing.assert_allclose(left.final_hidden_norms, right.final_hidden_norms, rtol=2e-6)
        assert dataclasses.replace(left.receipt, elapsed_ns=0) == dataclasses.replace(
            right.receipt, elapsed_ns=0
        )


@pytest.mark.parametrize(
    ("mutation", "match"),
    (
        (
            lambda result: dataclasses.replace(result, scientific_promotion_allowed=True),
            "promotion",
        ),
        (lambda result: dataclasses.replace(result, paper_parity_claimed=True), "promotion"),
        (
            lambda result: dataclasses.replace(result, task_ids_visible_to_learner=True),
            "allowed-information",
        ),
        (
            lambda result: dataclasses.replace(result, dependency_source_sha256="0" * 64),
            "dependency source",
        ),
        (
            lambda result: dataclasses.replace(
                result, nap_project_dependency_source_sha256="0" * 64
            ),
            "nap_project dependency source",
        ),
        (
            lambda result: dataclasses.replace(
                result,
                catalog=dataclasses.replace(
                    result.catalog, official_nap_code_available=True
                ),
            ),
            "official NaP code",
        ),
    ),
)
def test_validator_rejects_provenance_information_and_promotion_forgery(
    mutation: object, match: str
) -> None:
    assert callable(mutation)
    with pytest.raises(ValueError, match=match):
        validate_result(mutation(_result()))


def test_validator_binds_arm_curves_and_initial_radii_to_producer_geometry() -> None:
    result = _result()
    arm = result.arms[2]  # normalization_only: outside the mechanism-off equality

    def mutated(**changes: object) -> NaPResult:
        arms = list(result.arms)
        arms[2] = dataclasses.replace(arm, **changes)  # type: ignore[arg-type]
        return dataclasses.replace(result, arms=tuple(arms))

    impossible = (
        # Accuracy is a correct count over 4 examples; dead units a count over 16.
        mutated(task_accuracy=(0.1, arm.task_accuracy[1])),
        mutated(dead_unit_fraction=(0.1, arm.dead_unit_fraction[1])),
        # Accuracy/loss share pre-update logits: perfect accuracy caps the mean
        # cross-entropy at log(10); zero accuracy floors it at log(2).
        mutated(task_accuracy=(1.0, arm.task_accuracy[1]), task_loss=(999.0, arm.task_loss[1])),
        mutated(task_accuracy=(0.0, arm.task_accuracy[1]), task_loss=(0.0, arm.task_loss[1])),
        # Effective rank is 0 or exp(entropy) >= 1 over at most 4 singular values,
        # and rank 0 means the whole second hidden layer is dead.
        mutated(effective_rank=(0.5, arm.effective_rank[1])),
        mutated(effective_rank=(99.0, arm.effective_rank[1])),
        mutated(effective_rank=(0.0, arm.effective_rank[1])),
        mutated(dead_unit_fraction=(1.0, arm.dead_unit_fraction[1])),
        mutated(
            dead_unit_fraction=(0.875, arm.dead_unit_fraction[1]),
            effective_rank=(3.0, arm.effective_rank[1]),
        ),
        # Every arm starts from the one seeded initialization.
        mutated(initial_hidden_norms=(999.0, 999.0)),
    )
    for forged in impossible:
        with pytest.raises(ValueError, match="geometry|lattices|seeded initialization"):
            validate_result(forged)
    forged_all = dataclasses.replace(
        result,
        arms=tuple(
            dataclasses.replace(
                entry,
                initial_hidden_norms=(999.0, 888.0),
                final_hidden_norms=(999.0, 888.0)
                if entry.projection_enabled
                else entry.final_hidden_norms,
            )
            for entry in result.arms
        ),
    )
    with pytest.raises(ValueError, match="seeded initialization"):
        validate_result(forged_all)
    # Exact producer boundaries remain accepted.
    validate_result(
        mutated(
            task_accuracy=(1.0, 0.0),
            task_loss=(math.log(10.0), math.log(2.0)),
            dead_unit_fraction=(0.5, 0.875),
            effective_rank=(0.0, 2.0),
        )
    )


def test_validator_rejects_hostile_receipt_and_arm_types() -> None:
    result = _result()
    arm = result.arms[0]
    with pytest.raises(ValueError, match="exact integer"):
        dataclasses.replace(arm.receipt, data_steps=True)
    with pytest.raises(ValueError, match="exact NaPResult"):
        validate_result(dataclasses.asdict(result))
    with pytest.raises(ValueError, match="exact bool"):
        dataclasses.replace(arm, normalization_enabled=1)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("images", "labels"),
    (
        (lambda value: value.astype(np.float64), lambda value: value),
        (lambda value: value, lambda value: value.astype(np.int64)),
        (lambda value: value[:, :-1], lambda value: value),
        (lambda value: value, lambda value: np.asarray([True] * len(value))),
    ),
)
def test_dataset_boundaries_fail_closed(images: object, labels: object) -> None:
    source_images, source_labels = _fixture()
    assert callable(images) and callable(labels)
    with pytest.raises(ValueError):
        run_comparator(
            images(source_images), labels(source_labels), seed=FROZEN_SEEDS[0]
        )


def test_schedule_is_frozen_and_seed_specific() -> None:
    first = _result(FROZEN_SEEDS[0])
    replay = _result(FROZEN_SEEDS[0])
    other = _result(FROZEN_SEEDS[1])
    assert first.dataset_sha256 == replay.dataset_sha256 == other.dataset_sha256
    assert first.schedule_sha256 == replay.schedule_sha256
    assert first.schedule_sha256 != other.schedule_sha256
    assert not first.labels_permuted
    assert not first.task_boundaries_visible_to_learner
    assert not first.task_ids_visible_to_learner


def test_seeded_comparator_ignores_ambient_prng_default() -> None:
    """A frozen arm seed must bind one trajectory across JAX defaults."""

    profile = PROFILES["contract-smoke"]
    images, labels = _fixture()
    tasks = tuple(
        (
            images[: profile.examples_per_task].copy(),
            labels[: profile.examples_per_task].copy(),
        )
        for _ in range(profile.n_tasks)
    )

    def trajectory() -> tuple[tuple[float, ...], str]:
        arm = _run_arm("sgd_current_control", tasks, profile, FROZEN_SEEDS[0])
        return arm.task_loss, arm.final_state_sha256

    with jax.default_prng_impl("threefry2x32"):
        expected = trajectory()
    with jax.default_prng_impl("rbg"):
        actual = trajectory()

    assert actual == expected


def test_comparator_is_independent_of_ambient_prng_default() -> None:
    """The public comparator, scheduler included, must bind one result per seed."""

    def outcome() -> tuple[str, tuple[tuple[tuple[float, ...], str], ...]]:
        result = _result(FROZEN_SEEDS[0])
        return result.schedule_sha256, tuple(
            (arm.task_loss, arm.final_state_sha256) for arm in result.arms
        )

    with jax.default_prng_impl("threefry2x32"):
        expected = outcome()
    with jax.default_prng_impl("rbg"):
        actual = outcome()

    assert actual == expected


def test_result_binds_the_complete_immutable_profile() -> None:
    result = _result()
    assert result.profile == PROFILES[result.profile_id]
    with pytest.raises(ValueError, match="profile payload"):
        validate_result(
            dataclasses.replace(
                result,
                profile=dataclasses.replace(result.profile, learning_rate=0.004),
            )
        )


def test_validator_rejects_forged_runtime_identity() -> None:
    with pytest.raises(ValueError, match="runtime identity drift"):
        validate_result(dataclasses.replace(_result(), runtime_identity=("forged",) * 4))


def test_catalog_and_execution_cli_are_bounded(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(("--catalog",)) == 0
    catalog = json.loads(capsys.readouterr().out)
    assert catalog["catalog"]["official_nap_code_available"] is False
    assert catalog["qualification_gates"]["execution_authorized"] is False
    images, labels = _fixture()
    dataset = tmp_path / "mnist.npz"
    np.savez(dataset, images=images, labels=labels)
    assert main(("--dataset", str(dataset), "--seed", str(FROZEN_SEEDS[0]))) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["schema"].startswith("asi.nap_ipmnist")
    assert payload["scientific_promotion_allowed"] is False
    assert payload["paper_parity_claimed"] is False


def _float64_layer_norm(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    centered = array - array.mean(axis=-1, keepdims=True)
    variance = np.mean(centered * centered, axis=-1, keepdims=True)
    return (centered / np.sqrt(variance + 1e-5)).astype(np.float32)


def test_normalize_keeps_the_direct_layer_norm_for_modest_preactivations() -> None:
    values = jnp.asarray([[1.0, 2.0, 3.0], [0.0, 4.0, 4.0]], dtype=jnp.float32)
    mean = jnp.mean(values, axis=-1, keepdims=True)
    centered = values - mean
    variance = jnp.mean(jnp.square(centered), axis=-1, keepdims=True)
    expected = centered * jax.lax.rsqrt(variance + 1e-5)
    observed = _normalize(values)
    np.testing.assert_array_equal(np.asarray(observed), np.asarray(expected))


@pytest.mark.parametrize("sign", [np.float32(1.0), np.float32(-1.0)])
def test_normalize_keeps_a_finite_direction_when_a_component_square_overflows(
    sign: np.float32,
) -> None:
    """Width 64 is the bounded-development NaP hidden width."""
    values = np.zeros((64,), dtype=np.float32)
    values[0] = sign * np.float32(2.0e19)
    mean = np.mean(values, dtype=np.float32)
    with np.errstate(over="ignore"):
        raw_square = np.float32(values[0] - mean) * np.float32(values[0] - mean)
    assert not np.isfinite(raw_square)
    expected = _float64_layer_norm(values)
    assert np.all(np.isfinite(expected))
    assert not np.all(expected == 0.0)
    assert np.sign(expected[0]) == np.sign(sign)

    observed = _normalize(jnp.asarray(values))
    compiled = jax.jit(_normalize)(jnp.asarray(values))
    np.testing.assert_allclose(np.asarray(observed), expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(compiled), expected, rtol=1e-5, atol=1e-5)


def test_normalize_leaves_a_nonfinite_preactivation_unrepaired() -> None:
    values = jnp.asarray([jnp.inf, 0.0, 0.0], dtype=jnp.float32)
    observed = _normalize(values)
    assert not bool(jnp.all(jnp.isfinite(observed)))


def test_normalize_retains_relative_values_at_float32_extremes() -> None:
    values = np.array([[3e38, 1.5e38, -2e38], [1.0, 0.0, 3.0]], dtype=np.float32)
    actual = jax.jit(_normalize)(jnp.asarray(values))
    np.testing.assert_allclose(np.asarray(actual), _float64_layer_norm(values), rtol=1e-6)


def test_normalize_keeps_gradient_when_a_component_square_overflows() -> None:
    values = np.array([2e19, 1e19, -1e19], dtype=np.float32)
    weights = np.array([1.0, -0.5, 0.75], dtype=np.float32)
    centered = values.astype(np.float64) - values.astype(np.float64).mean()
    std = np.sqrt(np.mean(centered**2) + 1e-5)
    direction = centered / std
    expected = (weights - weights.mean() - direction * np.mean(weights * direction)) / std
    gradient = jax.jit(jax.grad(lambda row: _normalize(row) @ jnp.asarray(weights)))
    np.testing.assert_allclose(
        np.asarray(gradient(jnp.asarray(values))) * 1e19, expected * 1e19, rtol=5e-6, atol=1e-7
    )


def test_costly_paper_lanes_are_unconditionally_closed() -> None:
    gates = qualification_gates()
    assert gates["execution_authorized"] is False
    assert gates["paper_parity_allowed"] is False
    assert gates["official_nap_code_available"] is False
    random_label_cifar = gates["random_label_cifar"]
    sequential_ale = gates["sequential_ale"]
    assert isinstance(random_label_cifar, Mapping)
    assert isinstance(sequential_ale, Mapping)
    assert random_label_cifar["qualified"] is False
    assert sequential_ale["qualified"] is False


def _npy_header_bytes(shape: tuple[int, ...], dtype: object) -> bytes:
    from io import BytesIO

    buffer = BytesIO()
    np.lib.format.write_array_header_2_0(
        buffer,
        {
            "descr": np.lib.format.dtype_to_descr(np.dtype(dtype)),
            "fortran_order": False,
            "shape": shape,
        },
    )
    return buffer.getvalue()


def test_cli_rejects_oversize_npy_header_before_materialize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import zipfile

    dataset = tmp_path / "oversize.npz"
    with zipfile.ZipFile(dataset, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("images.npy", _npy_header_bytes((80_000, INPUT_DIM), np.float32))
        archive.writestr("labels.npy", _npy_header_bytes((80_000,), np.int32))

    def _forbidden_load(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("np.load must not run after an oversize npy header")

    monkeypatch.setattr(np, "load", _forbidden_load)
    with pytest.raises(ValueError, match="unbounded"):
        main(("--dataset", str(dataset), "--seed", str(FROZEN_SEEDS[0])))


def test_cli_rejects_compressed_oversize_members_before_materialize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "compressed-oversize.npz"
    images = np.zeros((80_000, INPUT_DIM), dtype=np.float32)
    labels = np.zeros((80_000,), dtype=np.int32)
    np.savez_compressed(dataset, images=images, labels=labels)
    del images, labels

    def _forbidden_load(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("np.load must not run after an oversize compressed NPZ")

    monkeypatch.setattr(np, "load", _forbidden_load)
    with pytest.raises(ValueError, match="unbounded"):
        main(("--dataset", str(dataset), "--seed", str(FROZEN_SEEDS[0])))

