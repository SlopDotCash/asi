"""Ceiling reruns must refuse existing artifacts before training starts."""

from pathlib import Path

import pytest

from alberta_framework.benchmarks import ipmnist_ceiling as ceiling

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("mode", ["stationary", "carried", "full"])
def test_existing_ceiling_output_is_rejected_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    destination = tmp_path / f"{mode}_sigma0_ndecay099_seed0.npz"
    destination.write_bytes(b"preserved artifact bytes")

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("training must not start for an existing output")

    monkeypatch.setattr(ceiling, "run_arm_per_step", forbidden)
    with pytest.raises(FileExistsError, match="refusing to replace"):
        ceiling.main([mode, "--output-dir", str(tmp_path), "--seed", "0"])
    assert destination.read_bytes() == b"preserved artifact bytes"
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize("mode", ["stationary", "carried", "full"])
def test_different_seed_still_starts_ceiling_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    (tmp_path / f"{mode}_sigma0_ndecay099_seed0.npz").write_bytes(b"seed zero")

    def started(spec_name: str, seed: int, tasks: int, permutation: str) -> None:
        assert (spec_name, seed) == ("sigma0_ndecay099", 1)
        assert (tasks, permutation) == {
            "stationary": (1, "identity"), "carried": (60, "same"), "full": (200, "protocol")
        }[mode]
        raise RuntimeError("training started for new seed")

    monkeypatch.setattr(ceiling, "run_arm_per_step", started)
    with pytest.raises(RuntimeError, match="training started for new seed"):
        ceiling.main([mode, "--output-dir", str(tmp_path), "--seed", "1"])


@pytest.mark.parametrize(
    ("mode", "n_tasks"),
    [("stationary", 200), ("stationary", 0), ("full", 1), ("full", 60), ("carried", 9),
     ("carried", True), ("carried", 60.5), ("carried", "60")],
)
def test_mismatched_n_tasks_is_rejected_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, n_tasks: object
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("training must not start for a mismatched n_tasks")

    monkeypatch.setattr(ceiling, "run_arm_per_step", forbidden)
    with pytest.raises(ValueError, match="n_tasks"):
        ceiling.run_and_publish(
            tmp_path, mode=mode, spec_name="sigma0_ndecay099", seed=0,
            n_tasks=n_tasks,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize(
    ("mode", "n_tasks", "expected"),
    [("stationary", 1, 1), ("full", 200, 200), ("carried", 10, 10)],
)
def test_matching_n_tasks_still_starts_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, n_tasks: int, expected: int
) -> None:
    def started(spec_name: str, seed: int, tasks: int, permutation: str) -> None:
        assert tasks == expected
        raise RuntimeError("training started")

    monkeypatch.setattr(ceiling, "run_arm_per_step", started)
    with pytest.raises(RuntimeError, match="training started"):
        ceiling.run_and_publish(
            tmp_path, mode=mode, spec_name="sigma0_ndecay099", seed=0, n_tasks=n_tasks
        )


@pytest.mark.parametrize(
    "argv",
    [
        ["stationary", "--n-tasks", "200"],
        ["full", "--n-tasks", "1"],
        ["batch", "--n-tasks", "60"],
        ["batch", "--spec", "sigma0_ndecay099"],
        ["carried", "--epochs", "5"],
        ["carried", "--batch-size", "64"],
    ],
)
def test_cli_rejects_options_the_mode_would_ignore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("no run may start with an ignored option")

    monkeypatch.setattr(ceiling, "run_arm_per_step", forbidden)
    monkeypatch.setattr(ceiling, "run_batch_reference", forbidden)
    with pytest.raises(ValueError, match="n_tasks|spec|epochs|batch_size|ignored"):
        ceiling.main([*argv, "--output-dir", str(tmp_path), "--seed", "0"])
