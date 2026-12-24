"""Ceiling run identities must be refused before training starts.

Publication re-validates the run identity after training, so without a
preflight a carried run below the ten-task minimum trains every task and
only then fails. These tests pin the refusal-before-training contract that
``test_ipmnist_ceiling_existing_output.py`` already pins for existing
artifacts.
"""

from pathlib import Path

import pytest

from alberta_framework.benchmarks import ipmnist_ceiling as ceiling

pytestmark = pytest.mark.unit


def _forbid_training(monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("training must not start for an invalid run identity")

    monkeypatch.setattr(ceiling, "run_arm_per_step", forbidden)


@pytest.mark.parametrize("n_tasks", [1, 5, 9])
def test_carried_below_minimum_tasks_is_rejected_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_tasks: int
) -> None:
    _forbid_training(monkeypatch)
    with pytest.raises(ValueError, match="carried runs require at least ten tasks"):
        ceiling.main(
            [
                "carried",
                "--output-dir",
                str(tmp_path),
                "--seed",
                "0",
                "--n-tasks",
                str(n_tasks),
            ]
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mode": "carried", "n_tasks": True}, "positive built-in integer"),
        ({"mode": "carried", "n_tasks": 10.0}, "positive built-in integer"),
        ({"mode": "stationary", "spec_name": "../escape"}, "safe exact identifier"),
        ({"mode": "stationary", "seed": -1}, "uint32 JAX key domain"),
    ],
)
def test_invalid_run_identity_is_rejected_before_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, object],
    message: str,
) -> None:
    _forbid_training(monkeypatch)
    call: dict[str, object] = {
        "mode": "stationary",
        "spec_name": "sigma0_ndecay099",
        "seed": 0,
    }
    call.update(kwargs)
    with pytest.raises(ValueError, match=message):
        ceiling.run_and_publish(tmp_path, **call)  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []


def test_valid_carried_identity_still_starts_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def started(spec_name: str, seed: int, tasks: int, permutation: str) -> None:
        assert (spec_name, seed, tasks, permutation) == (
            "sigma0_ndecay099",
            0,
            10,
            "same",
        )
        raise RuntimeError("training started for valid carried identity")

    monkeypatch.setattr(ceiling, "run_arm_per_step", started)
    with pytest.raises(RuntimeError, match="training started"):
        ceiling.main(
            [
                "carried",
                "--output-dir",
                str(tmp_path),
                "--seed",
                "0",
                "--n-tasks",
                "10",
            ]
        )
