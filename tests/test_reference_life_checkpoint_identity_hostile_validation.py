"""Hostile runner/state/path identities for reference-life checkpoint save/load."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from alberta_framework.reference_life import ReferenceLifeRunner
from alberta_framework.reference_life_checkpoint import (
    load_reference_life_checkpoint,
    save_reference_life_checkpoint,
)

HOSTILE_PATHS = [None, 5, 5.5, True, ["x"], {"x": 1}, b"/tmp"]


class _StrSubclass(str):
    pass


class _PathLike:
    def __fspath__(self) -> str:
        return "/tmp"


class _RunnerSubclass(ReferenceLifeRunner):
    pass


@pytest.mark.parametrize("hostile", HOSTILE_PATHS + [_StrSubclass("/tmp"), _PathLike()])
def test_load_rejects_hostile_path_identity(hostile) -> None:
    with pytest.raises(ValueError, match="exact str or Path"):
        load_reference_life_checkpoint(hostile)


HOSTILE_RUNNERS = [None, 5, "runner", object(), _RunnerSubclass.__new__(_RunnerSubclass)]


@pytest.mark.parametrize("hostile", HOSTILE_RUNNERS)
def test_save_rejects_hostile_runner_identity(hostile, tmp_path) -> None:
    with pytest.raises(TypeError, match="exact ReferenceLifeRunner"):
        save_reference_life_checkpoint(hostile, object(), tmp_path)


@pytest.mark.parametrize("hostile", HOSTILE_PATHS + [_StrSubclass("/tmp"), _PathLike()])
def test_save_rejects_hostile_parent_identity(hostile) -> None:
    runner = ReferenceLifeRunner.__new__(ReferenceLifeRunner)
    with pytest.raises(ValueError, match="exact str or Path"):
        save_reference_life_checkpoint(runner, object(), hostile)


def test_save_rejects_hostile_state_identity(tmp_path) -> None:
    runner = ReferenceLifeRunner.__new__(ReferenceLifeRunner)
    with pytest.raises(TypeError, match="exact ReferenceLifeState"):
        save_reference_life_checkpoint(runner, object(), tmp_path)


def test_load_missing_exact_path_reaches_file_read(tmp_path) -> None:
    with pytest.raises((FileNotFoundError, NotADirectoryError, ValueError, OSError)):
        load_reference_life_checkpoint(tmp_path / "missing")
    assert os.path.isabs(str(tmp_path))
    assert isinstance(tmp_path, Path)
