"""checkpoint_exists must agree with load preflight on symlinked state."""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework.core.checkpoints import checkpoint_exists

pytestmark = pytest.mark.unit


def test_checkpoint_exists_for_real_state_directory(tmp_path: Path) -> None:
    checkpoint = tmp_path / "agent.ckpt"
    (checkpoint / "state").mkdir(parents=True)

    assert checkpoint_exists(checkpoint)


def test_checkpoint_exists_rejects_symlinked_state_directory(
    tmp_path: Path,
) -> None:
    real_state = tmp_path / "real_state"
    real_state.mkdir()
    checkpoint = tmp_path / "agent.ckpt"
    checkpoint.mkdir()
    (checkpoint / "state").symlink_to(real_state, target_is_directory=True)

    assert not checkpoint_exists(checkpoint)


def test_checkpoint_exists_missing_path(tmp_path: Path) -> None:
    assert not checkpoint_exists(tmp_path / "missing.ckpt")
