"""A symlinked reward archive is refused, as the contract states.

``score`` resolved the path before testing ``is_symlink()``, so the
check could never fire and a symlinked NPZ was scored anyway.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = (
    _ROOT
    / "outputs"
    / "forager"
    / "fov_stateful_baseline_screening_v1"
    / "score_raw_rewards.py"
)


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("score_raw_rewards", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_symlinked_archive_is_refused_and_regular_file_scores(tmp_path: Path) -> None:
    module = _load()
    real = tmp_path / "real.npz"
    np.savez(real, rewards=np.zeros(module.HORIZON))
    link = tmp_path / "link.npz"
    link.symlink_to(real)
    with pytest.raises(ValueError, match="non-symlink"):
        module.score(link)
    assert module.score(real)["ema_sample_count"] == 1024
