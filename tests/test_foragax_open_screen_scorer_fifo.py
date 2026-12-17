"""A non-regular reward archive must be refused, not block the scorer."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from alberta_framework.benchmarks import _foragax_open_screen_scorer as scorer_v2
from alberta_framework.benchmarks import _foragax_open_screen_scorer_v3 as scorer_v3

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("scorer", [scorer_v2, scorer_v3])
def test_fifo_reward_archive_is_refused_without_blocking(
    tmp_path: Path, scorer: object
) -> None:
    if not hasattr(os, "mkfifo"):
        pytest.skip("FIFO creation is not available on this platform")
    data_dir = tmp_path / "result" / "data"
    data_dir.mkdir(parents=True)
    os.mkfifo(data_dir / "0.npz")
    with pytest.raises(ValueError, match="unsafe reward archive"):
        scorer.score_archives(tmp_path, "result", [0], 1)  # type: ignore[attr-defined]
