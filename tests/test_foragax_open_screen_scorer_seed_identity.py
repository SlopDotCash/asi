"""Seed identities name archives, so aliases must not name another run."""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework.benchmarks import _foragax_open_screen_scorer as scorer_v2
from alberta_framework.benchmarks import _foragax_open_screen_scorer_v3 as scorer_v3

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("scorer", [scorer_v2, scorer_v3])
@pytest.mark.parametrize("seed", [True, 1.0, -1, "1"])
def test_non_integer_seed_identity_is_refused(
    tmp_path: Path, scorer: object, seed: object
) -> None:
    with pytest.raises(ValueError, match="exact non-negative integers"):
        scorer.score_archives(tmp_path, "result", [seed], 1)  # type: ignore[attr-defined, list-item]
