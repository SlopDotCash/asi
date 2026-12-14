"""The pinned-image scorers must not score one seed twice.

``score_archives`` echoed whatever seed list it was given, so a repeated
``--seed`` produced two identical records and any downstream average
double-counted that run; an empty list produced a vacuous scoring payload.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework.benchmarks import _foragax_open_screen_scorer as scorer
from alberta_framework.benchmarks import _foragax_open_screen_scorer_v3 as scorer_v3

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("module", [scorer, scorer_v3])
@pytest.mark.parametrize("seeds", [[1, 1], [0, 2, 0], [], [True], [-1], ["1"]])
def test_score_archives_rejects_unusable_seed_lists(
    module: object, seeds: list[object], tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="seed"):
        module.score_archives(tmp_path, "results", seeds, 10)  # type: ignore[attr-defined,arg-type]
