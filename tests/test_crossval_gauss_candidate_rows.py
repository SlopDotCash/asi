"""Candidate-row validation for the crossval_gauss transfer check.

Results are keyed by row name (``cand_<rank>``), so two candidates with
the same rank_by_search_fitness silently overwrote each other's
per-family results, and a ragged or non-finite genome only failed deep
inside the batched evaluation. _rows refuses a torn search artifact
before any evaluation runs.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "outputs"
    / "rule_discovery"
    / "crossval_gauss.py"
)


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("crossval_gauss", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _search(candidates):
    return {"baseline": {"genome": [0.0, 1.0]}, "candidates": candidates}


def test_rows_accepts_distinct_ranks():
    module = _load()
    rows = module._rows(_search([
        {"rank_by_search_fitness": 1, "genome": [1.0, 0.0]},
        {"rank_by_search_fitness": 2, "genome": [0.5, 0.5]},
    ]))
    assert [name for name, _ in rows] == ["tuned_baseline", "cand_1", "cand_2"]


@pytest.mark.parametrize("candidates", [
    [{"rank_by_search_fitness": 1, "genome": [1.0, 0.0]},
     {"rank_by_search_fitness": 1, "genome": [0.0, 1.0]}],
    [{"rank_by_search_fitness": True, "genome": [1.0, 0.0]}],
    [{"rank_by_search_fitness": 0, "genome": [1.0, 0.0]}],
    [{"rank_by_search_fitness": 1, "genome": [float("nan"), 0.0]}],
    [{"rank_by_search_fitness": 1, "genome": [1.0]}],
    [{"rank_by_search_fitness": 1, "genome": []}],
])
def test_rows_refuses_torn_candidates(candidates):
    module = _load()
    with pytest.raises(ValueError):
        module._rows(_search(candidates))
