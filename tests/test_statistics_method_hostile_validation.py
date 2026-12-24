"""Host-method hostile containers in statistics must fail closed."""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.utils.experiments import AggregatedResults
from alberta_framework.utils.statistics import (
    bonferroni_correction,
    common_final_window,
    holm_correction,
    pairwise_comparisons,
)

pytestmark = pytest.mark.unit


def _agg(name: str, base: float) -> AggregatedResults:
    return AggregatedResults(
        config_name=name,
        seeds=[0, 1],
        metric_arrays={"m": np.array([[base, base + 1.0], [base + 2.0, base + 3.0]])},
        summary={},
    )


@pytest.mark.parametrize("p_values", [None, 5, "ab", {0.01: 1, 0.5: 2}, {0.01, 0.5}])
def test_corrections_reject_non_sequence_p_values(p_values: object) -> None:
    """A dict used to be read as its keys; None leaked a bare TypeError."""
    with pytest.raises(ValueError, match="p_values must be a list or tuple"):
        bonferroni_correction(p_values)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="p_values must be a list or tuple"):
        holm_correction(p_values)  # type: ignore[arg-type]


def test_corrections_still_accept_list_and_tuple() -> None:
    assert bonferroni_correction([0.01, 0.5]) == bonferroni_correction((0.01, 0.5))
    assert holm_correction([0.01, 0.5]) == holm_correction((0.01, 0.5))


@pytest.mark.parametrize(
    "step_counts", [None, [("a", 10)], "ab", 5, {1: 10}, {None: 10}]
)
def test_common_final_window_rejects_non_mapping_step_counts(
    step_counts: object,
) -> None:
    with pytest.raises(ValueError, match="step_counts must be an exact dictionary"):
        common_final_window(step_counts, 5, "m")  # type: ignore[arg-type]


@pytest.mark.parametrize("metric", [None, 5, ["m"]])
def test_common_final_window_rejects_non_string_metric(metric: object) -> None:
    """The metric was only validated on the disagreement error path."""
    with pytest.raises(ValueError, match="metric must be an exact string"):
        common_final_window({"a": 10}, 5, metric)  # type: ignore[arg-type]


def test_common_final_window_still_accepts_valid_mapping() -> None:
    assert common_final_window({"a": 10, "b": 20}, 5, "m") == 5


@pytest.mark.parametrize("results", [None, [_agg("a", 1.0)], "ab", 5])
def test_pairwise_rejects_non_dictionary_results(results: object) -> None:
    with pytest.raises(ValueError, match="results must be an exact dictionary"):
        pairwise_comparisons(results, metric="m")  # type: ignore[arg-type]


@pytest.mark.parametrize("metric", [None, 5, ["m"], "nope"])
def test_pairwise_rejects_unknown_or_non_string_metric(metric: object) -> None:
    """Unknown metrics leaked KeyError; unhashable ones leaked TypeError."""
    results = {"a": _agg("a", 1.0), "b": _agg("b", 2.0)}
    with pytest.raises(ValueError, match="metric"):
        pairwise_comparisons(results, metric=metric)  # type: ignore[arg-type]


def test_pairwise_rejects_hostile_correction_without_formatting_it() -> None:
    class Hostile:
        def __format__(self, spec: str) -> str:
            raise AssertionError("hostile __format__ must not run")

    with pytest.raises(ValueError, match="correction is invalid"):
        pairwise_comparisons({}, correction=Hostile())  # type: ignore[arg-type]


def test_pairwise_still_compares_valid_results() -> None:
    results = {"a": _agg("a", 1.0), "b": _agg("b", 5.0)}
    assert set(pairwise_comparisons(results, metric="m", window=1)) == {("a", "b")}
