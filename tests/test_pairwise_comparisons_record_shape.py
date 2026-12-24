"""pairwise_comparisons must fail closed on malformed AggregatedResults records."""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.utils.experiments import AggregatedResults
from alberta_framework.utils.statistics import pairwise_comparisons

pytestmark = pytest.mark.unit


def _aggregate(name: str, seeds: object, values: object) -> AggregatedResults:
    return AggregatedResults(
        config_name=name,
        seeds=seeds,  # type: ignore[arg-type]
        metric_arrays={"squared_error": np.asarray(values, dtype=np.float64)},
        summary={},
    )


def _pair(a: AggregatedResults) -> dict[tuple[str, str], object]:
    b = _aggregate("b", [0, 1], [[2.0], [3.0]])
    return pairwise_comparisons({"a": a, "b": b}, test="ttest", window=1)  # type: ignore[return-value]


def test_one_dimensional_metric_array_is_value_error_not_index_error() -> None:
    with pytest.raises(ValueError, match="seed-by-step matrix"):
        _pair(_aggregate("a", [0, 1], [1.0, 2.0]))


def test_three_dimensional_metric_array_is_value_error() -> None:
    with pytest.raises(ValueError, match="seed-by-step matrix"):
        _pair(_aggregate("a", [0, 1], [[[1.0]], [[2.0]]]))


@pytest.mark.parametrize("seeds", [[0, 2**32], ["x", "y"], [0, 0], [0, -1]])
def test_noncanonical_seed_identities_rejected(seeds: object) -> None:
    with pytest.raises(ValueError, match="seeds"):
        _pair(_aggregate("a", seeds, [[1.0], [2.0]]))


def test_canonical_record_control_still_compares() -> None:
    result = _pair(_aggregate("a", [0, 1], [[1.0], [2.0]]))
    assert set(result) == {("a", "b")}

def test_nested_list_metric_array_is_value_error_not_attribute_error() -> None:
    record = AggregatedResults(
        config_name="a",
        seeds=[0, 1],
        metric_arrays={"squared_error": [[1.0], [2.0]]},  # type: ignore[dict-item]
        summary={},
    )
    with pytest.raises(ValueError, match="seed-by-step matrix"):
        _pair(record)

def test_string_metric_matrix_is_value_error_not_type_error() -> None:
    record = AggregatedResults(
        config_name="a",
        seeds=[0, 1],
        metric_arrays={"squared_error": np.array([["a"], ["b"]])},  # type: ignore[dict-item]
        summary={},
    )
    with pytest.raises(ValueError, match="seed-by-step matrix"):
        _pair(record)


def test_bool_metric_matrix_is_rejected_not_read_as_samples() -> None:
    record = AggregatedResults(
        config_name="a",
        seeds=[0, 1],
        metric_arrays={"squared_error": np.array([[True], [False]])},  # type: ignore[dict-item]
        summary={},
    )
    with pytest.raises(ValueError, match="seed-by-step matrix"):
        _pair(record)
