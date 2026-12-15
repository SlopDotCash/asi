"""Bonferroni/Holm families must be ordered containers, not sets or dicts.

Decisions are returned positionally, one per test, and both corrections
divide by the family size. A set or dict silently drops duplicate p-values
-- ``{0.01, 0.01}`` is a one-element family -- so the corrected threshold
was computed for fewer tests than the caller ran, and the surviving
decisions could not be mapped back to tests in caller order.
"""

from typing import Any

import pytest

from alberta_framework.utils.statistics import bonferroni_correction, holm_correction


class _PValueList(list[float]):
    pass


@pytest.mark.parametrize("correction", [bonferroni_correction, holm_correction])
@pytest.mark.parametrize(
    "p_values",
    [
        {0.01, 0.01},
        frozenset({0.01, 0.04}),
        {0.01: "a", 0.04: "b"},
        (value for value in [0.01, 0.04]),
        "0.01",
        None,
        _PValueList([0.01, 0.04]),
    ],
)
def test_corrections_reject_unordered_p_value_containers(
    correction: Any, p_values: Any
) -> None:
    with pytest.raises(
        ValueError, match=r"^p_values must be an exact list or tuple$"
    ):
        correction(p_values, alpha=0.05)


def test_corrections_keep_duplicate_p_values_in_the_family() -> None:
    significant, corrected_alpha = bonferroni_correction([0.01, 0.01], alpha=0.05)
    assert significant == [True, True]
    assert corrected_alpha == 0.025
    assert holm_correction([0.01, 0.01], alpha=0.05) == [True, True]


def test_corrections_accept_an_exact_tuple_family() -> None:
    significant, corrected_alpha = bonferroni_correction((0.01, 0.04), alpha=0.05)
    assert significant == [True, False]
    assert corrected_alpha == 0.025
    assert holm_correction((0.01, 0.04), alpha=0.05) == [True, True]
