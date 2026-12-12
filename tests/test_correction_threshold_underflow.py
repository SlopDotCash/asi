"""Bonferroni/Holm thresholds must not underflow a positive alpha to zero."""

import math

from alberta_framework.utils.statistics import (
    _holm_decisions,
    bonferroni_correction,
    holm_correction,
)

_SMALLEST_POSITIVE = math.nextafter(0.0, 1.0)


def test_bonferroni_subnormal_alpha_still_rejects_zero_p_values() -> None:
    significant, corrected_alpha = bonferroni_correction(
        [0.0, 0.0], alpha=_SMALLEST_POSITIVE
    )
    assert significant == [True, True]
    assert corrected_alpha == _SMALLEST_POSITIVE


def test_bonferroni_underflowed_threshold_rejects_only_zero() -> None:
    significant, corrected_alpha = bonferroni_correction(
        [0.0, _SMALLEST_POSITIVE], alpha=_SMALLEST_POSITIVE
    )
    assert significant == [True, False]
    assert corrected_alpha == _SMALLEST_POSITIVE


def test_holm_subnormal_alpha_still_rejects_zero_p_values() -> None:
    assert holm_correction([0.0, 0.0], alpha=_SMALLEST_POSITIVE) == [True, True]
    significant, thresholds = _holm_decisions([0.0, 0.0], _SMALLEST_POSITIVE)
    assert significant == [True, True]
    assert thresholds == [_SMALLEST_POSITIVE, _SMALLEST_POSITIVE]


def test_holm_underflowed_threshold_rejects_only_zero() -> None:
    assert holm_correction(
        [0.0, _SMALLEST_POSITIVE], alpha=_SMALLEST_POSITIVE
    ) == [True, False]


def test_ordinary_corrected_alpha_is_unchanged() -> None:
    significant, corrected_alpha = bonferroni_correction(
        [0.01, 0.02, 0.04], alpha=0.05
    )
    assert significant == [True, False, False]
    assert corrected_alpha == 0.05 / 3
    assert holm_correction([0.03, 0.01, 0.04, 0.02], alpha=0.05) == [
        False,
        True,
        False,
        False,
    ]
