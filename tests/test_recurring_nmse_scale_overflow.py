"""NMSE and recovery windows must survive float64-extreme scales.

Squaring finite errors/targets at 1e200 overflows to inf (NMSE reported as
the inf unrecovered sentinel, recovery never detected) and squaring at
1e-200 underflows to 0 (NMSE still inf, but a rolling window scores
``0 / tiny == 0`` and falsely reports recovery).
"""

import math

import numpy as np
import pytest

from alberta_framework.recurring_feature_gate import _nmse, _recovery_steps


@pytest.mark.parametrize("scale", [1e200, 1e-200, 1e308])
def test_nmse_at_extreme_scales(scale: float) -> None:
    targets = np.array([scale, scale])
    assert _nmse(targets.copy(), targets) == pytest.approx(1.0)
    assert _nmse(0.1 * targets, targets) == pytest.approx(0.01)


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_recovery_steps_at_extreme_scales(scale: float) -> None:
    targets = np.array([scale, scale])
    # Error equal to target is NMSE 1, never at/below the 0.1 threshold.
    assert _recovery_steps(targets.copy(), targets, window=2, threshold=0.1) is None
    assert _recovery_steps(0.1 * targets, targets, window=2, threshold=0.1) == 2


def test_recovery_window_at_tiny_local_scale_after_ordinary_peak() -> None:
    errors = np.array([1.0, 1e-200, 1e-200])
    targets = np.array([1.0, 1e-200, 1e-200])
    assert _recovery_steps(errors, targets, window=2, threshold=0.1) is None


def test_nmse_ordinary_and_genuine_extremes_unchanged() -> None:
    assert _nmse(np.array([0.5, -0.5]), np.array([1.0, 1.0])) == 0.25
    assert _nmse(np.array([0.0]), np.array([1e200])) == 0.0
    assert _nmse(np.array([1e200]), np.array([1.0])) == math.inf
    assert _nmse(np.array([1.0]), np.array([0.0])) == math.inf
    assert _nmse(np.array([math.inf]), np.array([1.0])) == math.inf
