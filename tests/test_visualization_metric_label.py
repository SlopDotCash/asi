"""Metric axis labels keep acronyms and split hyphenated names."""

from __future__ import annotations

import pytest

from alberta_framework.utils import visualization

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("metric", "label"),
    [
        ("KL_divergence", "KL Divergence"),
        ("MSE", "MSE"),
        ("learning-rate", "Learning Rate"),
        ("squared_error", "Squared Error"),
        ("mean_step_size", "Mean Step Size"),
        ("final_error", "Final Error"),
        ("___", ""),
        ("a__b", "A B"),
    ],
)
def test_metric_to_label(metric: str, label: str) -> None:
    assert visualization._metric_to_label(metric) == label
