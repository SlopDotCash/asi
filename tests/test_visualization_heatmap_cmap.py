"""Heatmap colormap reversal only toggles the trailing ``_r`` suffix."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from alberta_framework.utils.visualization import plot_hyperparameter_heatmap  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("cmap", "expected"),
    [
        ("gist_rainbow", "gist_rainbow_r"),
        ("gist_rainbow_r", "gist_rainbow"),
        ("viridis", "viridis_r"),
        ("viridis_r", "viridis"),
    ],
)
def test_heatmap_higher_is_better_flips_only_cmap_suffix(cmap: str, expected: str) -> None:
    fig, ax = plot_hyperparameter_heatmap(
        {},
        param1_name="a",
        param1_values=[0],
        param2_name="b",
        param2_values=[0],
        cmap=cmap,
        lower_is_better=False,
    )
    try:
        assert ax.images[0].cmap.name == expected
    finally:
        plt.close(fig)
      
