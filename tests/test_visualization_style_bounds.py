"""Publication style sizes stay in a usable range and never poison rcParams."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from alberta_framework.utils import visualization  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def isolated_publication_style(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(visualization, "_current_style", visualization._current_style.copy())
    with matplotlib.rc_context():
        yield


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"figure_width": 1e308}, "figure_width"),
        ({"figure_width": 0.01}, "figure_width"),
        # Auto-derived height (width * 0.8) below the minimum.
        ({"figure_width": 0.1}, "figure_height"),
        ({"figure_height": 1e308}, "figure_height"),
        ({"font_size": 1e308}, "font_size"),
        ({"font_size": 0.1}, "font_size"),
    ],
)
def test_set_publication_style_rejects_unusable_sizes_without_mutating(
    kwargs: dict[str, Any], message: str
) -> None:
    before_style = dict(visualization._current_style)
    before_figsize = list(plt.rcParams["figure.figsize"])
    before_font = plt.rcParams["font.size"]

    with pytest.raises(ValueError, match=message):
        visualization.set_publication_style(**kwargs)

    assert visualization._current_style == before_style
    assert list(plt.rcParams["figure.figsize"]) == before_figsize
    assert plt.rcParams["font.size"] == before_font


def test_set_publication_style_accepts_defaults_and_poster_sizes() -> None:
    visualization.set_publication_style()
    assert list(plt.rcParams["figure.figsize"]) == pytest.approx([3.5, 2.8])

    visualization.set_publication_style(font_size=24, figure_width=48, figure_height=36)
    assert plt.rcParams["font.size"] == 24
    assert plt.rcParams["xtick.labelsize"] == 23
    assert list(plt.rcParams["figure.figsize"]) == pytest.approx([48, 36])

def test_set_publication_style_accepts_width_whose_derived_height_meets_minimum() -> None:
    visualization.set_publication_style(figure_width=0.125)
    assert list(plt.rcParams["figure.figsize"]) == pytest.approx([0.125, 0.1])

    visualization.set_publication_style(figure_width=1)
    assert list(plt.rcParams["figure.figsize"]) == pytest.approx([1, 0.8])
