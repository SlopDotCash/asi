"""save_figure must refuse trailing-dot base names instead of doubling the dot."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from alberta_framework.utils import visualization  # noqa: E402

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ["curve.", "..", "..."])
def test_save_figure_rejects_trailing_dot_base_name(tmp_path: Path, name: str) -> None:
    fig = plt.figure()
    try:
        with pytest.raises(ValueError, match="without an extension"):
            visualization.save_figure(fig, tmp_path / name, formats=["png"])
    finally:
        plt.close(fig)
    assert list(tmp_path.iterdir()) == []


def test_save_figure_still_writes_plain_base_name(tmp_path: Path) -> None:
    fig = plt.figure()
    try:
        saved = visualization.save_figure(fig, tmp_path / "curve", formats=["png"])
    finally:
        plt.close(fig)
    assert saved == [tmp_path / "curve.png"]
    assert saved[0].stat().st_size > 0
