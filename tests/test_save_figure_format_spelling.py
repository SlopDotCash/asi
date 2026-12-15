import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402
import pytest  # noqa: E402

from alberta_framework.utils import visualization  # noqa: E402


def test_uppercase_and_dotted_formats_save_as_the_format_they_name(tmp_path):
    fig = plt.figure()
    try:
        saved = visualization.save_figure(
            fig, tmp_path / "curve", formats=["PNG", ".pdf"]
        )
    finally:
        plt.close(fig)
    assert saved == [tmp_path / "curve.png", tmp_path / "curve.pdf"]
    assert all(path.stat().st_size > 0 for path in saved)


def test_the_same_format_in_two_spellings_is_a_duplicate(tmp_path):
    fig = plt.figure()
    try:
        with pytest.raises(ValueError, match="duplicate"):
            visualization.save_figure(fig, tmp_path / "curve", formats=["PNG", "png"])
    finally:
        plt.close(fig)
