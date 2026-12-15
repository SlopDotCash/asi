import pytest

from alberta_framework.utils.visualization import set_publication_style

HUGE = 10**400


@pytest.mark.parametrize("kwargs", [{"font_size": HUGE}, {"font_size": -HUGE}, {"figure_width": HUGE}, {"figure_height": HUGE}])
def test_huge_int_style_scalars_raise_value_error(kwargs):
    with pytest.raises(ValueError, match="must be a finite positive number"):
        set_publication_style(**kwargs)
