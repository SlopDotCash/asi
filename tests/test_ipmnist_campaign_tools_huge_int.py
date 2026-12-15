import pytest

from alberta_framework.benchmarks.ipmnist_campaign_tools import _finite_scalar, build_frontier

HUGE = 10**400


@pytest.mark.parametrize("value", [HUGE, -HUGE])
@pytest.mark.parametrize("name", ["threshold", "created_unix", "wall_seconds", "mean_accuracy"])
def test_huge_int_scalars_raise_value_error(name, value):
    with pytest.raises(ValueError, match="must be a finite built-in number"):
        _finite_scalar(value, name=name)


@pytest.mark.parametrize("value", [HUGE, -HUGE])
def test_build_frontier_huge_int_threshold_raises_value_error(tmp_path, value):
    screen = tmp_path / "screen"
    confirm = tmp_path / "confirm"
    screen.mkdir()
    confirm.mkdir()
    with pytest.raises(ValueError, match="threshold must be a finite built-in number"):
        build_frontier(screen, confirm, threshold=value)


def test_ordinary_int_scalar_still_accepted():
    assert _finite_scalar(2, name="threshold") == 2.0
