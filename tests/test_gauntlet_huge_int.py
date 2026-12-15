import pytest

from alberta_framework.streams.gauntlet import GauntletConfig

HUGE = 10**400
FIELDS = ["noise_std", "feature_std", "scale_factor", "drift_rate", "context_noise_std"]


@pytest.mark.parametrize("value", [HUGE, -HUGE])
@pytest.mark.parametrize("field", FIELDS)
def test_huge_int_config_scalars_raise_value_error(field, value):
    with pytest.raises(ValueError, match="must be finite"):
        GauntletConfig(**{field: value})


def test_ordinary_int_config_scalar_still_accepted():
    assert GauntletConfig(noise_std=1).noise_std == 1
