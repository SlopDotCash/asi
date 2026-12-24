import pytest

from alberta_framework.core.intentional_td import IntentionalTDConfig

HUGE = 10**400


@pytest.mark.parametrize("field", ["eta", "gamma", "lamda", "beta2", "beta_clip", "clip_mult"])
@pytest.mark.parametrize("value", [HUGE, -HUGE])
def test_huge_int_scalars_raise_value_error(field, value):
    with pytest.raises(ValueError, match="must be a finite number"):
        IntentionalTDConfig(**{field: value})


def test_ordinary_int_scalars_still_accepted():
    config = IntentionalTDConfig(eta=1, gamma=0, lamda=0, clip_mult=20)
    assert config.eta == 1.0
    assert config.gamma == 0
