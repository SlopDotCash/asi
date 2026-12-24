"""Regression tests for the float32 exponential range of ``log_sigma``.

``sigma = exp(log_sigma)`` is evaluated in float32, so a configured
log-sigma whose exponential overflows to infinity or underflows below the
normal float32 range can never produce a usable Gaussian policy: sampling
yields a non-finite action and the score divides by an infinite or zero
sigma. Such configs must be refused at construction.
"""

import pytest

from alberta_framework.core.actor_critic import ContinuousActorCriticConfig


@pytest.mark.parametrize(
    ("field", "value"),
    [
        # exp(100) ~= 2.69e43, above float32 max ~= 3.40e38: sigma is inf.
        ("log_sigma_init", 100.0),
        ("log_sigma_max", 100.0),
        # exp(-200) ~= 1.38e-87, far below float32 tiny ~= 1.18e-38: sigma is 0.
        ("log_sigma_init", -200.0),
        ("log_sigma_min", -200.0),
        # Just outside the normal-sigma range on both ends.
        ("log_sigma_max", 88.73),
        ("log_sigma_min", -87.34),
    ],
)
def test_log_sigma_outside_float32_exp_range_is_rejected(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        ContinuousActorCriticConfig(action_dim=1, **{field: value})  # type: ignore[arg-type]


def test_log_sigma_inside_float32_exp_range_is_accepted() -> None:
    # Defaults, the wide values the existing suite exercises, and values just
    # inside the normal-sigma range all remain legal and stored unchanged.
    default = ContinuousActorCriticConfig(action_dim=1)
    assert default.log_sigma_init == -0.5

    wide = ContinuousActorCriticConfig(
        action_dim=1, log_sigma_init=-85.0, log_sigma_min=-86.0, log_sigma_max=88.0
    )
    assert wide.log_sigma_init == -85.0
    assert wide.log_sigma_min == -86.0
    assert wide.log_sigma_max == 88.0

    edge = ContinuousActorCriticConfig(
        action_dim=1, log_sigma_init=0.0, log_sigma_min=-87.33, log_sigma_max=88.72
    )
    assert edge.log_sigma_min == -87.33
    assert edge.log_sigma_max == 88.72
