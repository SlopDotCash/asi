"""Integer feature_scales must narrow to float32 without int32 truncation.

JAX with x64 disabled truncates int64/uint64 arrays through int32 before
the float32 conversion, so ``2**63 - 1`` silently became a scale of -1.0
(sign flipped, magnitude destroyed) and ``2**40`` became 0.  The wrapper
must convert integer scales exactly and refuse conversions it cannot
represent instead of leaking a backend exception type.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework.core.types import TimeStep
from alberta_framework.streams.synthetic import ScaledStreamWrapper


class _StubStream:
    feature_dim = 3

    def init(self, key):
        return ()

    def step(self, state, idx):
        return TimeStep(
            observation=jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32),
            target=jnp.array([0.0], dtype=jnp.float32),
        ), state


def test_int64_scale_above_int32_range_keeps_its_value():
    wrapper = ScaledStreamWrapper(
        _StubStream(), np.array([2**40, 1, 2], dtype=np.int64)
    )
    assert float(wrapper.feature_scales[0]) == float(np.float32(2**40))


def test_int64_max_scale_does_not_flip_sign():
    wrapper = ScaledStreamWrapper(
        _StubStream(), np.array([2**63 - 1, 1, 2], dtype=np.int64)
    )
    assert float(wrapper.feature_scales[0]) > 0.0
    assert float(wrapper.feature_scales[0]) == float(np.float32(2**63 - 1))


def test_uint64_max_scale_keeps_its_magnitude():
    wrapper = ScaledStreamWrapper(
        _StubStream(), np.array([2**64 - 1, 1, 2], dtype=np.uint64)
    )
    assert float(wrapper.feature_scales[0]) == float(np.float32(2**64 - 1))


@pytest.mark.parametrize(
    "scales",
    [
        [10**400, 1, 2],
        ["2.0", 1, 2],
        [None, 1, 2],
    ],
)
def test_unrepresentable_scales_raise_value_error(scales):
    with pytest.raises(ValueError, match="feature_scales"):
        ScaledStreamWrapper(_StubStream(), scales)
