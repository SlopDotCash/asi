"""Wrong-object gates for the ``measure_*_state_nbytes`` helpers.

Each helper summed array leaves over any PyTree, so ``None``/``"x"``
reported ``0`` persistent bytes and an arbitrary dict of arrays was
counted as learner state — a wrong-object call produced a plausible
resource total instead of failing closed.
"""

import jax.numpy as jnp
import pytest

from alberta_framework.core.average_reward import (
    measure_differential_sarsa_state_nbytes,
)
from alberta_framework.core.canonical_upgd import (
    measure_alberta_adaupgd_state_nbytes,
    measure_official_adaupgd_state_nbytes,
)
from alberta_framework.core.normalizers import (
    EMANormalizer,
    measure_normalizer_state_nbytes,
)

MEASURERS = [
    measure_normalizer_state_nbytes,
    measure_differential_sarsa_state_nbytes,
    measure_alberta_adaupgd_state_nbytes,
    measure_official_adaupgd_state_nbytes,
]


@pytest.mark.parametrize("measure", MEASURERS)
@pytest.mark.parametrize("state", [None, {"a": jnp.ones(3)}, "x", 5, [jnp.ones(2)]])
def test_measure_nbytes_rejects_non_state(measure, state):
    with pytest.raises(ValueError, match="state"):
        measure(state)


def test_measure_normalizer_state_nbytes_valid_unchanged():
    assert measure_normalizer_state_nbytes(EMANormalizer().init(4)) == 48
