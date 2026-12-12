"""Wrong-object gates for the remaining ``measure_*_state_nbytes`` helpers.

The intelligence-amplification and interaction-feature helpers summed
array leaves over any PyTree (``None`` reported ``0`` bytes, a dict of
arrays was counted as state), while the OaK/STOMP helpers dereferenced
state fields off any object and leaked bare ``AttributeError``.
"""

import jax.numpy as jnp
import pytest

from alberta_framework.core.intelligence_amplification import (
    init_recommendation_protocol_state,
    measure_exo_cerebellum_state_nbytes,
    measure_ia_state_nbytes,
    measure_ia_wrapper_state_nbytes,
    measure_recommendation_protocol_state_nbytes,
)
from alberta_framework.core.interaction_features import (
    measure_interaction_feature_state_nbytes,
)
from alberta_framework.core.oak import (
    measure_oak_state_nbytes,
    measure_oak_wrapper_state_nbytes,
)
from alberta_framework.core.options import (
    measure_stomp_state_nbytes,
    measure_stomp_wrapper_state_nbytes,
)

MEASURERS = [
    measure_exo_cerebellum_state_nbytes,
    measure_ia_state_nbytes,
    measure_ia_wrapper_state_nbytes,
    measure_recommendation_protocol_state_nbytes,
    measure_interaction_feature_state_nbytes,
    measure_oak_state_nbytes,
    measure_oak_wrapper_state_nbytes,
    measure_stomp_state_nbytes,
    measure_stomp_wrapper_state_nbytes,
]


@pytest.mark.parametrize("measure", MEASURERS)
@pytest.mark.parametrize("state", [None, {"a": jnp.ones(3)}, "x"])
def test_measure_nbytes_rejects_non_state(measure, state):
    with pytest.raises(ValueError, match="state"):
        measure(state)


def test_measure_recommendation_protocol_valid_unchanged():
    assert measure_recommendation_protocol_state_nbytes(
        init_recommendation_protocol_state()
    ) == 40
