"""Hostile negative-zero gates for causal-map state and config validation.

The producer can never emit -0.0 for ``reward_sum`` (it starts at +0.0 and
only adds an observed reward or +0.0) or ``respawn_exact_m2`` (a
``jnp.maximum(..., 0.0)`` plus a non-negative centering term), and a config
field spelled -0.0 scores identically to +0.0 while serializing to
different canonical bytes. These tests pin the refusal of the state
respelling and the canonicalization of the config respelling.
"""

from __future__ import annotations

import json
import math

import jax.numpy as jnp
import pytest

from alberta_framework.benchmarks.causal_map_forager import (
    CausalMapForagerConfig,
    causal_map_start,
    causal_map_state_from_dict,
    causal_map_state_to_dict,
    validate_causal_map_state,
)

pytestmark = pytest.mark.unit

_NEG_ZERO_FIELDS = (
    "optimistic_unknown_reward",
    "negative_reward_threshold",
    "reverse_action_penalty",
    "visit_penalty",
    "retry_penalty",
    "exploration_probability",
)


def _observation() -> jnp.ndarray:
    image = jnp.zeros((9, 9, 3), dtype=jnp.float32)
    return image.at[4, 4, 1].set(1.0)


def _valid_payload(config: CausalMapForagerConfig) -> dict[str, object]:
    state, _ = causal_map_start(_observation(), config, 19)
    return causal_map_state_to_dict(state, config)


class TestStateNegativeZero:
    def test_valid_payload_round_trips(self) -> None:
        config = CausalMapForagerConfig()
        payload = _valid_payload(config)
        causal_map_state_from_dict(payload, config)

    @pytest.mark.parametrize("field", ["reward_sum", "respawn_exact_m2"])
    def test_serialized_negative_zero_is_refused(self, field: str) -> None:
        config = CausalMapForagerConfig()
        payload = _valid_payload(config)
        fields = payload["fields"]
        assert isinstance(fields, dict)
        fields[field][0] = -0.0
        # The respelling really does change the canonical bytes.
        assert json.dumps(fields[field][0]) == "-0.0"
        with pytest.raises(ValueError, match="must not contain negative zero"):
            causal_map_state_from_dict(payload, config)

    @pytest.mark.parametrize("field", ["reward_sum", "respawn_exact_m2"])
    def test_in_memory_negative_zero_is_refused(self, field: str) -> None:
        config = CausalMapForagerConfig()
        state, _ = causal_map_start(_observation(), config, 19)
        forged = state._replace(
            **{field: getattr(state, field).at[0].set(jnp.float32(-0.0))}
        )
        with pytest.raises(ValueError, match="must not contain negative zero"):
            validate_causal_map_state(forged, config)

    def test_positive_zero_still_validates(self) -> None:
        config = CausalMapForagerConfig()
        state, _ = causal_map_start(_observation(), config, 19)
        validate_causal_map_state(state, config)


class TestConfigNegativeZero:
    @pytest.mark.parametrize("field", _NEG_ZERO_FIELDS)
    def test_negative_zero_canonicalizes_to_positive_zero(self, field: str) -> None:
        config = CausalMapForagerConfig(**{field: -0.0})
        value = getattr(config, field)
        assert value == 0.0
        assert math.copysign(1.0, value) > 0.0

    @pytest.mark.parametrize("field", _NEG_ZERO_FIELDS)
    def test_fingerprint_is_spelling_invariant(self, field: str) -> None:
        negative = CausalMapForagerConfig(**{field: -0.0})
        positive = CausalMapForagerConfig(**{field: 0.0})
        assert negative.fingerprint() == positive.fingerprint()
        assert negative.to_dict() == positive.to_dict()

    def test_nonzero_fields_are_untouched(self) -> None:
        config = CausalMapForagerConfig(visit_penalty=0.25, retry_penalty=1e-30)
        assert config.visit_penalty == 0.25
        assert config.retry_penalty == 1e-30

    def test_round_trip_is_stable(self) -> None:
        config = CausalMapForagerConfig(visit_penalty=-0.0, exploration_probability=-0.0)
        restored = CausalMapForagerConfig.from_dict(config.to_dict())
        assert restored.fingerprint() == config.fingerprint()
