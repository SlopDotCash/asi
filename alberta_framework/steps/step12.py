# mypy: disable-error-code="attr-defined,call-arg"
"""Public Step 12 Intelligence Amplification facade.

Step 12 of the Alberta Plan — "Prototype-IA: Intelligence Amplification" —
demonstrates that an IA agent can increase the decision-making capacity of a
*partner* agent in non-trivial ways.  The IA agent is not a standalone
autonomous system; it amplifies another agent's intelligence.

Two augmentation streams are provided:

* **Exo-cerebellum** — An online multi-output linear predictor that learns to
  anticipate future observation features.  Its prediction vector becomes an
  augmented feature channel for the partner.
* **Exo-cortex** — An OaK-based (Step 11) agent that learns from the partner's
  experience and broadcasts greedy action recommendations.  The partner can
  accept or ignore these recommendations.

At each step the IA agent returns:

* ``predictions`` — shape ``(n_demons,)`` cerebellum predictions.
* ``recommendation`` — scalar int32 cortex action recommendation.
* ``augmented_obs`` — ``concat(partner_obs, predictions)``, a drop-in
  replacement for the partner's raw observation that adds predictive context.

References:
    Sutton, Bowling, & Pilarski (2022). "The Alberta Plan for AI Research."
    Mathewson et al. (2023). "Communicative Capital." *Neural Comp. & Apps.*
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral
from typing import Any, cast

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array

from alberta_framework._seed_validation import JAX_KEY_SEED_MAX, require_jax_seed
from alberta_framework.core.intelligence_amplification import (
    ExoCerebellumConfig,
    IAAgent,
    IAArrayResult,
    IAConfig,
    IAState,
    IAUpdateResult,
    RecommendationProtocolConfig,
    RecommendationProtocolResult,
    RecommendationProtocolState,
    init_recommendation_protocol_state,
    update_recommendation_protocol,
)
from alberta_framework.core.oak import OaKConfig
from alberta_framework.core.options import STOMPConfig, SubtaskSpec
from alberta_framework.steps._float32_validation import (
    finite_real_and_float32,
)
from alberta_framework.steps._smoke_record_validation import require_step_shape


@dataclass(frozen=True)
class Step12IAConfig:
    """Configuration for the public Step 12 IA facade.

    Args:
        n_demons: Number of exo-cerebellum prediction heads.
        cerebellum_step_size: Learning rate for cerebellum weight updates.
        subtask_specs: Subtask specs for the exo-cortex OaK agent.
        observation_dim: Flat observation dimensionality.
        n_primitive_actions: Number of primitive discrete actions.
        base_step_size: Cortex base Q step-size.
        base_avg_reward_step_size: Cortex base average-reward step-size.
        option_step_size: Cortex intra-option Q step-size.
        option_gamma: Cortex option discount.
        option_planning_backups_per_step: Fixed cortex option-model planning
            backup budget per real transition. ``0`` disables planning.
        epsilon_base: Cortex exploration rate.
        utility_ema_decay: Cortex option utility EMA decay.
    """

    n_demons: int = 4
    cerebellum_step_size: float = 0.05
    subtask_specs: tuple[SubtaskSpec, ...] = ()
    observation_dim: int = 4
    n_primitive_actions: int = 2
    base_step_size: float = 0.05
    base_avg_reward_step_size: float = 0.01
    option_step_size: float = 0.05
    option_gamma: float = 0.99
    option_planning_backups_per_step: int = 0
    epsilon_base: float = 0.1
    utility_ema_decay: float = 0.99

    def __post_init__(self) -> None:
        """Reject illegal dimensions and scientific scalars, then canonicalize."""
        _validate_ia_facade_config(self)

    def to_config(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "type": "Step12IAConfig",
            "n_demons": int(self.n_demons),
            "cerebellum_step_size": float(self.cerebellum_step_size),
            "subtask_specs": [
                {
                    "feature_index": int(s.feature_index),
                    "threshold": float(s.threshold),
                    "pseudo_reward_scale": float(s.pseudo_reward_scale),
                    "max_option_steps": int(s.max_option_steps),
                }
                for s in self.subtask_specs
            ],
            "observation_dim": int(self.observation_dim),
            "n_primitive_actions": int(self.n_primitive_actions),
            "base_step_size": float(self.base_step_size),
            "base_avg_reward_step_size": float(self.base_avg_reward_step_size),
            "option_step_size": float(self.option_step_size),
            "option_gamma": float(self.option_gamma),
            "option_planning_backups_per_step": int(self.option_planning_backups_per_step),
            "epsilon_base": float(self.epsilon_base),
            "utility_ema_decay": float(self.utility_ema_decay),
        }

    @classmethod
    def from_config(cls, payload: dict[str, Any]) -> Step12IAConfig:
        """Reconstruct from :meth:`to_config` output."""
        data = _require_payload(
            payload,
            name="Step12IAConfig payload",
            allowed=_STEP12_CONFIG_FIELDS,
        )
        if type(data["type"]) is not str or data["type"] != "Step12IAConfig":
            raise ValueError("Step12IAConfig payload type must be 'Step12IAConfig'")
        specs_raw = data.pop("subtask_specs")
        if type(specs_raw) is not list:
            raise ValueError("subtask_specs payload must be an exact list")
        raw_specs = cast(list[object], specs_raw)
        _require_subtask_count(len(raw_specs))
        specs: list[SubtaskSpec] = []
        for index in range(len(raw_specs)):
            raw_spec = _require_payload(
                raw_specs[index],
                name=f"subtask_specs[{index}]",
                allowed=_SUBTASK_SPEC_FIELDS,
            )
            specs.append(
                SubtaskSpec(
                    feature_index=_require_int(
                        "feature_index", raw_spec["feature_index"], minimum=0,
                        maximum=_INT32_MAX
                    ),
                    threshold=_require_positive_real("threshold", raw_spec["threshold"]),
                    pseudo_reward_scale=_require_positive_real(
                        "pseudo_reward_scale", raw_spec["pseudo_reward_scale"]
                    ),
                    max_option_steps=_require_int(
                        "max_option_steps", raw_spec["max_option_steps"], minimum=1,
                        maximum=_INT32_MAX
                    ),
                )
            )
        data.pop("type")
        return cls(subtask_specs=tuple(specs), **data)

    def to_ia_config(self) -> IAConfig:
        """Convert to the core :class:`IAConfig`."""
        specs = self.subtask_specs
        if not specs:
            specs = (SubtaskSpec(feature_index=0),)
        stomp = STOMPConfig(
            subtask_specs=specs,
            observation_dim=self.observation_dim,
            n_primitive_actions=self.n_primitive_actions,
            base_step_size=self.base_step_size,
            base_avg_reward_step_size=self.base_avg_reward_step_size,
            option_step_size=self.option_step_size,
            option_gamma=self.option_gamma,
            option_planning_backups_per_step=self.option_planning_backups_per_step,
            epsilon_base=self.epsilon_base,
        )
        cortex = OaKConfig(stomp=stomp, utility_ema_decay=self.utility_ema_decay)
        cerebellum = ExoCerebellumConfig(
            n_demons=self.n_demons,
            obs_dim=self.observation_dim,
            step_size=self.cerebellum_step_size,
        )
        return IAConfig(cerebellum=cerebellum, cortex=cortex)


_INT32_MAX = 2**31 - 1
_MAX_SUBTASK_SPECS = 4_096
_MAX_PLANNING_BACKUPS_PER_STEP = 4_096
_STEP12_CONFIG_FIELDS = frozenset(
    {
        "type",
        "n_demons",
        "cerebellum_step_size",
        "subtask_specs",
        "observation_dim",
        "n_primitive_actions",
        "base_step_size",
        "base_avg_reward_step_size",
        "option_step_size",
        "option_gamma",
        "option_planning_backups_per_step",
        "epsilon_base",
        "utility_ema_decay",
    }
)
_SUBTASK_SPEC_FIELDS = frozenset(
    {"feature_index", "threshold", "pseudo_reward_scale", "max_option_steps"}
)
_ACTUAL_INT_TYPES = frozenset({int, *(np.dtype(code).type for code in "bBhHiIlLqQpP")})


def _require_payload(
    value: object,
    *,
    name: str,
    allowed: frozenset[str],
) -> dict[str, Any]:
    """Copy one exact record after checking its complete fixed schema."""
    if type(value) is not dict:
        raise ValueError(f"{name} must be an exact dictionary")
    raw = cast(dict[object, object], value)
    if any(type(key) is not str for key in raw):
        raise ValueError(f"{name} keys must be exact strings")
    keys = cast(set[str], set(raw))
    if keys != allowed:
        raise ValueError(f"{name} fields do not match the schema")
    return cast(dict[str, Any], dict(raw))


def _require_subtask_count(count: int) -> None:
    if count > _MAX_SUBTASK_SPECS:
        raise ValueError(
            f"subtask_specs must contain at most {_MAX_SUBTASK_SPECS} values"
        )


def _checked_product(name: str, *factors: int) -> int:
    product = 1
    for factor in factors:
        if factor < 0 or (factor != 0 and product > _INT32_MAX // factor):
            raise ValueError(f"derived {name} must fit signed int32")
        product *= factor
    return product


def _checked_sum(name: str, *terms: int) -> int:
    total = 0
    for term in terms:
        if term < 0 or term > _INT32_MAX - total:
            raise ValueError(f"derived {name} must fit signed int32")
        total += term
    return total


def _preflight_step12_agent_resources(config: Step12IAConfig) -> None:
    augmented_dim = _checked_sum(
        "Step 12 augmented observation dimension",
        config.observation_dim,
        config.n_demons,
    )
    weights = _checked_product(
        "Step 12 cerebellum weight count",
        config.n_demons,
        config.observation_dim,
    )
    _checked_sum(
        "Step 12 direct agent bytes",
        _checked_product("Step 12 cerebellum weight bytes", 4, weights),
        _checked_product("Step 12 demon index bytes", 4, config.n_demons),
        _checked_product("Step 12 augmented row bytes", 4, augmented_dim),
    )


def _preflight_step12_smoke_resources(
    config: Step12IAConfig,
    steps: int,
) -> None:
    observation_rows = _checked_sum("Step 12 observation row count", steps, 1)
    observations = _checked_product(
        "Step 12 observation count", observation_rows, config.observation_dim
    )
    demon_outputs = _checked_product(
        "Step 12 demon output count", steps, config.n_demons
    )
    augmented_outputs = _checked_product(
        "Step 12 augmented output count",
        steps,
        _checked_sum(
            "Step 12 augmented observation dimension",
            config.observation_dim,
            config.n_demons,
        ),
    )
    _checked_sum(
        "Step 12 smoke array bytes",
        _checked_product("Step 12 observation bytes", 4, observations),
        _checked_product("Step 12 reward bytes", 4, steps),
        _checked_product("Step 12 demon output bytes", 8, demon_outputs),
        _checked_product("Step 12 augmented output bytes", 4, augmented_outputs),
        # recommendation + TD error + two two-word clocks
        _checked_product("Step 12 scalar and clock output bytes", 24, steps),
        # Eight one-byte transaction-validity arrays.
        _checked_product("Step 12 validity output bytes", 8, steps),
    )


def _require_unit_interval(name: str, value: object) -> float:
    real, numerator, denominator, narrowed = finite_real_and_float32(name, value)
    if (
        real < 0.0
        or not real <= 1.0
        or numerator < 0
        or numerator > denominator
        or narrowed < 0.0
        or not narrowed <= 1.0
    ):
        raise ValueError(f"{name} must be in [0, 1]")
    return float(narrowed)


def _require_nonnegative_real(name: str, value: object) -> float:
    real, numerator, _, narrowed = finite_real_and_float32(name, value)
    if real < 0.0 or numerator < 0 or narrowed < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return float(narrowed)


def _require_positive_real(name: str, value: object) -> float:
    real, numerator, _, narrowed = finite_real_and_float32(name, value)
    if real <= 0.0 or numerator <= 0 or narrowed <= 0.0:
        raise ValueError(f"{name} must be positive")
    return float(narrowed)


def _require_real_scalar(name: str, value: object) -> float:
    _, _, _, narrowed = finite_real_and_float32(name, value)
    return float(narrowed)


def _require_int(
    name: str,
    value: object,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    actual_type = type(value)
    if actual_type not in _ACTUAL_INT_TYPES:
        raise ValueError(f"{name} must be an integer")
    number = int(cast(Integral, value))
    if minimum is not None and number < minimum:
        if minimum == 1:
            raise ValueError(f"{name} must be positive")
        if minimum == 0:
            raise ValueError(f"{name} must be non-negative")
        raise ValueError(f"{name} must be >= {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return number


def _require_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a boolean")
    return value


def _validate_ia_facade_config(config: Step12IAConfig) -> None:
    if type(config) is not Step12IAConfig:
        raise TypeError("config must be an exact Step12IAConfig")
    n_demons = _require_int("n_demons", config.n_demons, minimum=1, maximum=_INT32_MAX)
    observation_dim = _require_int(
        "observation_dim",
        config.observation_dim,
        minimum=1,
        maximum=_INT32_MAX,
    )
    n_primitive_actions = _require_int(
        "n_primitive_actions",
        config.n_primitive_actions,
        minimum=1,
        maximum=_INT32_MAX,
    )
    option_planning_backups_per_step = _require_int(
        "option_planning_backups_per_step",
        config.option_planning_backups_per_step,
        minimum=0,
        maximum=_MAX_PLANNING_BACKUPS_PER_STEP,
    )
    if type(config.subtask_specs) is not tuple:
        raise ValueError("subtask_specs must be a tuple of SubtaskSpec")
    _require_subtask_count(len(config.subtask_specs))
    canonical_specs: list[SubtaskSpec] = []
    for spec in config.subtask_specs:
        if type(spec) is not SubtaskSpec:
            raise ValueError("subtask_specs must contain SubtaskSpec values")
        feature_index = _require_int(
            "feature_index",
            spec.feature_index,
            minimum=0,
            maximum=_INT32_MAX,
        )
        if feature_index >= observation_dim:
            raise ValueError("feature_index must be < observation_dim")
        threshold = _require_positive_real("threshold", spec.threshold)
        pseudo_reward_scale = _require_positive_real(
            "pseudo_reward_scale",
            spec.pseudo_reward_scale,
        )
        max_option_steps = _require_int(
            "max_option_steps",
            spec.max_option_steps,
            minimum=1,
            maximum=_INT32_MAX,
        )
        canonical_specs.append(
            SubtaskSpec(
                feature_index=feature_index,
                threshold=threshold,
                pseudo_reward_scale=pseudo_reward_scale,
                max_option_steps=max_option_steps,
            )
        )
    cerebellum_step_size = _require_positive_real(
        "cerebellum_step_size",
        config.cerebellum_step_size,
    )
    base_step_size = _require_nonnegative_real("base_step_size", config.base_step_size)
    base_avg_reward_step_size = _require_nonnegative_real(
        "base_avg_reward_step_size",
        config.base_avg_reward_step_size,
    )
    option_step_size = _require_nonnegative_real(
        "option_step_size",
        config.option_step_size,
    )
    option_gamma = _require_unit_interval("option_gamma", config.option_gamma)
    epsilon_base = _require_unit_interval("epsilon_base", config.epsilon_base)
    utility_ema_decay = _require_unit_interval(
        "utility_ema_decay",
        config.utility_ema_decay,
    )
    object.__setattr__(config, "n_demons", n_demons)
    object.__setattr__(config, "subtask_specs", tuple(canonical_specs))
    object.__setattr__(config, "observation_dim", observation_dim)
    object.__setattr__(config, "n_primitive_actions", n_primitive_actions)
    object.__setattr__(config, "cerebellum_step_size", cerebellum_step_size)
    object.__setattr__(config, "base_step_size", base_step_size)
    object.__setattr__(config, "base_avg_reward_step_size", base_avg_reward_step_size)
    object.__setattr__(config, "option_step_size", option_step_size)
    object.__setattr__(config, "option_gamma", option_gamma)
    object.__setattr__(
        config,
        "option_planning_backups_per_step",
        option_planning_backups_per_step,
    )
    object.__setattr__(config, "epsilon_base", epsilon_base)
    object.__setattr__(config, "utility_ema_decay", utility_ema_decay)
    _preflight_step12_agent_resources(config)
    # Constructing the nested configs is allocation-free and applies their
    # exact derived STOMP/OaK resource formulas at this facade boundary.
    config.to_ia_config()


# The agent-config projection carries one five-node dict per subtask spec
# (up to _MAX_SUBTASK_SPECS of them) inside the cortex STOMP frame plus
# the cerebellum/OaK/IA wrappers, so the closed-JSON walk budget is sized
# to that worst legitimate projection while still stopping a
# shared-subtree payload from expanding exponentially before the
# projection comparison.
_MAX_AGENT_CONFIG_NODES = 6 * _MAX_SUBTASK_SPECS + 128


def _require_closed_json_object(name: str, value: object) -> dict[str, Any]:
    """Require an acyclic tree of exact built-in JSON identities."""
    if type(value) is not dict:
        raise ValueError(f"{name} must be an actual dict")
    active_containers: set[int] = set()
    stack: list[tuple[bool, object]] = [(True, value)]
    nodes = 0
    while stack:
        entering, item = stack.pop()
        if not entering:
            active_containers.remove(id(item))
            continue
        nodes += 1
        if nodes > _MAX_AGENT_CONFIG_NODES:
            raise ValueError(f"{name} exceeds the agent config node limit")
        if type(item) is dict:
            identity = id(item)
            if identity in active_containers:
                raise ValueError(f"{name} must be an acyclic JSON object")
            active_containers.add(identity)
            mapping = cast(dict[object, object], item)
            if any(type(key) is not str for key in mapping):
                raise ValueError(f"{name} keys must be exact strings")
            stack.append((False, item))
            stack.extend((True, child) for child in mapping.values())
        elif type(item) is list:
            identity = id(item)
            if identity in active_containers:
                raise ValueError(f"{name} must be an acyclic JSON object")
            active_containers.add(identity)
            stack.append((False, item))
            stack.extend((True, child) for child in cast(list[object], item))
        elif item is None or type(item) in (str, bool, int):
            continue
        elif type(item) is float:
            if not math.isfinite(item):
                raise ValueError(f"{name} floats must be finite")
        else:
            raise ValueError(f"{name} must contain only exact JSON identities")
    return cast(dict[str, Any], value)


def _exact_json_matches(actual: object, expected: object) -> bool:
    """Compare exact JSON identities without bool/int or signed-zero aliases."""
    stack: list[tuple[object, object]] = [(actual, expected)]
    while stack:
        left, right = stack.pop()
        if type(left) is not type(right):
            return False
        if type(left) is dict:
            left_mapping = cast(dict[str, object], left)
            right_mapping = cast(dict[str, object], right)
            if set(left_mapping) != set(right_mapping):
                return False
            stack.extend(
                (left_mapping[key], right_mapping[key]) for key in right_mapping
            )
        elif type(left) is list:
            left_list = cast(list[object], left)
            right_list = cast(list[object], right)
            if len(left_list) != len(right_list):
                return False
            stack.extend(zip(left_list, right_list, strict=True))
        elif type(left) is float:
            left_float = cast(float, left)
            right_float = cast(float, right)
            if left_float != right_float or math.copysign(1.0, left_float) != math.copysign(
                1.0, right_float
            ):
                return False
        elif left != right:
            return False
    return True


def _validated_agent_config(
    config: Step12IAConfig,
    value: object,
) -> dict[str, Any]:
    """Bind the recorded agent identity to the record's own config.

    The closed-JSON walk runs first so hostile leaves never reach an
    equality hook; its node budget also stops a shared-subtree payload
    from expanding exponentially before the projection comparison.  The
    fresh projection is stored, so later mutation of the caller's dict
    cannot rewrite the frozen record.
    """
    _require_closed_json_object("agent_config", value)
    expected = config.to_ia_config().to_config()
    if not _exact_json_matches(value, expected):
        raise ValueError(
            "agent_config must match the exact Step12IAConfig projection"
        )
    return expected


@dataclass(frozen=True)
class Step12SmokeResult:
    """Summary returned by :func:`run_step12_smoke`."""

    config: Step12IAConfig
    steps: int
    seed: int
    predictions_shape: tuple[int, ...]
    cerebellum_errors_shape: tuple[int, ...]
    recommendations_shape: tuple[int, ...]
    augmented_obs_shape: tuple[int, ...]
    cortex_td_errors_shape: tuple[int, ...]
    finite: bool
    agent_config: dict[str, Any]

    def __post_init__(self) -> None:
        if type(self.config) is not Step12IAConfig:
            raise TypeError("config must be an exact Step12IAConfig")
        if type(self.agent_config) is not dict:
            raise TypeError("agent_config must be an exact dictionary")
        object.__setattr__(
            self, "steps", _require_int("steps", self.steps, minimum=1, maximum=_INT32_MAX)
        )
        object.__setattr__(self, "seed", require_jax_seed(self.seed, name="seed"))
        for name in (
            "predictions_shape",
            "cerebellum_errors_shape",
            "recommendations_shape",
            "augmented_obs_shape",
            "cortex_td_errors_shape",
        ):
            object.__setattr__(
                self,
                name,
                require_step_shape(name, getattr(self, name), steps=self.steps),
            )
        object.__setattr__(self, "finite", _require_bool("finite", self.finite))
        if self.predictions_shape != (self.steps, self.config.n_demons):
            raise ValueError(
                "predictions_shape must be exactly (steps, n_demons)"
            )
        if self.cerebellum_errors_shape != (self.steps, self.config.n_demons):
            raise ValueError(
                "cerebellum_errors_shape must be exactly (steps, n_demons)"
            )
        if self.recommendations_shape != (self.steps,):
            raise ValueError("recommendations_shape must be exactly (steps,)")
        if self.augmented_obs_shape != (
            self.steps,
            self.config.observation_dim + self.config.n_demons,
        ):
            raise ValueError(
                "augmented_obs_shape must be exactly "
                "(steps, observation_dim + n_demons)"
            )
        if self.cortex_td_errors_shape != (self.steps,):
            raise ValueError("cortex_td_errors_shape must be exactly (steps,)")
        object.__setattr__(
            self,
            "agent_config",
            _validated_agent_config(self.config, self.agent_config),
        )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "config": self.config.to_config(),
            "steps": self.steps,
            "seed": self.seed,
            "predictions_shape": list(self.predictions_shape),
            "cerebellum_errors_shape": list(self.cerebellum_errors_shape),
            "recommendations_shape": list(self.recommendations_shape),
            "augmented_obs_shape": list(self.augmented_obs_shape),
            "cortex_td_errors_shape": list(self.cortex_td_errors_shape),
            "finite": self.finite,
            # Fresh projection: mutating the returned dict must not
            # rewrite the frozen record.
            "agent_config": self.config.to_ia_config().to_config(),
        }


def make_step12_ia_agent(config: Step12IAConfig | None = None) -> IAAgent:
    """Create an :class:`IAAgent` from a :class:`Step12IAConfig`.

    Args:
        config: Step 12 configuration.  Defaults to 4 cerebellum demons and
            one cortex subtask on feature 0.

    Returns:
        Initialised :class:`IAAgent`.
    """
    if config is None:
        config = Step12IAConfig()
    elif type(config) is not Step12IAConfig:
        raise TypeError("config must be an exact Step12IAConfig")
    _preflight_step12_agent_resources(config)
    return IAAgent(config.to_ia_config())


def init_step12_state(
    agent: IAAgent,
    *,
    key: Array,
    initial_observation: Array,
) -> IAState:
    """Initialise and prime the Step 12 IA state.

    Args:
        agent: The :class:`IAAgent` to initialise.
        key: JAX PRNG key.
        initial_observation: First real observation from the environment.

    Returns:
        Primed :class:`IAState`.
    """
    init_key, _ = jr.split(key)
    state = agent.init(init_key)
    obs = jnp.asarray(initial_observation, dtype=jnp.float32)
    return agent.start(state, obs)


def step12_update(
    agent: IAAgent,
    state: IAState,
    partner_obs: Array,
    partner_reward: Array,
    partner_next_obs: Array,
) -> IAUpdateResult:
    """Run one IA step from partner experience.

    Args:
        agent: The IA agent.
        state: Current IA state.
        partner_obs: Partner's current observation.
        partner_reward: Partner's received reward.
        partner_next_obs: Partner's next observation.

    Returns:
        :class:`IAUpdateResult` with predictions, recommendation, and
        augmented observation.
    """
    return agent.update(state, partner_obs, partner_reward, partner_next_obs)


def _has_trusted_array_type(value: object) -> bool:
    actual_type = type(value)
    return (
        actual_type is np.ndarray
        or issubclass(
            actual_type,
            (
                jax.Array,
                jax.core.Tracer,
                jax.ShapeDtypeStruct,
                jax.core.ShapedArray,
            ),
        )
    )


def _trusted_array(
    name: str,
    value: object,
    *,
    shape: tuple[int, ...],
    dtype: Any,
) -> Array:
    """Validate static array metadata without dispatching on hostile objects."""
    if not _has_trusted_array_type(value):
        raise TypeError(f"{name} must be a trusted array")
    trusted = cast(Array, value)
    try:
        actual_shape = tuple(trusted.shape)
        actual_dtype = np.dtype(trusted.dtype)
    except (AttributeError, TypeError, ValueError) as error:
        raise TypeError(f"{name} must expose trusted shape and dtype metadata") from error
    if actual_shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if actual_dtype != np.dtype(dtype):
        raise TypeError(f"{name} must have dtype {np.dtype(dtype)}")
    return trusted


def run_step12_scan(
    agent: IAAgent,
    state: IAState,
    partner_obs: Array,
    partner_rewards: Array,
    partner_next_obs: Array,
) -> IAArrayResult:
    """Run the IA agent over pre-collected partner transition arrays.

    Args:
        agent: The IA agent.
        state: Starting IA state.
        partner_obs: Shape ``(T, obs_dim)`` partner observations.
        partner_rewards: Shape ``(T,)`` partner rewards.
        partner_next_obs: Shape ``(T, obs_dim)`` partner next observations.

    Returns:
        :class:`IAArrayResult` with per-step diagnostics.
    """
    if type(agent) is not IAAgent:
        raise TypeError("agent must be an exact IAAgent")
    if type(state) is not IAState:
        raise TypeError("state must be an exact IAState")

    if not _has_trusted_array_type(partner_rewards):
        raise TypeError("partner_rewards must be a trusted array")
    try:
        steps = int(partner_rewards.shape[0])
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise TypeError("partner_rewards must expose trusted shape metadata") from error
    if not 1 <= steps <= _INT32_MAX:
        raise ValueError("partner_rewards must contain between 1 and signed-int32 steps")

    obs_dim = agent.config.cerebellum.obs_dim
    checked_partner_obs = _trusted_array(
        "partner_obs", partner_obs, shape=(steps, obs_dim), dtype=jnp.float32
    )
    checked_partner_rewards = _trusted_array(
        "partner_rewards", partner_rewards, shape=(steps,), dtype=jnp.float32
    )
    checked_partner_next_obs = _trusted_array(
        "partner_next_obs", partner_next_obs, shape=(steps, obs_dim), dtype=jnp.float32
    )
    result = agent.scan(
        state,
        checked_partner_obs,
        checked_partner_rewards,
        checked_partner_next_obs,
    )
    restored_learner = result.state.cortex_state.stomp_state.base_learner_state.replace(
        birth_timestamp=state.cortex_state.stomp_state.base_learner_state.birth_timestamp,
        uptime_s=state.cortex_state.stomp_state.base_learner_state.uptime_s,
    )
    restored_cortex = result.state.cortex_state.replace(
        stomp_state=result.state.cortex_state.stomp_state.replace(
            base_learner_state=restored_learner,
        ),
    )
    return cast(
        IAArrayResult,
        result.replace(
            state=result.state.replace(cortex_state=restored_cortex),
        ),
    )


def run_step12_smoke(
    config: Step12IAConfig | None = None,
    *,
    steps: int = 64,
    seed: int = 0,
) -> Step12SmokeResult:
    """Run a deterministic Step 12 IA integration probe.

    Args:
        config: Step 12 configuration.  Defaults to 4 cerebellum demons,
            one cortex subtask on feature 0.
        steps: Number of transition steps to run.
        seed: PRNG seed for reproducibility.

    Returns:
        :class:`Step12SmokeResult` with shape/fineness summary.
    """
    steps = _require_int("steps", steps, minimum=1, maximum=_INT32_MAX)
    seed = _require_int("seed", seed, minimum=0, maximum=JAX_KEY_SEED_MAX)

    if config is None:
        cfg = Step12IAConfig()
    elif type(config) is Step12IAConfig:
        cfg = config
    else:
        raise TypeError("config must be an exact Step12IAConfig")
    _preflight_step12_agent_resources(cfg)
    _preflight_step12_smoke_resources(cfg, steps)
    agent = make_step12_ia_agent(cfg)
    obs_dim = cfg.observation_dim

    data_key, state_key = jr.split(jr.key(seed, impl="threefry2x32"))
    observations = jr.normal(data_key, (steps + 1, obs_dim), dtype=jnp.float32)
    rewards = jnp.tanh(observations[1:, 0])

    state = init_step12_state(agent, key=state_key, initial_observation=observations[0])
    result = run_step12_scan(
        agent,
        state,
        observations[:-1],
        rewards,
        observations[1:],
    )
    result.cortex_td_errors.block_until_ready()

    finite = bool(
        jnp.all(jnp.isfinite(result.predictions))
        & jnp.all(jnp.isfinite(result.cerebellum_errors))
        & jnp.all(jnp.isfinite(result.cortex_td_errors))
        & jnp.all(jnp.isfinite(result.augmented_obs))
        & jnp.all(result.recommendations >= 0)
        & jnp.all(result.recommendations < cfg.n_primitive_actions)
        & jnp.all(result.updates_applied)
    )

    return Step12SmokeResult(
        config=cfg,
        steps=steps,
        seed=seed,
        predictions_shape=tuple(int(d) for d in result.predictions.shape),
        cerebellum_errors_shape=tuple(int(d) for d in result.cerebellum_errors.shape),
        recommendations_shape=tuple(int(d) for d in result.recommendations.shape),
        augmented_obs_shape=tuple(int(d) for d in result.augmented_obs.shape),
        cortex_td_errors_shape=tuple(int(d) for d in result.cortex_td_errors.shape),
        finite=finite,
        agent_config=agent.to_config(),
    )


__all__ = [
    "RecommendationProtocolConfig",
    "RecommendationProtocolResult",
    "RecommendationProtocolState",
    "Step12IAConfig",
    "Step12SmokeResult",
    "init_step12_state",
    "init_recommendation_protocol_state",
    "make_step12_ia_agent",
    "run_step12_scan",
    "run_step12_smoke",
    "step12_update",
    "update_recommendation_protocol",
]
