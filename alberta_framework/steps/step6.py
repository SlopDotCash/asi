# mypy: disable-error-code="call-arg"
"""Public Step 6 average-reward control facade (Control II).

Step 6 of the Alberta Plan is continuing control: the agent maximizes the
long-run reward *rate* rather than a discounted or episodic return.  The
agent behind this facade is the linear differential SARSA learner in
:mod:`alberta_framework.core.average_reward` — epsilon-greedy over
action-values learned relative to an online reward-rate estimate
(``td_error = reward - average_reward + q(s', a') - q(s, a)``).  As in Step 5
prediction, the reward-rate estimate is updated from the same TD error with a
smaller step-size than the action-values, since it enters every TD target.

References:
    Wan, Naik, & Sutton (2021). "Learning and Planning in Average-Reward
        Markov Decision Processes."
    Sutton & Barto (2018). "Reinforcement Learning: An Introduction," §10.3.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from numbers import Integral
from typing import Any, cast

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array

from alberta_framework._seed_validation import require_jax_seed
from alberta_framework.core.average_reward import (
    DifferentialSARSAAgent,
    DifferentialSARSAArrayResult,
    DifferentialSARSAConfig,
    DifferentialSARSAState,
    DifferentialSARSAUpdateResult,
    run_differential_sarsa_from_arrays,
)
from alberta_framework.steps._float32_validation import finite_real_and_float32
from alberta_framework.steps._smoke_record_validation import require_step_shape

_INT32_MAX = 2**31 - 1
_ACTUAL_INT_TYPES = (int, *(np.dtype(code).type for code in "bBhHiIlLqQpP"))


def _compatible_float32_storage(value: object, narrowed: float) -> float:
    """Preserve compatible builtin payloads without changing the JAX sink."""
    if type(value) is float and (narrowed != 0.0 or value == 0):
        return value
    if type(value) is int and value == narrowed:
        return float(value)
    return narrowed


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
    return _compatible_float32_storage(real, narrowed)


def _require_nonnegative_real(name: str, value: object) -> float:
    real, numerator, _, narrowed = finite_real_and_float32(name, value)
    if real < 0.0 or numerator < 0 or narrowed < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return _compatible_float32_storage(real, narrowed)


def _require_int(
    name: str,
    value: object,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    actual_type = type(value)
    if all(actual_type is not allowed for allowed in _ACTUAL_INT_TYPES):
        raise ValueError(f"{name} must be an integer")
    number = int(cast(Integral, value))
    if minimum is not None and number < minimum:
        if minimum == 1:
            raise ValueError(f"{name} must be positive")
        if minimum == 0:
            raise ValueError(f"{name} must be non-negative")
        raise ValueError(f"{name} must be >= {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be at most int32 max")
    return number


def _require_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a built-in bool")
    return value


def _validate_step6_config(config: Step6DifferentialSARSAConfig) -> None:
    if type(config) is not Step6DifferentialSARSAConfig:
        raise TypeError("config must be an exact Step6DifferentialSARSAConfig")
    n_actions = _require_int(
        "n_actions",
        config.n_actions,
        minimum=1,
        maximum=_INT32_MAX,
    )
    q_step_size = _require_nonnegative_real("q_step_size", config.q_step_size)
    average_reward_step_size = _require_nonnegative_real(
        "average_reward_step_size",
        config.average_reward_step_size,
    )
    trace_decay = _require_unit_interval("trace_decay", config.trace_decay)
    epsilon_start = _require_unit_interval("epsilon_start", config.epsilon_start)
    epsilon_end = _require_unit_interval("epsilon_end", config.epsilon_end)
    epsilon_decay_steps = _require_int(
        "epsilon_decay_steps",
        config.epsilon_decay_steps,
        minimum=0,
        maximum=_INT32_MAX,
    )
    object.__setattr__(config, "n_actions", n_actions)
    object.__setattr__(config, "q_step_size", q_step_size)
    object.__setattr__(config, "average_reward_step_size", average_reward_step_size)
    object.__setattr__(config, "trace_decay", trace_decay)
    object.__setattr__(config, "epsilon_start", epsilon_start)
    object.__setattr__(config, "epsilon_end", epsilon_end)
    object.__setattr__(config, "epsilon_decay_steps", epsilon_decay_steps)
    config.to_core_config()


@dataclass(frozen=True)
class Step6DifferentialSARSAConfig:
    """Config for the public Step 6 differential SARSA facade."""

    n_actions: int = 2
    q_step_size: float = 0.05
    average_reward_step_size: float = 0.01
    trace_decay: float = 0.0
    epsilon_start: float = 0.1
    epsilon_end: float = 0.01
    epsilon_decay_steps: int = 0

    def __post_init__(self) -> None:
        """Reject illegal parameters and canonicalize scalars."""
        _validate_step6_config(self)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "n_actions": int(self.n_actions),
            "q_step_size": float(self.q_step_size),
            "average_reward_step_size": float(self.average_reward_step_size),
            "trace_decay": float(self.trace_decay),
            "epsilon_start": float(self.epsilon_start),
            "epsilon_end": float(self.epsilon_end),
            "epsilon_decay_steps": int(self.epsilon_decay_steps),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> Step6DifferentialSARSAConfig:
        """Reconstruct from :meth:`to_dict` output."""
        if type(payload) is not dict:
            raise ValueError("Step6DifferentialSARSAConfig payload must be an exact dictionary")
        raw = cast(dict[object, object], payload)
        if any(type(key) is not str for key in raw):
            raise ValueError("Step6DifferentialSARSAConfig payload keys must be exact strings")
        if cast(set[str], set(raw)) != frozenset(cls.__dataclass_fields__):
            raise ValueError("Step6DifferentialSARSAConfig payload fields do not match the schema")
        return cls(**cast(Any, dict(raw)))

    def to_core_config(self) -> DifferentialSARSAConfig:
        """Return the core differential SARSA config."""
        return DifferentialSARSAConfig(
            n_actions=self.n_actions,
            q_step_size=self.q_step_size,
            average_reward_step_size=self.average_reward_step_size,
            trace_decay=self.trace_decay,
            epsilon_start=self.epsilon_start,
            epsilon_end=self.epsilon_end,
            epsilon_decay_steps=self.epsilon_decay_steps,
        )


# The agent-config projection is a fixed scalar frame, so the closed-JSON
# walk budget is small while still stopping a shared-subtree payload from
# expanding exponentially before the projection comparison.
_MAX_AGENT_CONFIG_NODES = 256


def _require_closed_json_object(name: str, value: object) -> dict[str, Any]:
    """Require an acyclic tree of exact built-in JSON identities."""
    if type(value) is not dict:
        raise ValueError(f"{name} must be an actual dict")
    active_containers: set[int] = set()
    stack: list[tuple[bool, object]] = [(True, value)]
    nodes = 0
    pending = 1
    while stack:
        entering, item = stack.pop()
        if not entering:
            active_containers.remove(id(item))
            continue
        nodes += 1
        pending -= 1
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
            if nodes + pending + len(mapping) > _MAX_AGENT_CONFIG_NODES:
                raise ValueError(f"{name} exceeds the agent config node limit")
            stack.append((False, item))
            pending += len(mapping)
            stack.extend((True, child) for child in mapping.values())
        elif type(item) is list:
            identity = id(item)
            if identity in active_containers:
                raise ValueError(f"{name} must be an acyclic JSON object")
            active_containers.add(identity)
            sequence = cast(list[object], item)
            if nodes + pending + len(sequence) > _MAX_AGENT_CONFIG_NODES:
                raise ValueError(f"{name} exceeds the agent config node limit")
            stack.append((False, item))
            pending += len(sequence)
            stack.extend((True, child) for child in sequence)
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
            if left_float != right_float or math.copysign(
                1.0, left_float
            ) != math.copysign(1.0, right_float):
                return False
        elif left != right:
            return False
    return True


def _validated_agent_config(
    config: Step6DifferentialSARSAConfig,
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
    expected = make_step6_differential_sarsa_agent(config).to_config()
    if not _exact_json_matches(value, expected):
        raise ValueError(
            "agent_config must match the exact Step6DifferentialSARSAConfig "
            "agent projection"
        )
    return expected


@dataclass(frozen=True)
class Step6SmokeResult:
    """Summary returned by :func:`run_step6_smoke`."""

    config: Step6DifferentialSARSAConfig
    steps: int
    seed: int
    q_values_shape: tuple[int, ...]
    td_errors_shape: tuple[int, ...]
    average_rewards_shape: tuple[int, ...]
    actions_shape: tuple[int, ...]
    finite: bool
    agent_config: dict[str, Any]

    def __post_init__(self) -> None:
        if type(self.config) is not Step6DifferentialSARSAConfig:
            raise TypeError("config must be an exact Step6DifferentialSARSAConfig")
        if type(self.agent_config) is not dict:
            raise TypeError("agent_config must be an exact dictionary")
        object.__setattr__(
            self, "steps", _require_int("steps", self.steps, minimum=1, maximum=_INT32_MAX)
        )
        object.__setattr__(self, "seed", require_jax_seed(self.seed, name="seed"))
        for name in (
            "q_values_shape",
            "td_errors_shape",
            "average_rewards_shape",
            "actions_shape",
        ):
            object.__setattr__(
                self,
                name,
                require_step_shape(name, getattr(self, name), steps=self.steps),
            )
        object.__setattr__(self, "finite", _require_bool("finite", self.finite))
        object.__setattr__(
            self,
            "agent_config",
            _validated_agent_config(self.config, self.agent_config),
        )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        payload = asdict(self)
        payload["config"] = self.config.to_dict()
        payload["q_values_shape"] = list(self.q_values_shape)
        payload["td_errors_shape"] = list(self.td_errors_shape)
        payload["average_rewards_shape"] = list(self.average_rewards_shape)
        payload["actions_shape"] = list(self.actions_shape)
        return payload


def make_step6_differential_sarsa_agent(
    config: Step6DifferentialSARSAConfig | None = None,
) -> DifferentialSARSAAgent:
    """Create the public Step 6 differential SARSA agent."""
    if config is None:
        cfg = Step6DifferentialSARSAConfig()
    elif type(config) is Step6DifferentialSARSAConfig:
        cfg = config
    else:
        raise TypeError("config must be an exact Step6DifferentialSARSAConfig")
    return DifferentialSARSAAgent(cfg.to_core_config())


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


def _preflight_step6_smoke_resources(
    config: Step6DifferentialSARSAConfig,
    *,
    steps: int,
    feature_dim: int,
) -> None:
    state_parameters = _checked_product(
        "Step 6 state parameter count", config.n_actions, feature_dim
    )
    _checked_product("Step 6 state parameter bytes", 8, state_parameters)
    rows = _checked_sum("Step 6 observation row count", steps, 1)
    observations = _checked_product("Step 6 observation count", rows, feature_dim)
    q_values = _checked_product("Step 6 q-value count", steps, config.n_actions)
    _checked_sum(
        "Step 6 smoke array bytes",
        _checked_product("Step 6 observation bytes", 4, observations),
        _checked_product("Step 6 q-value bytes", 4, q_values),
        # rewards, TD errors, average rewards, actions, and validity flags.
        _checked_product("Step 6 scalar output bytes", 17, steps),
    )


def init_step6_state(
    agent: DifferentialSARSAAgent,
    *,
    feature_dim: int,
    key: Array,
    initial_features: Array,
) -> DifferentialSARSAState:
    """Initialize and prime a differential SARSA state."""
    feature_dim = _require_int(
        "feature_dim", feature_dim, minimum=1, maximum=_INT32_MAX
    )
    if type(agent) is not DifferentialSARSAAgent:
        raise TypeError("agent must be an exact DifferentialSARSAAgent")
    _checked_product("Step 6 state parameter bytes", 8, agent.config.n_actions, feature_dim)
    initial_state = agent.init(feature_dim, key)
    state, _action = agent.start(initial_state, initial_features)
    # The jitted start narrows the host-only clocks to device precision.
    # Restore the values agent.init stamped.
    return cast(
        DifferentialSARSAState,
        state.replace(
            birth_timestamp=initial_state.birth_timestamp,
            uptime_s=initial_state.uptime_s,
        ),
    )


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


def step6_update(
    agent: DifferentialSARSAAgent,
    state: DifferentialSARSAState,
    reward: Array,
    next_features: Array,
) -> DifferentialSARSAUpdateResult:
    """Run one continuing differential SARSA transition update."""
    result = agent.update(state, reward, next_features)
    # The jitted update narrows the host-only clocks, which one transition
    # does not advance. Restore their incoming values.
    return cast(
        DifferentialSARSAUpdateResult,
        result.replace(
            state=result.state.replace(
                birth_timestamp=state.birth_timestamp,
                uptime_s=state.uptime_s,
            )
        ),
    )


def run_step6_scan(
    agent: DifferentialSARSAAgent,
    state: DifferentialSARSAState,
    rewards: Array,
    next_features: Array,
) -> DifferentialSARSAArrayResult:
    """Run Step 6 differential SARSA over pre-collected transition arrays."""
    if type(agent) is not DifferentialSARSAAgent:
        raise TypeError("agent must be an exact DifferentialSARSAAgent")
    if type(state) is not DifferentialSARSAState:
        raise TypeError("state must be an exact DifferentialSARSAState")

    if not _has_trusted_array_type(rewards):
        raise TypeError("rewards must be a trusted array")
    try:
        steps = int(rewards.shape[0])
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise TypeError("rewards must expose trusted shape metadata") from error
    if not 1 <= steps <= _INT32_MAX:
        raise ValueError("rewards must contain between 1 and signed-int32 steps")

    feature_dim = state.q_weights.shape[1]
    checked_rewards = _trusted_array("rewards", rewards, shape=(steps,), dtype=jnp.float32)
    checked_next_features = _trusted_array(
        "next_features", next_features, shape=(steps, feature_dim), dtype=jnp.float32
    )

    _checked_sum(
        "Step 6 scan output bytes",
        _checked_product("q_values bytes", 4, steps, agent.config.n_actions),
        _checked_product("scalar output bytes", 17, steps),
    )

    return run_differential_sarsa_from_arrays(agent, state, checked_rewards, checked_next_features)


def run_step6_smoke(
    config: Step6DifferentialSARSAConfig | None = None,
    *,
    steps: int = 32,
    feature_dim: int = 6,
    seed: int = 0,
) -> Step6SmokeResult:
    """Run a tiny deterministic Step 6 integration probe."""
    steps = _require_int("steps", steps, minimum=1, maximum=_INT32_MAX)
    feature_dim = _require_int(
        "feature_dim", feature_dim, minimum=1, maximum=_INT32_MAX
    )
    seed = require_jax_seed(seed, name="seed")

    if config is None:
        cfg = Step6DifferentialSARSAConfig()
    elif type(config) is Step6DifferentialSARSAConfig:
        cfg = config
    else:
        raise TypeError("config must be an exact Step6DifferentialSARSAConfig")
    _preflight_step6_smoke_resources(cfg, steps=steps, feature_dim=feature_dim)
    agent = make_step6_differential_sarsa_agent(cfg)
    data_key, state_key = jr.split(jr.key(seed, impl="threefry2x32"))
    observations = jr.normal(data_key, (steps + 1, feature_dim), dtype=jnp.float32)
    rewards = jnp.tanh(observations[1:, 0])
    state = init_step6_state(
        agent,
        feature_dim=feature_dim,
        key=state_key,
        initial_features=observations[0],
    )
    result = run_differential_sarsa_from_arrays(
        agent,
        state,
        rewards,
        observations[1:],
    )
    result.td_errors.block_until_ready()
    finite = bool(
        jnp.all(jnp.isfinite(result.q_values))
        & jnp.all(jnp.isfinite(result.td_errors))
        & jnp.all(jnp.isfinite(result.average_rewards))
        & jnp.all(result.actions >= 0)
        & jnp.all(result.actions < cfg.n_actions)
        & jnp.all(result.updates_applied)
    )
    return Step6SmokeResult(
        config=cfg,
        steps=steps,
        seed=seed,
        q_values_shape=tuple(int(dim) for dim in result.q_values.shape),
        td_errors_shape=tuple(int(dim) for dim in result.td_errors.shape),
        average_rewards_shape=tuple(int(dim) for dim in result.average_rewards.shape),
        actions_shape=tuple(int(dim) for dim in result.actions.shape),
        finite=finite,
        agent_config=agent.to_config(),
    )
