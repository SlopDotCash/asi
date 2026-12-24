# mypy: disable-error-code="call-arg"
"""Public Step 8 one-step world-model facade.

Step 8 is the environment-prediction surface of the model-based progression:
learn a one-step model — expected reward and next observation (or observation
delta, with ``predict_delta=True``) given the current observation and action —
online, from the same stream the control learner sees.  Step 7's Dyna backups
and Step 9's guarded dreaming both consume this model.  The implementation
lives in :mod:`alberta_framework.core.world_model`. The facade rejects illegal
dimensions and decay/step-size/sparsity/leaky-ReLU scalars before constructing
that core model; accepted numbers are canonicalized to builtin ints and floats.

Network defaults follow the streaming stability recipe used across the
package (Elsayed et al. 2024, "Streaming Deep Reinforcement Learning Finally
Works"): sparse initialization (``sparsity=0.9``, the recipe's default),
LeakyReLU with the conventional 0.01 negative slope, and parameterless layer
normalization.  ``utility_decay=0.99`` sets the EMA horizon (~100 steps) of
the hidden-unit utility diagnostics.

:func:`step8_ensemble_predict` reports prediction variance across several
independently trained model states; ensemble disagreement as an epistemic
novelty signal follows Pathak et al. (2019), "Self-Supervised Exploration
via Disagreement."
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from numbers import Integral
from typing import Any, cast

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array

from alberta_framework._scan_resources import ScanBudget, require_scan_steps
from alberta_framework._seed_validation import require_jax_seed
from alberta_framework.core.world_model import (
    OneStepWorldModel,
    WorldModelConfig,
    WorldModelLearningResult,
    WorldModelState,
    WorldModelUpdateResult,
    run_world_model_learning_loop,
)
from alberta_framework.steps._float32_validation import (
    canonical_float32_storage,
    finite_real_and_float32,
)
from alberta_framework.steps._smoke_record_validation import require_step_shape

_STEP8_SMOKE_BUDGET = ScanBudget("Step 8 smoke", maximum_steps=10_000)
_MAX_SMOKE_CONFIG_NODES = 4096


@dataclass(frozen=True)
class Step8WorldModelConfig:
    """Config for the Step 8 one-step environment model facade."""

    observation_dim: int = 4
    n_actions: int | None = 2
    action_dim: int = 1
    hidden_sizes: tuple[int, ...] = (64,)
    step_size: float = 0.05
    sparsity: float = 0.9
    leaky_relu_slope: float = 0.01
    use_layer_norm: bool = True
    predict_delta: bool = False
    utility_decay: float = 0.99

    def __post_init__(self) -> None:
        """Reject illegal dimensions and scientific scalars, then canonicalize."""
        _validate_world_model_config(self)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        payload = asdict(self)
        payload["hidden_sizes"] = [int(h) for h in self.hidden_sizes]
        payload["observation_dim"] = int(self.observation_dim)
        if self.n_actions is not None:
            payload["n_actions"] = int(self.n_actions)
        payload["action_dim"] = int(self.action_dim)
        payload["step_size"] = float(self.step_size)
        payload["sparsity"] = float(self.sparsity)
        payload["leaky_relu_slope"] = float(self.leaky_relu_slope)
        payload["utility_decay"] = float(self.utility_decay)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> Step8WorldModelConfig:
        """Reconstruct from :meth:`to_dict` output."""
        if type(payload) is not dict:
            raise ValueError("Step8WorldModelConfig payload must be an exact dictionary")
        raw = cast(dict[object, object], payload)
        if any(type(key) is not str for key in raw):
            raise ValueError("Step8WorldModelConfig payload keys must be exact strings")
        expected = {field.name for field in fields(cls)}
        if set(raw) != expected:
            raise ValueError("Step8WorldModelConfig payload fields do not match the schema")
        if type(raw["hidden_sizes"]) is not list:
            raise ValueError("hidden_sizes must be an exact list")
        data = dict(raw)
        data["hidden_sizes"] = tuple(cast(list[object], data["hidden_sizes"]))
        return cls(**cast(Any, data))

    def to_core_config(self) -> WorldModelConfig:
        """Return the core world-model config."""
        return WorldModelConfig(
            observation_dim=self.observation_dim,
            n_actions=self.n_actions,
            action_dim=self.action_dim,
            hidden_sizes=self.hidden_sizes,
            step_size=self.step_size,
            sparsity=self.sparsity,
            leaky_relu_slope=self.leaky_relu_slope,
            use_layer_norm=self.use_layer_norm,
            predict_delta=self.predict_delta,
            utility_decay=self.utility_decay,
        )


_INT32_MAX = 2**31 - 1
_ACTUAL_INT_TYPES = frozenset({int, *(np.dtype(code).type for code in "bBhHiIlLqQpP")})


def _require_exact_str(name: str, value: object) -> str:
    if type(value) is not str:
        raise ValueError(f"{name} must be an exact string")
    return value


def _require_nonnegative_real(name: object, value: object) -> float:
    host_name = _require_exact_str("name", name)
    real, numerator, _, narrowed = finite_real_and_float32(host_name, value)
    if real < 0.0 or numerator < 0 or narrowed < 0.0:
        raise ValueError(f"{host_name} must be non-negative")
    return canonical_float32_storage(real, narrowed)


def _require_unit_interval(name: object, value: object) -> float:
    host_name = _require_exact_str("name", name)
    real, numerator, denominator, narrowed = finite_real_and_float32(host_name, value)
    if (
        real < 0.0
        or not real <= 1.0
        or numerator < 0
        or numerator > denominator
        or narrowed < 0.0
        or not narrowed <= 1.0
    ):
        raise ValueError(f"{host_name} must be in [0, 1]")
    return canonical_float32_storage(real, narrowed)


def _require_half_open_unit_interval(name: object, value: object) -> float:
    host_name = _require_exact_str("name", name)
    real, numerator, denominator, narrowed = finite_real_and_float32(host_name, value)
    if (
        real < 0.0
        or not real < 1.0
        or numerator < 0
        or numerator >= denominator
        or narrowed < 0.0
        or not narrowed < 1.0
    ):
        raise ValueError(f"{host_name} must be in [0, 1)")
    return canonical_float32_storage(real, narrowed)


def _require_int(
    name: object,
    value: object,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    host_name = _require_exact_str("name", name)
    actual_type = type(value)
    if actual_type not in _ACTUAL_INT_TYPES:
        raise ValueError(f"{host_name} must be an integer")
    number = int(cast(Integral, value))
    if minimum is not None and number < minimum:
        if minimum == 1:
            raise ValueError(f"{host_name} must be positive")
        if minimum == 0:
            raise ValueError(f"{host_name} must be non-negative")
        raise ValueError(f"{host_name} must be >= {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{host_name} must be at most int32 max")
    return number


def _require_bool(name: object, value: object) -> bool:
    host_name = _require_exact_str("name", name)
    if type(value) is not bool:
        raise ValueError(f"{host_name} must be a built-in bool")
    return value


def _validate_world_model_config(config: Step8WorldModelConfig) -> None:
    observation_dim = _require_int(
        "observation_dim",
        config.observation_dim,
        minimum=1,
        maximum=_INT32_MAX,
    )
    n_actions = (
        None
        if config.n_actions is None
        else _require_int("n_actions", config.n_actions, minimum=1, maximum=_INT32_MAX)
    )
    action_dim = _require_int("action_dim", config.action_dim, minimum=1, maximum=_INT32_MAX)
    if type(config.hidden_sizes) is not tuple:
        raise ValueError("hidden_sizes must be an actual tuple")
    hidden_sizes = tuple(
        _require_int("hidden_sizes", size, minimum=1, maximum=_INT32_MAX)
        for size in config.hidden_sizes
    )
    step_size = _require_nonnegative_real("step_size", config.step_size)
    sparsity = _require_unit_interval("sparsity", config.sparsity)
    leaky_relu_slope = _require_nonnegative_real(
        "leaky_relu_slope",
        config.leaky_relu_slope,
    )
    utility_decay = _require_half_open_unit_interval("utility_decay", config.utility_decay)
    use_layer_norm = _require_bool("use_layer_norm", config.use_layer_norm)
    predict_delta = _require_bool("predict_delta", config.predict_delta)
    object.__setattr__(config, "observation_dim", observation_dim)
    object.__setattr__(config, "n_actions", n_actions)
    object.__setattr__(config, "action_dim", action_dim)
    object.__setattr__(config, "hidden_sizes", hidden_sizes)
    object.__setattr__(config, "step_size", step_size)
    object.__setattr__(config, "sparsity", sparsity)
    object.__setattr__(config, "leaky_relu_slope", leaky_relu_slope)
    object.__setattr__(config, "use_layer_norm", use_layer_norm)
    object.__setattr__(config, "predict_delta", predict_delta)
    object.__setattr__(config, "utility_decay", utility_decay)


@dataclass(frozen=True)
class Step8SmokeResult:
    """Summary returned by :func:`run_step8_smoke`."""

    config: Step8WorldModelConfig
    steps: int
    seed: int
    reward_predictions_shape: tuple[int, ...]
    next_observation_predictions_shape: tuple[int, ...]
    reward_errors_shape: tuple[int, ...]
    next_observation_errors_shape: tuple[int, ...]
    finite: bool
    model_config: dict[str, Any]

    def __post_init__(self) -> None:
        if type(self.config) is not Step8WorldModelConfig:
            raise ValueError("config must be an actual Step8WorldModelConfig")
        object.__setattr__(
            self, "steps", _require_int("steps", self.steps, minimum=1, maximum=_INT32_MAX)
        )
        object.__setattr__(self, "seed", require_jax_seed(self.seed, name="seed"))
        for name in (
            "reward_predictions_shape",
            "next_observation_predictions_shape",
            "reward_errors_shape",
            "next_observation_errors_shape",
        ):
            object.__setattr__(
                self,
                name,
                require_step_shape(name, getattr(self, name), steps=self.steps),
            )
        expected_shapes = {
            "reward_predictions_shape": (self.steps,),
            "next_observation_predictions_shape": (
                self.steps,
                self.config.observation_dim,
            ),
            "reward_errors_shape": (self.steps,),
            "next_observation_errors_shape": (
                self.steps,
                self.config.observation_dim,
            ),
        }
        for name, expected in expected_shapes.items():
            if getattr(self, name) != expected:
                raise ValueError(f"{name} must be exactly {expected}")
        object.__setattr__(self, "finite", _require_bool("finite", self.finite))
        object.__setattr__(
            self,
            "model_config",
            _validated_model_config(self.config, self.model_config),
        )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        payload = asdict(self)
        payload["config"] = self.config.to_dict()
        payload["reward_predictions_shape"] = list(self.reward_predictions_shape)
        payload["next_observation_predictions_shape"] = list(
            self.next_observation_predictions_shape
        )
        payload["reward_errors_shape"] = list(self.reward_errors_shape)
        payload["next_observation_errors_shape"] = list(self.next_observation_errors_shape)
        return payload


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
        if nodes > _MAX_SMOKE_CONFIG_NODES:
            raise ValueError(f"{name} exceeds the smoke config node limit")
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


def _validated_model_config(
    config: Step8WorldModelConfig,
    value: object,
) -> dict[str, Any]:
    """Bind the recorded model identity to the record's own config.

    The closed-JSON walk runs first so hostile leaves never reach an
    equality hook; its node budget also stops a shared-subtree payload
    from expanding exponentially before the projection comparison.  The
    fresh projection is stored, so later mutation of the caller's dict
    cannot rewrite the frozen record.
    """
    _require_closed_json_object("model_config", value)
    expected = make_step8_world_model(config).to_config()
    if not _exact_json_matches(value, expected):
        raise ValueError(
            "model_config must match the exact Step8WorldModelConfig projection"
        )
    return expected


@dataclass(frozen=True)
class Step8EnsemblePrediction:
    """Aggregate prediction and disagreement from multiple Step 8 models."""

    reward_predictions: Array
    next_observation_predictions: Array
    mean_reward: Array
    mean_next_observation: Array
    reward_disagreement: Array
    next_observation_disagreement: Array
    total_disagreement: Array


def make_step8_world_model(
    config: Step8WorldModelConfig | None = None,
) -> OneStepWorldModel:
    """Create the public Step 8 one-step world model."""
    cfg = config or Step8WorldModelConfig()
    return OneStepWorldModel(cfg.to_core_config())


def init_step8_state(model: OneStepWorldModel, *, key: Array) -> WorldModelState:
    """Initialize Step 8 world-model state."""
    return model.init(key)


def step8_update(
    model: OneStepWorldModel,
    state: WorldModelState,
    observation: Array,
    action: Array,
    reward: Array,
    next_observation: Array,
) -> WorldModelUpdateResult:
    """Run one Step 8 model-learning transition update."""
    result = cast(
        WorldModelUpdateResult,
        model.update(state, observation, action, reward, next_observation),
    )
    # The jitted update narrows the host-only clocks, which one transition
    # does not advance. Restore their incoming values.
    return cast(
        WorldModelUpdateResult,
        result.replace(  # type: ignore[attr-defined]
            state=result.state.replace(
                learner_state=result.state.learner_state.replace(
                    birth_timestamp=state.learner_state.birth_timestamp,
                    uptime_s=state.learner_state.uptime_s,
                )
            )
        ),
    )


def _scale_safe_normalized_statistics(
    values: Array,
    *,
    axis: int,
) -> tuple[Array, Array, Array]:
    """Return the restored mean plus normalized variance and its value exponent."""
    scale = jnp.max(jnp.abs(values), axis=axis, keepdims=True)
    _, exponent = jnp.frexp(scale)
    safe_exponent = jnp.where(jnp.isfinite(scale) & (scale > 0), exponent, 0)
    normalized = jnp.ldexp(values, -safe_exponent)
    normalized_mean = jnp.mean(normalized, axis=axis)
    reference = jnp.take(normalized, 0, axis=axis)
    shifted = normalized - jnp.expand_dims(reference, axis=axis)
    shifted_mean = jnp.mean(shifted, axis=axis)
    normalized_centered = shifted - jnp.expand_dims(shifted_mean, axis=axis)
    normalized_variance = jnp.mean(normalized_centered**2, axis=axis)
    value_exponent = jnp.squeeze(safe_exponent, axis=axis)
    mean = jnp.ldexp(normalized_mean, value_exponent)
    # Roundoff near float32's limit must not leave the inputs' convex hull.
    mean = jnp.clip(mean, jnp.min(values, axis=axis), jnp.max(values, axis=axis))
    return mean, normalized_variance, value_exponent


def _scale_safe_mean_from_scaled(
    normalized_values: Array,
    value_exponents: Array,
    *,
    axis: int,
) -> Array:
    """Average scaled values before restoring their shared binary exponent."""
    nonzero = normalized_values != 0
    inactive_exponent = jnp.min(value_exponents, axis=axis, keepdims=True) - 1
    candidate_exponents = jnp.where(nonzero, value_exponents, inactive_exponent)
    common_exponent = jnp.max(candidate_exponents, axis=axis, keepdims=True)
    common_exponent = jnp.where(
        jnp.any(nonzero, axis=axis, keepdims=True),
        common_exponent,
        0,
    )
    aligned_values = jnp.ldexp(normalized_values, value_exponents - common_exponent)
    normalized_mean = jnp.mean(aligned_values, axis=axis)
    return jnp.ldexp(normalized_mean, jnp.squeeze(common_exponent, axis=axis))


def _scale_safe_mean_and_variance(values: Array, *, axis: int) -> tuple[Array, Array]:
    """Return population statistics while preserving finite float32 range."""
    mean, normalized_variance, value_exponent = _scale_safe_normalized_statistics(
        values,
        axis=axis,
    )
    variance = jnp.ldexp(normalized_variance, 2 * value_exponent)
    return mean, variance


def step8_ensemble_predict(
    model: OneStepWorldModel,
    states: Sequence[WorldModelState],
    observation: Array,
    action: Array,
) -> Step8EnsemblePrediction:
    """Predict with an ensemble of Step 8 states and return disagreement.

    The states are intentionally explicit rather than hidden in a new learner
    object. This keeps ensemble use compatible with existing checkpointing and
    lets downstream systems choose their own bootstrap or seed strategy.
    """
    if not states:
        raise ValueError("states must contain at least one world-model state")
    predictions = [model.predict(state, observation, action) for state in states]
    reward_predictions = jnp.stack([pred.reward for pred in predictions], axis=0)
    next_observation_predictions = jnp.stack(
        [pred.next_observation for pred in predictions],
        axis=0,
    )
    mean_reward, reward_disagreement = _scale_safe_mean_and_variance(
        reward_predictions,
        axis=0,
    )
    (
        mean_next_observation,
        normalized_observation_variance,
        observation_value_exponent,
    ) = _scale_safe_normalized_statistics(
        next_observation_predictions,
        axis=0,
    )
    next_observation_disagreement = _scale_safe_mean_from_scaled(
        normalized_observation_variance,
        2 * observation_value_exponent,
        axis=0,
    )
    total_disagreement = reward_disagreement + next_observation_disagreement
    return Step8EnsemblePrediction(
        reward_predictions=reward_predictions,
        next_observation_predictions=next_observation_predictions,
        mean_reward=mean_reward,
        mean_next_observation=mean_next_observation,
        reward_disagreement=reward_disagreement,
        next_observation_disagreement=next_observation_disagreement,
        total_disagreement=total_disagreement,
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
    dtype: Any = None,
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
    if dtype is not None:
        if actual_dtype != np.dtype(dtype):
            raise TypeError(f"{name} must have dtype {np.dtype(dtype)}")
    else:
        if actual_dtype.kind not in "biuf":
            raise TypeError(f"{name} must have numeric dtype")
    return trusted


def run_step8_scan(
    model: OneStepWorldModel,
    state: WorldModelState,
    observations: Array,
    actions: Array,
    rewards: Array,
    next_observations: Array,
) -> WorldModelLearningResult:
    """Run Step 8 world-model learning over transition arrays."""
    if type(model) is not OneStepWorldModel:
        raise TypeError("model must be an exact OneStepWorldModel")
    if type(state) is not WorldModelState:
        raise TypeError("state must be an exact WorldModelState")

    if not _has_trusted_array_type(observations):
        raise TypeError("observations must be a trusted array")
    try:
        steps = int(observations.shape[0])
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise TypeError("observations must expose trusted shape metadata") from error
    if not 1 <= steps <= _INT32_MAX:
        raise ValueError("observations must contain between 1 and signed-int32 steps")

    obs_dim = model.config.observation_dim
    action_shape = (
        (steps,) if model.config.n_actions is not None else (steps, model.config.action_dim)
    )

    checked_obs = _trusted_array(
        "observations", observations, shape=(steps, obs_dim), dtype=jnp.float32
    )
    checked_actions = _trusted_array("actions", actions, shape=action_shape)
    checked_rewards = _trusted_array("rewards", rewards, shape=(steps,), dtype=jnp.float32)
    checked_next_obs = _trusted_array(
        "next_observations", next_observations, shape=(steps, obs_dim), dtype=jnp.float32
    )

    return run_world_model_learning_loop(
        model,
        state,
        checked_obs,
        checked_actions,
        checked_rewards,
        checked_next_obs,
    )


def run_step8_smoke(
    config: Step8WorldModelConfig | None = None,
    *,
    steps: int = 32,
    seed: int = 0,
) -> Step8SmokeResult:
    """Run a tiny deterministic Step 8 environment-prediction probe."""
    steps = require_scan_steps("steps", steps, _STEP8_SMOKE_BUDGET)

    cfg = config or Step8WorldModelConfig()
    if cfg.n_actions is None:
        raise ValueError("run_step8_smoke currently expects discrete actions")

    model = make_step8_world_model(cfg)
    key = jr.key(seed, impl="threefry2x32")
    data_key, state_key = jr.split(key)
    observations = jr.normal(data_key, (steps, cfg.observation_dim), dtype=jnp.float32)
    actions = jnp.arange(steps, dtype=jnp.int32) % cfg.n_actions
    action_sign = 2.0 * actions.astype(jnp.float32) - 1.0
    next_observations = observations.at[:, 0].add(0.1 * action_sign)
    rewards = jnp.tanh(next_observations[:, 0])
    state = init_step8_state(model, key=state_key)
    result = run_step8_scan(
        model,
        state,
        observations,
        actions,
        rewards,
        next_observations,
    )
    result.reward_errors.block_until_ready()
    finite = bool(
        jnp.all(jnp.isfinite(result.reward_predictions))
        & jnp.all(jnp.isfinite(result.next_observation_predictions))
        & jnp.all(jnp.isfinite(result.reward_errors))
        & jnp.all(jnp.isfinite(result.next_observation_errors))
    )
    return Step8SmokeResult(
        config=cfg,
        steps=steps,
        seed=seed,
        reward_predictions_shape=tuple(int(dim) for dim in result.reward_predictions.shape),
        next_observation_predictions_shape=tuple(
            int(dim) for dim in result.next_observation_predictions.shape
        ),
        reward_errors_shape=tuple(int(dim) for dim in result.reward_errors.shape),
        next_observation_errors_shape=tuple(
            int(dim) for dim in result.next_observation_errors.shape
        ),
        finite=finite,
        model_config=model.to_config(),
    )
