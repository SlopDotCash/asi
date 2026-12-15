"""Gymnasium environment wrappers as experience streams.

This module wraps Gymnasium environments to provide temporally-uniform experience
streams compatible with the Alberta Framework's learners.

Gymnasium environments cannot be JIT-compiled, so this module provides:
1. Trajectory collection: Collect data using Python loop, then learn with scan
2. Online learning: Python loop for cases requiring real-time env interaction

Supports multiple prediction modes:
- REWARD: Predict immediate reward from (state, action)
- NEXT_STATE: Predict next state from (state, action)
- VALUE: TD-style value target ``reward + gamma * V(next)``.  How much
  genuine bootstrapping happens depends on the collector:
  :func:`collect_trajectory` bootstraps only when a ``value_estimator`` is
  passed (zero bootstrap otherwise, so targets reduce to immediate reward),
  :class:`GymnasiumStream` bootstraps only after ``set_value_estimator`` is
  called, and :class:`TDStream` bootstraps from a caller-updated value
  function.
"""

from __future__ import annotations

import math
import operator
import time
from collections.abc import Callable, Iterator
from enum import Enum
from typing import TYPE_CHECKING, Any, SupportsIndex, cast

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array

from alberta_framework._seed_validation import require_jax_seed
from alberta_framework.core._float32_scalars import validated_float32_scalar
from alberta_framework.core.learners import LinearLearner
from alberta_framework.core.types import LearnerState, TimeStep

if TYPE_CHECKING:
    import gymnasium

_INT32_MAX = 2**31 - 1
_INT32_MIN = -(2**31)
_ACTUAL_INT_TYPES = frozenset({int, *(np.dtype(code).type for code in "bBhHiIlLqQpP")})
# Distinct from the epsilon-coin splits of this same root. Not ``seed + 1``:
# that root is the next experiment seed, so paired runs shared one stream,
# and the uint32 maximum used a different derivation from every smaller seed.
_EPSILON_GREEDY_RANDOM_STREAM = 0x45504752


def _require_positive_int32(name: str, value: object) -> int:
    if type(value) not in _ACTUAL_INT_TYPES:
        raise ValueError(f"{name} must be an integer in [1, {_INT32_MAX}]")
    canonical = operator.index(cast(SupportsIndex, value))
    if not 1 <= canonical <= _INT32_MAX:
        raise ValueError(f"{name} must be an integer in [1, {_INT32_MAX}]")
    return canonical


def _require_allocation(name: str, scalars: int, *, itemsize: int) -> None:
    if scalars > _INT32_MAX or itemsize * scalars > _INT32_MAX:
        raise ValueError(f"derived {name} scalar and byte counts must fit signed int32")


def _require_float32_allocation(name: str, scalars: int) -> None:
    _require_allocation(name, scalars, itemsize=4)


def _require_exact_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be an exact bool")
    return value


def _require_mode(mode: object) -> PredictionMode:
    if type(mode) is not PredictionMode:
        raise ValueError("mode must be an exact PredictionMode")
    return mode


class PredictionMode(Enum):
    """Mode for what the stream predicts.

    REWARD: Predict immediate reward from (state, action)
    NEXT_STATE: Predict next state from (state, action)
    VALUE: TD value target ``reward + gamma * V(next)``; collectors without
        a value estimator fall back to a zero bootstrap, making the target
        identical to REWARD
    """

    REWARD = "reward"
    NEXT_STATE = "next_state"
    VALUE = "value"


def _discounted_bootstrap(gamma: float, next_value: float) -> float:
    """Return ``gamma * V(s')``, or 0 when gamma is 0 so 0*inf stays 0."""
    if float(gamma) == 0.0:
        return 0.0
    return float(gamma) * float(next_value)


def _float32_scalar_target(value: object) -> Array:
    """Build one scalar target only when its float32 value remains finite."""
    target = validated_float32_scalar("target", value)
    return jnp.atleast_1d(jnp.asarray(target, dtype=jnp.float32))


def _flatten_space(space: gymnasium.spaces.Space[Any]) -> int:
    """Get the flattened dimension of a Gymnasium space.

    Args:
        space: A Gymnasium space (Box, Discrete, MultiDiscrete)

    Returns:
        Integer dimension of the flattened space

    Raises:
        ValueError: If space type is not supported
    """
    import gymnasium

    if isinstance(space, gymnasium.spaces.Box):
        dimension = math.prod(space.shape)
        return _require_positive_int32("flattened Box dimension", dimension)
    elif isinstance(space, gymnasium.spaces.Discrete):
        return 1
    elif isinstance(space, gymnasium.spaces.MultiDiscrete):
        return _require_positive_int32("flattened MultiDiscrete dimension", int(space.nvec.size))
    else:
        raise ValueError(
            f"Unsupported space type: {type(space).__name__}. "
            "Supported types: Box, Discrete, MultiDiscrete"
        )


def _flatten_observation(obs: Any, space: gymnasium.spaces.Space[Any]) -> Array:
    """Flatten an observation to a 1D JAX array.

    Args:
        obs: Observation from the environment
        space: The observation space

    Returns:
        Flattened observation as a 1D JAX array
    """
    import gymnasium

    if isinstance(space, (gymnasium.spaces.Box, gymnasium.spaces.MultiDiscrete)):
        _require_runtime_shape("observation", obs, tuple(space.shape))
    elif isinstance(space, gymnasium.spaces.Discrete):
        _require_runtime_shape("observation", obs, ())
    try:
        if isinstance(space, gymnasium.spaces.Box):
            flattened = jnp.asarray(obs, dtype=jnp.float32).reshape((-1,))
        elif isinstance(space, gymnasium.spaces.Discrete):
            flattened = jnp.asarray([obs], dtype=jnp.float32)
        elif isinstance(space, gymnasium.spaces.MultiDiscrete):
            flattened = jnp.asarray(obs, dtype=jnp.float32).reshape((-1,))
        else:
            raise ValueError(f"Unsupported space type: {type(space).__name__}")
    except Exception as error:
        raise ValueError("observation could not be converted to float32") from error
    expected = _flatten_space(space)
    if flattened.shape != (expected,) or not bool(jnp.all(jnp.isfinite(flattened))):
        raise ValueError("observation must match its declared flattened shape and be finite")
    _require_space_member("observation", obs, space)
    return flattened


def _flatten_action(action: Any, space: gymnasium.spaces.Space[Any]) -> Array:
    """Flatten an action to a 1D JAX array.

    Args:
        action: Action for the environment
        space: The action space

    Returns:
        Flattened action as a 1D JAX array
    """
    import gymnasium

    if isinstance(space, (gymnasium.spaces.Box, gymnasium.spaces.MultiDiscrete)):
        _require_runtime_shape("action", action, tuple(space.shape))
    elif isinstance(space, gymnasium.spaces.Discrete):
        _require_runtime_shape("action", action, ())
    try:
        if isinstance(space, gymnasium.spaces.Box):
            flattened = jnp.asarray(action, dtype=jnp.float32).reshape((-1,))
        elif isinstance(space, gymnasium.spaces.Discrete):
            flattened = jnp.asarray([action], dtype=jnp.float32)
        elif isinstance(space, gymnasium.spaces.MultiDiscrete):
            flattened = jnp.asarray(action, dtype=jnp.float32).reshape((-1,))
        else:
            raise ValueError(f"Unsupported space type: {type(space).__name__}")
    except Exception as error:
        raise ValueError("action could not be converted to float32") from error
    expected = _flatten_space(space)
    if flattened.shape != (expected,) or not bool(jnp.all(jnp.isfinite(flattened))):
        raise ValueError("action must match its declared flattened shape and be finite")
    _require_space_member("action", action, space)
    return flattened


def _same_step_autoreset(env: gymnasium.Env[Any, Any]) -> bool:
    """Recognize the legacy scalar contract, not an incidental info key.

    Only unchanged official same-step step implementations own the reset.
    Outer wrappers may delegate unchanged, or transform actions/rewards only.
    Other outer step implementations could introduce a boundary themselves or
    change observation coordinates, so their reset contract is unsupported.
    Gymnasium >=1.0's next-step Autoreset uses the ordinary explicit reset path.
    """
    import gymnasium

    legacy_type = getattr(gymnasium.wrappers, "AutoResetWrapper", None)
    if legacy_type is None:
        return False
    delegates = (gymnasium.Wrapper.step, gymnasium.ActionWrapper.step, gymnasium.RewardWrapper.step)
    unchanged_outer_step = True
    current = env
    while isinstance(current, gymnasium.Wrapper):
        step = current.step
        implementation = (
            getattr(step, "__func__", None) if getattr(step, "__self__", None) is current else None
        )
        if isinstance(current, legacy_type):
            if not unchanged_outer_step or implementation is not legacy_type.step:
                raise ValueError(
                    "same-step AutoResetWrapper requires its unchanged step and "
                    "outer wrappers that only delegate or transform actions/rewards"
                )
            return True
        unchanged_outer_step = unchanged_outer_step and implementation in delegates
        current = current.env
    return False


def _transition_observations(
    raw_next_obs: Any, info: dict[str, Any], space: gymnasium.spaces.Space[Any], *, done: bool,
    same_step_autoreset: bool,
) -> tuple[Array, Array | None]:
    """Separate a transition's next observation from an already-reset episode.

    Only the recognized same-step contract reinterprets the returned observation
    as a reset observation and its final_observation as the learning observation.
    Ordinary scalar steps return their actual next observation and must reset
    explicitly at a boundary, regardless of incidental info keys.
    VectorEnv's final_obs/mask protocol is outside this scalar Env interface.
    """
    returned_obs = _flatten_observation(raw_next_obs, space)
    if done and same_step_autoreset:
        if "final_observation" not in info:
            raise ValueError("same-step autoreset must provide final_observation")
        final_obs = _flatten_observation(info["final_observation"], space)
        return final_obs, returned_obs
    return returned_obs, None


def _require_space_member(
    name: str,
    value: object,
    space: gymnasium.spaces.Space[Any],
) -> None:
    """Reject a finite, correctly shaped value outside its declared space."""
    import gymnasium

    candidate = np.asarray(value) if isinstance(value, jax.Array) else value
    try:
        if isinstance(space, gymnasium.spaces.Box):
            contained = gymnasium.spaces.Box.contains(space, candidate)
        elif isinstance(space, gymnasium.spaces.Discrete):
            contained = gymnasium.spaces.Discrete.contains(space, candidate)
        elif isinstance(space, gymnasium.spaces.MultiDiscrete):
            contained = gymnasium.spaces.MultiDiscrete.contains(space, candidate)
        else:
            raise ValueError("unsupported space")
    except Exception as error:
        raise ValueError(f"{name} could not be checked against its declared space") from error
    if not bool(contained):
        raise ValueError(f"{name} must belong to its declared space")


def _require_runtime_shape(name: str, value: object, expected: tuple[int, ...]) -> None:
    """Check host shape metadata before conversion can allocate a device array."""
    try:
        metadata = getattr(value, "shape", None)
        actual = tuple(metadata) if metadata is not None else tuple(np.shape(cast(Any, value)))
    except Exception as error:
        raise ValueError(f"{name} shape metadata could not be read") from error
    # Exact-type gate every dimension before comparing or formatting: a
    # hostile ``.shape`` property (or an object whose ``np.shape`` fallback
    # yields hostile elements) could otherwise run an attacker-controlled
    # ``__eq__``/``__ne__`` via ``actual != expected`` below, or
    # ``__repr__``/``__format__`` via the f-string, before any dimension's
    # type has been confirmed safe. Same defect class as PR #1219/#1994/#1995.
    if any(type(dimension) is not int for dimension in actual):
        raise ValueError(f"{name} shape metadata must be built-in integers")
    if actual != expected:
        raise ValueError(f"{name} must have declared shape {expected}; got {actual}")


def _sample_finite_box(key: Array, low: Array, high: Array) -> Array:
    """Sample a finite float32 Box without forming the possibly-overflowing full span."""
    unit = jr.uniform(key, low.shape, dtype=jnp.float32)
    midpoint = low / 2.0 + high / 2.0
    lower = low + (midpoint - low) * (2.0 * unit)
    upper = midpoint + (high - midpoint) * (2.0 * unit - 1.0)
    sample = jnp.where(unit < 0.5, lower, upper)
    upper_open = jnp.nextafter(high, low)
    return jnp.where(low < high, jnp.minimum(sample, upper_open), low)


def _make_random_policy(
    env: gymnasium.Env[Any, Any], rng: Array
) -> Callable[[Array], Any]:
    """Build a bounded random policy from one already validated JAX key."""
    import gymnasium

    action_space = env.action_space
    action_dim = _flatten_space(action_space)

    if isinstance(action_space, gymnasium.spaces.Discrete):
        discrete_low = int(action_space.start)
        discrete_count = int(action_space.n)
        discrete_high = discrete_low + discrete_count
        if not (
            1 <= discrete_count <= _INT32_MAX
            and _INT32_MIN <= discrete_low < discrete_high <= _INT32_MAX
        ):
            raise ValueError("Discrete action bounds must fit JAX signed int32")
    elif isinstance(action_space, gymnasium.spaces.Box):
        _require_float32_allocation("random Box bounds and action", 3 * action_dim)
        action_dtype = np.dtype(action_space.dtype)
        integer_box = action_dtype.kind in "biu"
        if integer_box:
            _require_allocation(
                "random integer Box action", action_dim, itemsize=action_dtype.itemsize
            )
            integer_lows = []
            integer_highs = []
            for raw_low, raw_high in zip(action_space.low.flat, action_space.high.flat):
                lower, upper = int(raw_low), int(raw_high)
                # Box bounds are inclusive. Check before narrowing or adding one
                # in int32, using the same bounded randint domain as Discrete.
                if not (
                    _INT32_MIN <= lower <= upper < _INT32_MAX
                    and 1 <= upper - lower + 1 <= _INT32_MAX
                ):
                    raise ValueError("integer Box random action bounds must fit JAX signed int32")
                integer_lows.append(lower)
                integer_highs.append(upper + 1)
            low = jnp.asarray(integer_lows, dtype=jnp.int32).reshape(action_space.shape)
            high = jnp.asarray(integer_highs, dtype=jnp.int32).reshape(action_space.shape)
        else:
            low_array = np.asarray(action_space.low, dtype=np.float32)
            high_array = np.asarray(action_space.high, dtype=np.float32)
            # Narrowing wider bounds to float32 rounds to nearest, which can
            # move a bound outside the declared Box (e.g. a float64 low of
            # 1.00000003 narrows to 1.0). Round inward instead so every
            # sampled float32 action stays inside the declared space; a Box
            # containing no float32 value at all is rejected below.
            low_array = np.where(
                low_array.astype(np.float64) < action_space.low,
                np.nextafter(low_array, np.float32(np.inf)),
                low_array,
            )
            high_array = np.where(
                high_array.astype(np.float64) > action_space.high,
                np.nextafter(high_array, np.float32(-np.inf)),
                high_array,
            )
            if not bool(
                np.all(
                    np.isfinite(low_array)
                    & np.isfinite(high_array)
                    & (low_array <= high_array)
                )
            ):
                raise ValueError("Box random actions require finite ordered float32 bounds")
            low = jnp.asarray(low_array)
            high = jnp.asarray(high_array)
    elif isinstance(action_space, gymnasium.spaces.MultiDiscrete):
        starts = np.asarray(action_space.start).reshape((-1,))
        counts = np.asarray(action_space.nvec).reshape((-1,))
        action_dtype = np.dtype(action_space.dtype)
        _require_allocation(
            "random MultiDiscrete action",
            action_dim,
            itemsize=action_dtype.itemsize,
        )
        for index in range(action_dim):
            start = int(starts[index])
            count = int(counts[index])
            if not (
                1 <= count <= _INT32_MAX
                and _INT32_MIN <= start < start + count <= _INT32_MAX
            ):
                raise ValueError("MultiDiscrete action bounds must fit JAX signed int32")
    else:
        raise ValueError(f"Unsupported action space: {type(action_space).__name__}")

    def policy(_obs: Array) -> Any:
        nonlocal rng
        rng, key = jr.split(rng)

        if isinstance(action_space, gymnasium.spaces.Discrete):
            return int(jr.randint(key, (), discrete_low, discrete_high))
        if isinstance(action_space, gymnasium.spaces.Box):
            if integer_box:
                return np.asarray(
                    jr.randint(key, action_space.shape, low, high, dtype=jnp.int32),
                    dtype=action_dtype,
                )
            return _sample_finite_box(key, low, high)
        if isinstance(action_space, gymnasium.spaces.MultiDiscrete):
            samples = np.fromiter(
                (
                    int(
                        jr.randint(
                            jr.fold_in(key, index),
                            (),
                            int(starts[index]),
                            int(starts[index]) + int(counts[index]),
                        )
                    )
                    for index in range(action_dim)
                ),
                dtype=action_dtype,
                count=action_dim,
            )
            return samples.reshape(action_space.shape)
        raise AssertionError("action-space validation and dispatch diverged")

    return policy


def make_random_policy(env: gymnasium.Env[Any, Any], seed: int = 0) -> Callable[[Array], Any]:
    """Create a random action policy for an environment.

    Integer Box actions preserve the space's dtype and inclusive bounds. Their
    bounds, exclusive upper bound, and per-coordinate range must fit signed
    int32, matching the JAX randint domain used for discrete exploration.

    Args:
        env: Gymnasium environment
        seed: Random seed

    Returns:
        A callable that takes an observation and returns a random action
    """
    seed = require_jax_seed(seed)
    return _make_random_policy(env, jr.key(seed))


def make_epsilon_greedy_policy(
    base_policy: Callable[[Array], Any],
    env: gymnasium.Env[Any, Any],
    epsilon: float = 0.1,
    seed: int = 0,
) -> Callable[[Array], Any]:
    """Wrap a policy with epsilon-greedy exploration.

    The coin flip and the random action share one ``threefry2x32`` root named
    by ``seed``. Random actions are a fold of that root, not ``jr.key(seed + 1)``.
    The next integer is another experiment's seed, so the old derivation made
    seed ``S`` replay the random policy recorded as seed ``S + 1``. The uint32
    maximum used ``fold_in`` instead, so the last seed was not the same
    function of its id. A process-wide PRNG default does not retarget the root.

    Args:
        base_policy: The greedy policy to wrap
        env: Gymnasium environment (for random action sampling)
        epsilon: Probability of taking a random action
        seed: Random seed

    Returns:
        Epsilon-greedy policy
    """
    if not callable(base_policy):
        raise ValueError("base_policy must be callable")
    epsilon = validated_float32_scalar("epsilon", epsilon, lower=0.0, upper=1.0)
    seed = require_jax_seed(seed)
    rng = jr.key(seed, impl="threefry2x32")
    random_rng = jr.fold_in(rng, _EPSILON_GREEDY_RANDOM_STREAM)
    random_policy = _make_random_policy(env, random_rng)

    def policy(obs: Array) -> Any:
        nonlocal rng
        rng, key = jr.split(rng)

        if jr.uniform(key) < epsilon:
            return random_policy(obs)
        return base_policy(obs)

    return policy


def collect_trajectory(
    env: gymnasium.Env[Any, Any],
    policy: Callable[[Array], Any] | None,
    num_steps: int,
    mode: PredictionMode = PredictionMode.REWARD,
    include_action_in_features: bool = True,
    seed: int = 0,
    value_estimator: Callable[[Array], float] | None = None,
    gamma: float = 0.99,
) -> tuple[Array, Array]:
    """Collect a trajectory from a Gymnasium environment.

    This uses a Python loop to interact with the environment and collects
    observations and targets into JAX arrays that can be used with scan-based
    learning.

    Args:
        env: Gymnasium environment instance
        policy: Action selection function. If None, uses random policy
        num_steps: Number of steps to collect
        mode: What to predict (REWARD, NEXT_STATE, VALUE). VALUE targets
            are ``reward + gamma * value_estimator(next_obs)`` when a
            ``value_estimator`` is supplied (``reward`` alone on
            termination); without one the documented zero bootstrap makes
            targets equal immediate reward. Use :class:`TDStream` for
            targets that bootstrap from a learner updated during collection.
        include_action_in_features: If True, features = concat(obs, action)
        seed: Random seed for environment resets and random policy
        value_estimator: Optional fixed state-value function ``V(next_obs)``
            used only by VALUE mode for the TD bootstrap
        gamma: Discount factor used only by VALUE mode

    Returns:
        Tuple of (observations, targets) as JAX arrays with shape
        (num_steps, feature_dim) and (num_steps, target_dim)
    """
    num_steps = _require_positive_int32("num_steps", num_steps)
    mode = _require_mode(mode)
    include_action_in_features = _require_exact_bool(
        "include_action_in_features", include_action_in_features
    )
    seed = require_jax_seed(seed)
    gamma = validated_float32_scalar("gamma", gamma, lower=0.0, upper=1.0)
    if policy is not None and not callable(policy):
        raise ValueError("policy must be callable or None")
    if value_estimator is not None and not callable(value_estimator):
        raise ValueError("value_estimator must be callable or None")
    observation_dim = _flatten_space(env.observation_space)
    action_dim = _flatten_space(env.action_space)
    feature_dim = observation_dim + action_dim if include_action_in_features else observation_dim
    target_dim = observation_dim if mode is PredictionMode.NEXT_STATE else 1
    _require_float32_allocation(
        "trajectory output", num_steps * (feature_dim + target_dim)
    )
    if policy is None:
        policy = make_random_policy(env, seed)

    observations = []
    targets = []

    reset_count = 0
    raw_obs, _ = env.reset(seed=seed + reset_count)
    reset_count += 1
    current_obs = _flatten_observation(raw_obs, env.observation_space)

    for _ in range(num_steps):
        action = policy(current_obs)
        flat_action = _flatten_action(action, env.action_space)

        raw_next_obs, reward, terminated, truncated, info = env.step(action)
        next_obs, reset_obs = _transition_observations(
            raw_next_obs, info, env.observation_space, done=terminated or truncated,
            same_step_autoreset=_same_step_autoreset(env) if terminated or truncated else False,
        )

        # Construct features
        if include_action_in_features:
            features = jnp.concatenate([current_obs, flat_action])
        else:
            features = current_obs

        # Construct target based on mode
        if mode == PredictionMode.REWARD:
            target = _float32_scalar_target(reward)
        elif mode == PredictionMode.NEXT_STATE:
            target = next_obs
        else:  # VALUE mode
            # TD target reward + gamma * V(next); zero bootstrap without an
            # estimator (documented on PredictionMode.VALUE) and on
            # termination, where the post-terminal value is defined as zero.
            if value_estimator is not None and not terminated:
                bootstrap = _discounted_bootstrap(gamma, float(value_estimator(next_obs)))
            else:
                bootstrap = 0.0
            target = _float32_scalar_target(float(reward) + bootstrap)

        observations.append(features)
        targets.append(target)

        if terminated or truncated:
            if reset_obs is not None:
                current_obs = reset_obs
            else:
                raw_obs, _ = env.reset(seed=seed + reset_count)
                reset_count += 1
                current_obs = _flatten_observation(raw_obs, env.observation_space)
        else:
            current_obs = next_obs

    return jnp.stack(observations), jnp.stack(targets)


def learn_from_trajectory(
    learner: LinearLearner,
    observations: Array,
    targets: Array,
    learner_state: LearnerState | None = None,
) -> tuple[LearnerState, Array]:
    """Learn from a pre-collected trajectory using jax.lax.scan.

    This is a JIT-compiled learning function that processes a trajectory
    collected from a Gymnasium environment.

    Args:
        learner: The learner to train
        observations: Array of observations with shape (num_steps, feature_dim)
        targets: Array of targets with shape (num_steps, target_dim)
        learner_state: Initial state (if None, will be initialized)

    Returns:
        Tuple of (final_state, metrics_array). For a plain learner the
        metrics have shape (num_steps, 3) with columns
        [squared_error, error, mean_step_size]; a learner constructed with
        a normalizer emits a fourth column, normalizer_mean_var.
    """
    if type(learner) is not LinearLearner and not isinstance(learner, LinearLearner):
        raise TypeError("learner must be an instance of LinearLearner")
    actual_obs_type = type(cast(object, observations))
    if not (
        actual_obs_type is np.ndarray
        or isinstance(observations, (jax.Array, jax.core.Tracer))
    ):
        raise TypeError("observations must be a trusted array")
    actual_tgt_type = type(cast(object, targets))
    if not (
        actual_tgt_type is np.ndarray
        or isinstance(targets, (jax.Array, jax.core.Tracer))
    ):
        raise TypeError("targets must be a trusted array")
    try:
        obs_ndim = observations.ndim
        tgt_ndim = targets.ndim
        num_steps = int(observations.shape[0])
        target_steps = int(targets.shape[0])
        feature_dim = int(observations.shape[1]) if obs_ndim >= 2 else None
        target_dim = int(targets.shape[1]) if tgt_ndim >= 2 else 1
    except Exception as error:
        raise TypeError("observations and targets must expose trusted shape metadata") from error

    if obs_ndim != 2:
        raise ValueError("observations must be a 2D array of shape (num_steps, feature_dim)")
    if tgt_ndim not in (1, 2):
        raise ValueError("targets must be a 1D or 2D array")
    if not 1 <= num_steps <= _INT32_MAX:
        raise ValueError("observations sequence length must be an integer in [1, 2147483647]")
    if target_steps != num_steps:
        raise ValueError("targets sequence length must match observations sequence length")
    if feature_dim is None or not 1 <= feature_dim <= _INT32_MAX:
        raise ValueError("feature_dim must be an integer in [1, 2147483647]")
    if target_dim is not None and not 1 <= target_dim <= _INT32_MAX:
        raise ValueError("target_dim must be an integer in [1, 2147483647]")

    if observations.dtype != jnp.float32:
        raise TypeError("observations must have dtype float32")
    if targets.dtype != jnp.float32:
        raise TypeError("targets must have dtype float32")

    _require_float32_allocation("observations", num_steps * feature_dim)
    _require_float32_allocation("targets", num_steps * (target_dim if tgt_ndim == 2 else 1))
    _require_float32_allocation("metrics output", num_steps * 4)

    if learner_state is not None:
        if type(learner_state) is not LearnerState:
            raise TypeError("learner_state must be an exact LearnerState")
        if learner_state.weights.ndim != 1 or learner_state.weights.shape[0] != feature_dim:
            raise ValueError(
                f"learner_state.weights shape {learner_state.weights.shape} does not match "
                f"feature_dim={feature_dim}"
            )
        if learner_state.bias.ndim != 0:
            raise ValueError("learner_state.bias must be a scalar")
        # A learner skips non-finite updates, so a poisoned start would otherwise
        # report zero error for the whole trajectory without learning anything.
        for field, value in (("weights", learner_state.weights), ("bias", learner_state.bias)):
            if not isinstance(value, jax.core.Tracer) and not bool(jnp.all(jnp.isfinite(value))):
                raise ValueError(f"learner_state.{field} must be finite")
    else:
        learner_state = learner.init(feature_dim)

    def step_fn(state: LearnerState, inputs: tuple[Array, Array]) -> tuple[LearnerState, Array]:
        obs, target = inputs
        result = learner.update(state, obs, target)
        return result.state, result.metrics

    t0 = time.time()
    final_state, metrics = jax.lax.scan(step_fn, learner_state, (observations, targets))
    jax.block_until_ready((final_state, metrics))  # type: ignore[no-untyped-call]
    elapsed = time.time() - t0
    final_state = final_state.replace(uptime_s=final_state.uptime_s + elapsed)  # type: ignore[attr-defined]

    return final_state, metrics


def learn_from_trajectory_normalized(
    learner: LinearLearner,
    observations: Array,
    targets: Array,
    learner_state: LearnerState | None = None,
) -> tuple[LearnerState, Array]:
    """Learn from a pre-collected trajectory with normalization using jax.lax.scan.

    Backward-compatible alias of :func:`learn_from_trajectory`; normalization
    lives in the learner itself (e.g.
    ``LinearLearner(optimizer=..., normalizer=EMANormalizer())``), so the two
    functions are identical.

    Args:
        learner: The learner to train (should have a normalizer configured)
        observations: Array of observations with shape (num_steps, feature_dim)
        targets: Array of targets with shape (num_steps, target_dim)
        learner_state: Initial state (if None, will be initialized)

    Returns:
        Tuple of (final_state, metrics_array). The column count follows the
        learner: with a normalizer configured, shape (num_steps, 4) with
        columns [squared_error, error, mean_step_size, normalizer_mean_var];
        without one, only the first 3 columns.
    """
    return learn_from_trajectory(learner, observations, targets, learner_state)


class GymnasiumStream:
    """Experience stream from a Gymnasium environment using Python loop.

    This class maintains iterator-based access for online learning scenarios
    where you need to interact with the environment in real-time.

    For batch learning, use collect_trajectory() followed by learn_from_trajectory().

    Attributes:
        mode: Prediction mode (REWARD, NEXT_STATE, VALUE)
        gamma: Discount factor for VALUE mode
        include_action_in_features: Whether to include action in features
        episode_count: Number of completed episodes
    """

    def __init__(
        self,
        env: gymnasium.Env[Any, Any],
        mode: PredictionMode = PredictionMode.REWARD,
        policy: Callable[[Array], Any] | None = None,
        gamma: float = 0.99,
        include_action_in_features: bool = True,
        seed: int = 0,
    ):
        """Initialize the Gymnasium stream.

        Args:
            env: Gymnasium environment instance
            mode: What to predict (REWARD, NEXT_STATE, VALUE)
            policy: Action selection function. If None, uses random policy
            gamma: Discount factor for VALUE mode
            include_action_in_features: If True, features = concat(obs, action).
                If False, features = obs only
            seed: Random seed for environment resets and random policy
        """
        mode = _require_mode(mode)
        include_action_in_features = _require_exact_bool(
            "include_action_in_features", include_action_in_features
        )
        seed = require_jax_seed(seed)
        if policy is not None and not callable(policy):
            raise ValueError("policy must be callable or None")
        gamma = validated_float32_scalar("gamma", gamma, lower=0.0, upper=1.0)
        observation_dim = _flatten_space(env.observation_space)
        action_dim = _flatten_space(env.action_space)
        feature_dim = (
            observation_dim + action_dim
            if include_action_in_features
            else observation_dim
        )
        target_dim = observation_dim if mode is PredictionMode.NEXT_STATE else 1
        _require_float32_allocation("stream feature vector", feature_dim)
        _require_float32_allocation("stream target vector", target_dim)

        selected_policy = make_random_policy(env, seed) if policy is None else policy
        self._env = env
        self._mode = mode
        self._gamma = gamma
        self._include_action_in_features = include_action_in_features
        self._seed = seed
        self._reset_count = 0
        self._policy = selected_policy
        self._obs_dim = observation_dim
        self._action_dim = action_dim
        self._feature_dim = feature_dim
        self._target_dim = target_dim

        self._current_obs: Array | None = None
        self._episode_count = 0
        self._step_count = 0
        self._value_estimator: Callable[[Array], float] | None = None

    @property
    def feature_dim(self) -> int:
        """Return the dimension of feature vectors."""
        return self._feature_dim

    @property
    def target_dim(self) -> int:
        """Return the dimension of target vectors."""
        return self._target_dim

    @property
    def episode_count(self) -> int:
        """Return the number of completed episodes."""
        return self._episode_count

    @property
    def step_count(self) -> int:
        """Return the total number of steps taken."""
        return self._step_count

    @property
    def mode(self) -> PredictionMode:
        """Return the prediction mode."""
        return self._mode

    def set_value_estimator(self, estimator: Callable[[Array], float]) -> None:
        """Set the value estimator for proper TD learning in VALUE mode."""
        if not callable(estimator):
            raise ValueError("estimator must be callable")
        self._value_estimator = estimator

    def _get_reset_seed(self) -> int:
        """Get the seed for the next environment reset."""
        seed = self._seed + self._reset_count
        self._reset_count += 1
        return seed

    def _construct_features(self, obs: Array, action: Array) -> Array:
        """Construct feature vector from observation and action."""
        if self._include_action_in_features:
            return jnp.concatenate([obs, action])
        return obs

    def _construct_target(
        self,
        reward: float,
        next_obs: Array,
        terminated: bool,
    ) -> Array:
        """Construct target based on prediction mode."""
        if self._mode == PredictionMode.REWARD:
            return _float32_scalar_target(reward)

        elif self._mode == PredictionMode.NEXT_STATE:
            return next_obs

        elif self._mode == PredictionMode.VALUE:
            if terminated:
                return _float32_scalar_target(reward)

            if self._value_estimator is not None:
                next_value = self._value_estimator(next_obs)
            else:
                next_value = 0.0

            target = reward + _discounted_bootstrap(self._gamma, next_value)
            return _float32_scalar_target(target)

        else:
            raise ValueError(f"Unknown mode: {self._mode}")

    def __iter__(self) -> Iterator[TimeStep]:
        """Return self as iterator."""
        return self

    def __next__(self) -> TimeStep:
        """Generate the next time step."""
        if self._current_obs is None:
            raw_obs, _ = self._env.reset(seed=self._get_reset_seed())
            self._current_obs = _flatten_observation(raw_obs, self._env.observation_space)

        action = self._policy(self._current_obs)
        flat_action = _flatten_action(action, self._env.action_space)

        raw_next_obs, reward, terminated, truncated, info = self._env.step(action)
        next_obs, reset_obs = _transition_observations(
            raw_next_obs, info, self._env.observation_space, done=terminated or truncated,
            same_step_autoreset=(
                _same_step_autoreset(self._env) if terminated or truncated else False
            ),
        )

        features = self._construct_features(self._current_obs, flat_action)
        target = self._construct_target(float(reward), next_obs, terminated)

        self._step_count += 1

        if terminated or truncated:
            self._episode_count += 1
            self._current_obs = reset_obs
        else:
            self._current_obs = next_obs

        return TimeStep(observation=features, target=target)


class TDStream:
    """Experience stream for proper TD learning with value function bootstrap.

    This stream integrates with a learner to use its predictions for
    bootstrapping in TD targets.

    Usage:
        stream = TDStream(env)
        learner = LinearLearner(optimizer=IDBD())
        state = learner.init(stream.feature_dim)

        for step, timestep in enumerate(stream):
            result = learner.update(state, timestep.observation, timestep.target)
            state = result.state
            stream.update_value_function(lambda x: learner.predict(state, x))
    """

    def __init__(
        self,
        env: gymnasium.Env[Any, Any],
        policy: Callable[[Array], Any] | None = None,
        gamma: float = 0.99,
        include_action_in_features: bool = False,
        seed: int = 0,
    ):
        """Initialize the TD stream.

        Args:
            env: Gymnasium environment instance
            policy: Action selection function. If None, uses random policy
            gamma: Discount factor
            include_action_in_features: If True, learn Q(s,a). If False, learn V(s)
            seed: Random seed
        """
        include_action_in_features = _require_exact_bool(
            "include_action_in_features", include_action_in_features
        )
        seed = require_jax_seed(seed)
        if policy is not None and not callable(policy):
            raise ValueError("policy must be callable or None")
        gamma = validated_float32_scalar("gamma", gamma, lower=0.0, upper=1.0)
        observation_dim = _flatten_space(env.observation_space)
        action_dim = _flatten_space(env.action_space)
        feature_dim = (
            observation_dim + action_dim
            if include_action_in_features
            else observation_dim
        )
        _require_float32_allocation("TD stream feature vector", feature_dim)

        selected_policy = make_random_policy(env, seed) if policy is None else policy
        self._env = env
        self._gamma = gamma
        self._include_action_in_features = include_action_in_features
        self._seed = seed
        self._reset_count = 0
        self._policy = selected_policy
        self._obs_dim = observation_dim
        self._action_dim = action_dim
        self._feature_dim = feature_dim

        self._current_obs: Array | None = None
        self._current_action: Any | None = None
        self._episode_count = 0
        self._step_count = 0
        self._value_fn: Callable[[Array], float] = lambda x: 0.0

    @property
    def feature_dim(self) -> int:
        """Return the dimension of feature vectors."""
        return self._feature_dim

    @property
    def episode_count(self) -> int:
        """Return the number of completed episodes."""
        return self._episode_count

    @property
    def step_count(self) -> int:
        """Return the total number of steps taken."""
        return self._step_count

    def update_value_function(self, value_fn: Callable[[Array], float]) -> None:
        """Update the value function used for TD bootstrapping."""
        if not callable(value_fn):
            raise ValueError("value_fn must be callable")
        self._value_fn = value_fn

    def _get_reset_seed(self) -> int:
        """Get the seed for the next environment reset."""
        seed = self._seed + self._reset_count
        self._reset_count += 1
        return seed

    def _construct_features(self, obs: Array, action: Array) -> Array:
        """Construct feature vector from observation and action."""
        if self._include_action_in_features:
            return jnp.concatenate([obs, action])
        return obs

    def __iter__(self) -> Iterator[TimeStep]:
        """Return self as iterator."""
        return self

    def __next__(self) -> TimeStep:
        """Generate the next time step with a TD or SARSA-style target."""
        if self._current_obs is None:
            raw_obs, _ = self._env.reset(seed=self._get_reset_seed())
            self._current_obs = _flatten_observation(raw_obs, self._env.observation_space)
        if self._current_action is None:
            self._current_action = self._policy(self._current_obs)

        action = self._current_action
        if action is None:
            raise RuntimeError("TDStream has an observation without an owned action")
        flat_action = _flatten_action(action, self._env.action_space)

        raw_next_obs, reward, terminated, truncated, info = self._env.step(action)
        next_obs, reset_obs = _transition_observations(
            raw_next_obs, info, self._env.observation_space, done=terminated or truncated,
            same_step_autoreset=(
                _same_step_autoreset(self._env) if terminated or truncated else False
            ),
        )

        features = self._construct_features(self._current_obs, flat_action)

        if terminated:
            target = _float32_scalar_target(reward)
        else:
            next_action = self._policy(next_obs)
            next_flat_action = _flatten_action(next_action, self._env.action_space)
            next_features = self._construct_features(next_obs, next_flat_action)
            bootstrap = self._value_fn(next_features)
            target_val = float(reward) + _discounted_bootstrap(self._gamma, float(bootstrap))
            target = _float32_scalar_target(target_val)

        self._step_count += 1

        if terminated or truncated:
            self._episode_count += 1
            self._current_obs = reset_obs
            self._current_action = None
        else:
            self._current_obs = next_obs
            self._current_action = next_action

        return TimeStep(observation=features, target=target)


def make_gymnasium_stream(
    env_id: str,
    mode: PredictionMode = PredictionMode.REWARD,
    policy: Callable[[Array], Any] | None = None,
    gamma: float = 0.99,
    include_action_in_features: bool = True,
    seed: int = 0,
    **env_kwargs: Any,
) -> GymnasiumStream:
    """Factory function to create a GymnasiumStream from an environment ID.

    Args:
        env_id: Gymnasium environment ID (e.g., "CartPole-v1")
        mode: What to predict (REWARD, NEXT_STATE, VALUE)
        policy: Action selection function. If None, uses random policy
        gamma: Discount factor for VALUE mode
        include_action_in_features: If True, features = concat(obs, action)
        seed: Random seed
        **env_kwargs: Additional arguments passed to gymnasium.make()

    Returns:
        GymnasiumStream wrapping the environment
    """
    if type(env_id) is not str or not env_id:
        raise ValueError("env_id must be a non-empty exact string")
    mode = _require_mode(mode)
    include_action_in_features = _require_exact_bool(
        "include_action_in_features", include_action_in_features
    )
    seed = require_jax_seed(seed)
    gamma = validated_float32_scalar("gamma", gamma, lower=0.0, upper=1.0)
    if policy is not None and not callable(policy):
        raise ValueError("policy must be callable or None")

    import gymnasium

    env = gymnasium.make(env_id, **env_kwargs)
    try:
        return GymnasiumStream(
            env=env,
            mode=mode,
            policy=policy,
            gamma=gamma,
            include_action_in_features=include_action_in_features,
            seed=seed,
        )
    except Exception:
        try:
            env.close()
        except Exception:
            pass
        raise
