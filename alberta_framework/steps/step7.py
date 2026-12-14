# mypy: disable-error-code="attr-defined,call-arg,comparison-overlap,redundant-cast,unused-ignore"
"""Public Step 7 bounded Dyna planning facade.

Alberta Plan Step 7 (incremental average-reward planning): each real
transition first performs the ordinary Step 6 differential-SARSA control
update and the Step 8 one-step world-model update, then runs a fixed number
of model-generated backups from a bounded replay memory of real transitions
— classic Dyna (Sutton 1990) with pluggable search control.

Search-control strategies (``planning_strategy``):

1. ``random`` — uniform anchor from memory, uniform imagined action.
2. ``reward`` — anchor with the largest stored ``|reward|``; imagined action
   ranked by ``|predicted reward|``.
3. ``surprise`` — anchor with the largest stored model prediction error;
   action ranked by ``|predicted reward|`` plus predicted transition
   magnitude.
4. ``predecessor`` — anchor score adds ``1 / (1 + d)``, where ``d`` is the
   mean-squared distance between the anchor's stored successor and the
   agent's current observation: a soft predecessor test, since exact
   predecessor lookup is unavailable with continuous observations.
5. ``prioritized`` — pops the highest-priority memory entry, backs it up,
   and propagates ``|TD| / (1 + d)`` to predecessor entries: bounded
   prioritized sweeping (Moore & Atkeson 1993).
6. ``learned`` — anchor score is a per-transition utility (an EMA of the
   imagined rollout's ``|TD|``, step ``planning_utility_step_size``) plus a
   fixed ``0.1``-weighted model-surprise bonus.

Non-random strategies pick the imagined action greedily under a model-based
score, so planned backups are off-policy relative to the epsilon-greedy
target; with ``planning_apply_importance_correction`` the imagined parameter
deltas are scaled by a clipped target/behavior probability ratio.  Planning
output is discarded until the world model has absorbed
``planning_warmup_steps`` real transitions.

The facade rejects illegal planning dimensions and scientific scalars
before constructing the Step 6/8 components. Accepted numbers are
canonicalized to builtin ints and floats; legal endpoints stay valid.

References:
    Sutton (1990). "Integrated Architectures for Learning, Planning, and
        Reacting Based on Approximating Dynamic Programming."  (Dyna)
    Moore & Atkeson (1993). "Prioritized Sweeping: Reinforcement Learning
        with Less Data and Less Time."
    Sutton, Bowling, & Pilarski (2022). "The Alberta Plan for AI Research."
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from numbers import Integral
from typing import Any, Literal, cast

import chex
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array

from alberta_framework._seed_validation import require_jax_seed
from alberta_framework.core.average_reward import (
    DifferentialSARSAAgent,
    DifferentialSARSAState,
    DifferentialSARSAUpdateResult,
    _restore_differential_sarsa_result_host_clocks,
)
from alberta_framework.core.normalizers import _saturating_int32_counter_increment
from alberta_framework.core.world_model import (
    OneStepWorldModel,
    WorldModelState,
    WorldModelUpdateResult,
)
from alberta_framework.steps._float32_validation import (
    canonical_float32_storage,
    finite_real_and_float32,
)
from alberta_framework.steps._smoke_record_validation import require_step_shape
from alberta_framework.steps.step6 import (
    Step6DifferentialSARSAConfig,
    make_step6_differential_sarsa_agent,
)
from alberta_framework.steps.step8 import (
    Step8WorldModelConfig,
    make_step8_world_model,
)

Step7PlanningStrategy = Literal[
    "random",
    "reward",
    "surprise",
    "predecessor",
    "prioritized",
    "learned",
]


@dataclass(frozen=True)
class Step7DynaConfig:
    """Config for Step 7 one-step Dyna planning in continuing control.

    The real transition update always happens first. Planning then performs a
    fixed number of model-generated one-step backups, gated by model warmup.
    Each imagined rollout starts from empty eligibility traces, and the
    real-experience traces are restored afterwards. Planning backups improve
    value estimates only: by default they never move the average-reward
    estimate, which is a property of actual behavior in the real environment
    (see ``planning_update_average_reward``).
    """

    control: Step6DifferentialSARSAConfig = field(
        default_factory=Step6DifferentialSARSAConfig
    )
    world_model: Step8WorldModelConfig = field(default_factory=Step8WorldModelConfig)
    planning_steps: int = 1
    planning_rollout_depth: int = 1
    planning_warmup_steps: int = 8
    planning_memory_size: int = 64
    planning_strategy: Step7PlanningStrategy = "random"
    planning_importance_ratio_clip: float = 10.0
    planning_apply_importance_correction: bool = True
    planning_priority_propagation: float = 1.0
    planning_utility_step_size: float = 0.2
    planning_update_average_reward: bool = False

    def __post_init__(self) -> None:
        """Reject illegal planning dimensions and scalars, then canonicalize."""
        _validate_planning_config(self)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        payload = asdict(self)
        payload["control"] = self.control.to_dict()
        payload["world_model"] = self.world_model.to_dict()
        payload["planning_steps"] = int(self.planning_steps)
        payload["planning_rollout_depth"] = int(self.planning_rollout_depth)
        payload["planning_warmup_steps"] = int(self.planning_warmup_steps)
        payload["planning_memory_size"] = int(self.planning_memory_size)
        payload["planning_importance_ratio_clip"] = float(self.planning_importance_ratio_clip)
        payload["planning_priority_propagation"] = float(self.planning_priority_propagation)
        payload["planning_utility_step_size"] = float(self.planning_utility_step_size)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> Step7DynaConfig:
        """Reconstruct from :meth:`to_dict` output.

        Legacy payloads retain their original average-reward planning updates.
        """
        if cls is not Step7DynaConfig:
            raise ValueError("cls must be Step7DynaConfig")
        if type(payload) is not dict:
            raise ValueError("payload must be an actual dict")
        if any(type(key) is not str for key in payload):
            raise ValueError("payload keys must be exact strings")
        data = dict(payload)
        data.setdefault("planning_update_average_reward", True)
        if data.keys() != _STEP7_CONFIG_FIELDS:
            raise ValueError("payload must contain the exact Step7DynaConfig fields")
        if type(data["control"]) is not dict:
            raise ValueError("control payload must be an actual dict")
        if type(data["world_model"]) is not dict:
            raise ValueError("world_model payload must be an actual dict")
        data["control"] = Step6DifferentialSARSAConfig.from_dict(
            cast(dict[str, object], data["control"])
        )
        data["world_model"] = Step8WorldModelConfig.from_dict(
            cast(dict[str, object], data["world_model"])
        )
        return cls(**cast(Any, data))


_INT32_MAX = 2**31 - 1
_STEP7_CONFIG_FIELDS = frozenset(
    {
        "control",
        "world_model",
        "planning_steps",
        "planning_rollout_depth",
        "planning_warmup_steps",
        "planning_memory_size",
        "planning_strategy",
        "planning_importance_ratio_clip",
        "planning_apply_importance_correction",
        "planning_update_average_reward",
        "planning_priority_propagation",
        "planning_utility_step_size",
    }
)
_ACTUAL_INT_TYPES = (int, *(np.dtype(code).type for code in "bBhHiIlLqQpP"))
_ACTUAL_REAL_TYPES = _ACTUAL_INT_TYPES + (
    float,
    Fraction,
    np.dtype("e").type,
    np.dtype("f").type,
    np.dtype("d").type,
    np.dtype("g").type,
)


def _finite_real_and_float32(name: str, value: object) -> tuple[Any, int, int, float]:
    """Validate scalar identity without invoking hooks on its metaclass."""
    actual_type = type(value)
    if not any(actual_type is allowed_type for allowed_type in _ACTUAL_REAL_TYPES):
        mro = type.__getattribute__(actual_type, "__mro__")
        has_real_lineage = actual_type is not bool and any(
            base is int or base is float or base is Fraction for base in mro
        )
        requirement = "finite" if has_real_lineage else "a real number"
        raise ValueError(f"{name} must be {requirement}")
    return finite_real_and_float32(name, value)


def _require_nonnegative_real(name: str, value: object) -> float:
    real, numerator, _, narrowed = _finite_real_and_float32(name, value)
    if real < 0.0 or numerator < 0 or narrowed < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return canonical_float32_storage(real, narrowed)


def _require_positive_real(name: str, value: object) -> float:
    real, numerator, _, narrowed = _finite_real_and_float32(name, value)
    if real <= 0.0 or numerator <= 0 or narrowed <= 0.0:
        raise ValueError(f"{name} must be positive")
    return canonical_float32_storage(real, narrowed)


def _require_unit_interval(name: str, value: object) -> float:
    real, numerator, denominator, narrowed = _finite_real_and_float32(name, value)
    if (
        real < 0.0
        or not real <= 1.0
        or numerator < 0
        or numerator > denominator
        or narrowed < 0.0
        or not narrowed <= 1.0
    ):
        raise ValueError(f"{name} must be in [0, 1]")
    return canonical_float32_storage(real, narrowed)


def _require_int(
    name: str,
    value: object,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    actual_type = type(value)
    if not any(actual_type is allowed_type for allowed_type in _ACTUAL_INT_TYPES):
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


def _validate_planning_config(config: Step7DynaConfig) -> None:
    if type(config) is not Step7DynaConfig:
        raise ValueError("config must be an actual Step7DynaConfig")
    if type(config.control) is not Step6DifferentialSARSAConfig:
        raise ValueError("control must be an actual Step6DifferentialSARSAConfig")
    if type(config.world_model) is not Step8WorldModelConfig:
        raise ValueError("world_model must be an actual Step8WorldModelConfig")
    planning_steps = _require_int(
        "planning_steps",
        config.planning_steps,
        minimum=0,
        maximum=_INT32_MAX,
    )
    planning_rollout_depth = _require_int(
        "planning_rollout_depth",
        config.planning_rollout_depth,
        minimum=1,
        maximum=_INT32_MAX,
    )
    planning_warmup_steps = _require_int(
        "planning_warmup_steps",
        config.planning_warmup_steps,
        minimum=0,
        maximum=_INT32_MAX,
    )
    planning_memory_size = _require_int(
        "planning_memory_size",
        config.planning_memory_size,
        minimum=1,
        # ``memory_count + 1`` is computed in int32 before saturation.
        maximum=_INT32_MAX - 1,
    )
    importance_clip = _require_positive_real(
        "planning_importance_ratio_clip",
        config.planning_importance_ratio_clip,
    )
    propagation = _require_nonnegative_real(
        "planning_priority_propagation",
        config.planning_priority_propagation,
    )
    utility_step = _require_unit_interval(
        "planning_utility_step_size",
        config.planning_utility_step_size,
    )
    if type(config.planning_apply_importance_correction) is not bool:
        raise ValueError("planning_apply_importance_correction must be a built-in bool")
    if type(config.planning_update_average_reward) is not bool:
        raise ValueError("planning_update_average_reward must be a built-in bool")
    strategy = config.planning_strategy
    if type(strategy) is not str:
        raise ValueError("planning_strategy must be an actual string")
    if strategy not in (
        "random",
        "reward",
        "surprise",
        "predecessor",
        "prioritized",
        "learned",
    ):
        raise ValueError(
            "planning_strategy must be random, reward, surprise, predecessor, "
            "prioritized, or learned"
        )
    canonical_strategy = str(strategy)
    if config.world_model.n_actions != config.control.n_actions:
        raise ValueError("world_model.n_actions must equal control.n_actions")
    planning_evaluations = planning_steps * planning_rollout_depth
    if planning_evaluations > _INT32_MAX:
        raise ValueError("derived planning evaluations per update must fit signed int32")
    planning_result_bytes = 33 * planning_steps
    rollout_result_bytes = 8 * planning_evaluations
    if (
        planning_result_bytes > _INT32_MAX
        or rollout_result_bytes > _INT32_MAX
        or planning_result_bytes + rollout_result_bytes > _INT32_MAX
    ):
        raise ValueError("derived Step 7 planning output bytes must fit signed int32")
    memory_scalars = (
        2 * planning_memory_size * config.world_model.observation_dim
        + 4 * planning_memory_size
        + 3
    )
    if memory_scalars > _INT32_MAX or 4 * memory_scalars > _INT32_MAX:
        raise ValueError("derived Step 7 planning-memory bytes must fit signed int32")
    config.control.to_core_config()
    config.world_model.to_core_config()
    object.__setattr__(config, "planning_steps", planning_steps)
    object.__setattr__(config, "planning_rollout_depth", planning_rollout_depth)
    object.__setattr__(config, "planning_warmup_steps", planning_warmup_steps)
    object.__setattr__(config, "planning_memory_size", planning_memory_size)
    object.__setattr__(config, "planning_importance_ratio_clip", importance_clip)
    object.__setattr__(config, "planning_priority_propagation", propagation)
    object.__setattr__(config, "planning_utility_step_size", utility_step)
    object.__setattr__(
        config,
        "planning_apply_importance_correction",
        bool(config.planning_apply_importance_correction),
    )
    object.__setattr__(
        config,
        "planning_update_average_reward",
        bool(config.planning_update_average_reward),
    )
    object.__setattr__(config, "planning_strategy", canonical_strategy)


@chex.dataclass(frozen=True)
class Step7DynaState:
    """Combined Step 7 state."""

    control_state: DifferentialSARSAState
    world_model_state: WorldModelState
    memory_observations: Array
    memory_actions: Array
    memory_rewards: Array
    memory_next_observations: Array
    memory_priorities: Array
    memory_utilities: Array
    memory_count: Array
    memory_position: Array
    step_count: Array


@chex.dataclass(frozen=True)
class Step7DynaUpdateResult:
    """Result from one real transition plus bounded planning."""

    state: Step7DynaState
    real_control_result: DifferentialSARSAUpdateResult
    real_model_result: WorldModelUpdateResult
    planning_td_errors: Array
    planning_rewards: Array
    planning_actions: Array
    planning_priorities: Array
    planning_anchor_indices: Array
    planning_behavior_probs: Array
    planning_target_probs: Array
    planning_importance_ratios: Array
    planning_accepted: Array


@chex.dataclass(frozen=True)
class Step7DynaArrayResult:
    """Scan result for Step 7 Dyna over real transition arrays."""

    state: Step7DynaState
    real_td_errors: Array
    average_rewards: Array
    actions: Array
    model_reward_errors: Array
    model_next_observation_errors: Array
    model_updates_applied: Array
    planning_td_errors: Array
    planning_priorities: Array
    planning_anchor_indices: Array
    planning_behavior_probs: Array
    planning_target_probs: Array
    planning_importance_ratios: Array
    planning_accepted: Array


# The component-config projections are fixed scalar frames, so the
# closed-JSON walk budget is small while still stopping a shared-subtree
# payload from expanding exponentially before the projection comparison.
_MAX_COMPONENT_CONFIG_NODES = 512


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
        if nodes > _MAX_COMPONENT_CONFIG_NODES:
            raise ValueError(f"{name} exceeds the component config node limit")
        if type(item) is dict:
            identity = id(item)
            if identity in active_containers:
                raise ValueError(f"{name} must be an acyclic JSON object")
            active_containers.add(identity)
            mapping = cast(dict[object, object], item)
            if any(type(key) is not str for key in mapping):
                raise ValueError(f"{name} keys must be exact strings")
            if nodes + pending + len(mapping) > _MAX_COMPONENT_CONFIG_NODES:
                raise ValueError(f"{name} exceeds the component config node limit")
            stack.append((False, item))
            pending += len(mapping)
            stack.extend((True, child) for child in mapping.values())
        elif type(item) is list:
            identity = id(item)
            if identity in active_containers:
                raise ValueError(f"{name} must be an acyclic JSON object")
            active_containers.add(identity)
            sequence = cast(list[object], item)
            if nodes + pending + len(sequence) > _MAX_COMPONENT_CONFIG_NODES:
                raise ValueError(f"{name} exceeds the component config node limit")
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
    # Defensive copy: the frozen record must not alias the caller's dict,
    # or later mutation of the input would rewrite the bound config.
    return cast(dict[str, Any], copy.deepcopy(value))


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
            if left != right or math.copysign(1.0, left) != math.copysign(
                1.0, right
            ):
                return False
        elif left != right:
            return False
    return True


@dataclass(frozen=True)
class Step7SmokeResult:
    """Summary returned by :func:`run_step7_smoke`."""

    config: Step7DynaConfig
    steps: int
    seed: int
    real_td_errors_shape: tuple[int, ...]
    planning_td_errors_shape: tuple[int, ...]
    planning_priorities_shape: tuple[int, ...]
    planning_anchor_indices_shape: tuple[int, ...]
    planning_importance_ratios_shape: tuple[int, ...]
    actions_shape: tuple[int, ...]
    finite: bool
    planning_acceptance_count: int
    control_config: dict[str, Any]
    world_model_config: dict[str, Any]

    def __post_init__(self) -> None:
        if type(self) is not Step7SmokeResult:
            raise ValueError("result must be an actual Step7SmokeResult")
        if type(self.config) is not Step7DynaConfig:
            raise ValueError("config must be an actual Step7DynaConfig")
        object.__setattr__(
            self, "steps", _require_int("steps", self.steps, minimum=1, maximum=_INT32_MAX)
        )
        object.__setattr__(self, "seed", require_jax_seed(self.seed, name="seed"))
        for name in (
            "real_td_errors_shape",
            "planning_td_errors_shape",
            "planning_priorities_shape",
            "planning_anchor_indices_shape",
            "planning_importance_ratios_shape",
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
            "planning_acceptance_count",
            _require_int(
                "planning_acceptance_count",
                self.planning_acceptance_count,
                minimum=0,
                maximum=_INT32_MAX,
            ),
        )
        if self.real_td_errors_shape != (self.steps,) or self.actions_shape != (self.steps,):
            raise ValueError("real/action shapes must be exactly (steps,)")
        planning_shape = (self.steps, self.config.planning_steps)
        for name in (
            "planning_td_errors_shape",
            "planning_priorities_shape",
            "planning_anchor_indices_shape",
            "planning_importance_ratios_shape",
        ):
            if getattr(self, name) != planning_shape:
                raise ValueError(f"{name} must be exactly (steps, planning_steps)")
        if self.planning_acceptance_count > self.steps * self.config.planning_steps:
            raise ValueError("planning_acceptance_count exceeds attempted planning backups")
        agent, model = make_step7_components(self.config)
        for name, actual, expected in (
            ("control_config", self.control_config, agent.to_config()),
            ("world_model_config", self.world_model_config, model.to_config()),
        ):
            checked = _require_closed_json_object(name, actual)
            if not _exact_json_matches(checked, expected):
                raise ValueError(
                    f"{name} must match the exact Step7DynaConfig projection"
                )
            object.__setattr__(self, name, checked)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        payload = asdict(self)
        payload["config"] = self.config.to_dict()
        payload["real_td_errors_shape"] = list(self.real_td_errors_shape)
        payload["planning_td_errors_shape"] = list(self.planning_td_errors_shape)
        payload["planning_priorities_shape"] = list(self.planning_priorities_shape)
        payload["planning_anchor_indices_shape"] = list(
            self.planning_anchor_indices_shape
        )
        payload["planning_importance_ratios_shape"] = list(
            self.planning_importance_ratios_shape
        )
        payload["actions_shape"] = list(self.actions_shape)
        return payload


def _trusted_array(
    name: str,
    value: object,
    *,
    shape: tuple[int, ...],
    dtype: Any,
) -> Array:
    actual_type = type(value)
    if not (
        actual_type is np.ndarray
        or issubclass(actual_type, jax.Array)
        or issubclass(actual_type, jax.core.Tracer)
    ):
        raise TypeError(f"{name} must be a trusted array")
    try:
        actual_shape = tuple(value.shape)  # type: ignore[attr-defined]
        actual_dtype = jnp.dtype(value.dtype)  # type: ignore[attr-defined]
    except (AttributeError, TypeError, ValueError) as error:
        raise TypeError(f"{name} must expose trusted shape and dtype metadata") from error
    if actual_shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if actual_dtype != jnp.dtype(dtype):
        raise TypeError(f"{name} must have dtype {jnp.dtype(dtype)}")
    return cast(Array, value)


def _require_typed_key(name: str, value: object) -> Array:
    actual_type = type(value)
    if not (issubclass(actual_type, jax.Array) or issubclass(actual_type, jax.core.Tracer)):
        raise TypeError(f"{name} must be a scalar typed JAX PRNG key")
    try:
        shape = tuple(value.shape)  # type: ignore[attr-defined]
        words = jr.key_data(cast(Array, value))
        implementation = str(jr.key_impl(cast(Array, value)))
    except (AttributeError, TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a scalar typed JAX PRNG key") from error
    if shape != () or words.shape != (2,) or words.dtype != jnp.uint32:
        raise TypeError(f"{name} must be a scalar typed JAX PRNG key")
    if implementation != "threefry2x32":
        raise ValueError(f"{name} must use Threefry2x32")
    return cast(Array, value)


def _require_components(
    config: Step7DynaConfig,
    agent: object,
    model: object,
) -> tuple[DifferentialSARSAAgent, OneStepWorldModel]:
    if type(agent) is not DifferentialSARSAAgent:
        raise TypeError("agent must be an actual DifferentialSARSAAgent")
    if type(model) is not OneStepWorldModel:
        raise TypeError("model must be an actual OneStepWorldModel")
    checked_agent = cast(DifferentialSARSAAgent, agent)
    checked_model = cast(OneStepWorldModel, model)
    if checked_agent.config != config.control.to_core_config():
        raise ValueError("agent config must match Step 7 control config")
    if checked_model.config != config.world_model.to_core_config():
        raise ValueError("model config must match Step 7 world-model config")
    return checked_agent, checked_model


def _validate_step7_state(config: Step7DynaConfig, state: object) -> Step7DynaState:
    if type(state) is not Step7DynaState:
        raise TypeError("state must be an actual Step7DynaState")
    checked = cast(Step7DynaState, state)
    if type(checked.control_state) is not DifferentialSARSAState:
        raise TypeError("state.control_state must be an actual DifferentialSARSAState")
    if type(checked.world_model_state) is not WorldModelState:
        raise TypeError("state.world_model_state must be an actual WorldModelState")
    memory_size = config.planning_memory_size
    observation_dim = config.world_model.observation_dim
    _trusted_array(
        "state.memory_observations",
        checked.memory_observations,
        shape=(memory_size, observation_dim),
        dtype=jnp.float32,
    )
    _trusted_array(
        "state.memory_next_observations",
        checked.memory_next_observations,
        shape=(memory_size, observation_dim),
        dtype=jnp.float32,
    )
    _trusted_array(
        "state.memory_actions", checked.memory_actions, shape=(memory_size,), dtype=jnp.int32
    )
    for name in ("memory_rewards", "memory_priorities", "memory_utilities"):
        _trusted_array(
            f"state.{name}", getattr(checked, name), shape=(memory_size,), dtype=jnp.float32
        )
    for name in ("memory_count", "memory_position", "step_count"):
        _trusted_array(f"state.{name}", getattr(checked, name), shape=(), dtype=jnp.int32)
    return checked


def make_step7_components(
    config: Step7DynaConfig | None = None,
) -> tuple[DifferentialSARSAAgent, OneStepWorldModel]:
    """Create the Step 7 continuing-control agent and world model."""
    cfg = Step7DynaConfig() if config is None else config
    if type(cfg) is not Step7DynaConfig:
        raise TypeError("config must be an actual Step7DynaConfig")
    return (
        make_step6_differential_sarsa_agent(cfg.control),
        make_step8_world_model(cfg.world_model),
    )


def init_step7_state(
    agent: DifferentialSARSAAgent,
    model: OneStepWorldModel,
    *,
    key: Array,
    initial_observation: Array,
    memory_size: int = 64,
) -> Step7DynaState:
    """Initialize and prime the Step 7 state."""
    if type(agent) is not DifferentialSARSAAgent:
        raise TypeError("agent must be an actual DifferentialSARSAAgent")
    if type(model) is not OneStepWorldModel:
        raise TypeError("model must be an actual OneStepWorldModel")
    memory_size = _require_int(
        "memory_size", memory_size, minimum=1, maximum=_INT32_MAX - 1
    )
    feature_dim = model.config.observation_dim
    if model.config.n_actions != agent.config.n_actions:
        raise ValueError("model and agent action counts must match")
    checked_key = _require_typed_key("key", key)
    observation = _trusted_array(
        "initial_observation",
        initial_observation,
        shape=(feature_dim,),
        dtype=jnp.float32,
    )
    memory_scalars = 2 * memory_size * feature_dim + 4 * memory_size + 3
    if memory_scalars > _INT32_MAX or 4 * memory_scalars > _INT32_MAX:
        raise ValueError("derived Step 7 planning-memory bytes must fit signed int32")
    control_key, model_key = jr.split(checked_key)
    control_init = agent.init(feature_dim, control_key)
    control_state, _ = agent.start(control_init, observation)
    # agent.start is jitted, so the host-only lifecycle clocks it carries
    # come back narrowed to float32; restore the exact init values.
    control_state = control_state.replace(  # type: ignore[attr-defined]
        birth_timestamp=control_init.birth_timestamp,
        uptime_s=control_init.uptime_s,
    )
    return Step7DynaState(
        control_state=control_state,
        world_model_state=model.init(model_key),
        memory_observations=jnp.zeros(
            (memory_size, feature_dim),
            dtype=jnp.float32,
        ),
        memory_actions=jnp.zeros((memory_size,), dtype=jnp.int32),
        memory_rewards=jnp.zeros((memory_size,), dtype=jnp.float32),
        memory_next_observations=jnp.zeros(
            (memory_size, feature_dim),
            dtype=jnp.float32,
        ),
        memory_priorities=jnp.zeros((memory_size,), dtype=jnp.float32),
        memory_utilities=jnp.zeros((memory_size,), dtype=jnp.float32),
        memory_count=jnp.array(0, dtype=jnp.int32),
        memory_position=jnp.array(0, dtype=jnp.int32),
        step_count=jnp.array(0, dtype=jnp.int32),
    )


def _select_planning_action(
    state: DifferentialSARSAState,
    n_actions: int,
) -> tuple[Array, Array]:
    key, action_key = jr.split(state.rng_key)
    action = jr.randint(action_key, (), 0, n_actions).astype(jnp.int32)
    return action, key


def _update_control_with_linear_rng(
    agent: DifferentialSARSAAgent,
    state: DifferentialSARSAState,
    reward: Array,
    next_observation: Array,
    *,
    discount: Array | float = 1.0,
) -> DifferentialSARSAUpdateResult:
    """Apply a control backup while advancing its RNG on rejection."""
    # This caller owns the linear reservation contract. Action selection is
    # fail-closed and preserves its key when policy inputs are invalid, while
    # every attempted Step 7 control transaction must still consume the
    # randomness reserved before planning begins.
    next_key, _, _, _ = jr.split(state.rng_key, 4)
    next_action, _ = agent.select_action(state, next_observation)
    advanced_state = cast(
        DifferentialSARSAState,
        state.replace(rng_key=next_key),  # type: ignore[attr-defined]
    )
    return cast(
        DifferentialSARSAUpdateResult,
        jax.lax.cond(
            next_action >= 0,
            lambda: agent.update(
                advanced_state,
                reward,
                next_observation,
                next_action=next_action,
                discount=discount,
            ),
            lambda: agent._rejected_update_result(advanced_state),
        ),
    )


def _score_planning_actions(
    model: OneStepWorldModel,
    model_state: WorldModelState,
    anchor_observation: Array,
    strategy: Step7PlanningStrategy,
    n_actions: int,
) -> tuple[Array, Array]:
    """Score all candidate actions for model-based search control.

    Returns the greedily selected action index and its priority score.  The
    score is exactly the selected action's priority: ``|predicted reward|``
    for the ``reward`` strategy, plus predicted transition magnitude for all
    others.  Non-finite reward predictions propagate into the score through
    the ``|predicted reward|`` term, so downstream finiteness checks still
    observe them.
    """
    actions = jnp.arange(n_actions, dtype=jnp.int32)

    def predict_action(action: Array) -> Array:
        prediction = model.predict(model_state, anchor_observation, action)
        transition_magnitude = _root_mean_square(
            prediction.next_observation - anchor_observation
        )
        reward_priority = jnp.abs(prediction.reward)
        return (
            reward_priority
            if strategy == "reward"
            else reward_priority + transition_magnitude
        )

    priorities = jax.vmap(predict_action)(actions)
    selected = jnp.argmax(priorities).astype(jnp.int32)
    return selected, priorities[selected]


def _root_mean_square(values: Array) -> Array:
    """Return an RMS without overflowing solely in the square reduction."""
    direct = jnp.sqrt(jnp.mean(values * values))
    scale = jnp.max(jnp.abs(values))
    _, exponent = jnp.frexp(scale)
    scaled = jnp.ldexp(values, -exponent)
    stable = jnp.ldexp(jnp.sqrt(jnp.mean(scaled * scaled)), exponent)
    return jnp.where(jnp.isfinite(direct), direct, stable)


def _divide_by_one_plus_mean_square(
    numerator: Array | float,
    values: Array,
    *,
    axis: int,
) -> Array:
    """Evaluate ``numerator / (1 + mean(values**2))`` at finite input range."""
    direct_distance = jnp.mean(values * values, axis=axis)
    direct = numerator / (1.0 + direct_distance)
    scale = jnp.max(jnp.abs(values), axis=axis)
    _, exponent = jnp.frexp(scale)
    normalized = jnp.ldexp(values, -jnp.expand_dims(exponent, axis=axis))
    normalized_mean_square = jnp.mean(normalized * normalized, axis=axis)
    numerator_mantissa, numerator_exponent = jnp.frexp(
        jnp.asarray(numerator, dtype=values.dtype)
    )
    squared_exponent = 2 * exponent
    scaled_denominator = normalized_mean_square + jnp.ldexp(
        jnp.ones_like(normalized_mean_square), -squared_exponent
    )
    stable = jnp.ldexp(
        numerator_mantissa / scaled_denominator,
        numerator_exponent - squared_exponent,
    )
    return jnp.where(jnp.isfinite(direct_distance), direct, stable)


def _store_real_transition(
    state: Step7DynaState,
    observation: Array,
    action: Array,
    reward: Array,
    next_observation: Array,
    priority: Array,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Insert a real transition into the fixed-size planning memory."""
    index = state.memory_position
    memory_size = state.memory_actions.shape[0]
    observations = state.memory_observations.at[index].set(
        jnp.asarray(observation, dtype=jnp.float32).reshape(
            (state.memory_observations.shape[1],)
        )
    )
    actions = state.memory_actions.at[index].set(action.astype(jnp.int32))
    rewards = state.memory_rewards.at[index].set(jnp.asarray(reward, dtype=jnp.float32))
    next_observations = state.memory_next_observations.at[index].set(
        jnp.asarray(next_observation, dtype=jnp.float32).reshape(
            (state.memory_next_observations.shape[1],)
        )
    )
    priorities = state.memory_priorities.at[index].set(
        jnp.asarray(priority, dtype=jnp.float32)
    )
    utilities = state.memory_utilities.at[index].set(
        jnp.asarray(priority, dtype=jnp.float32)
    )
    count = jnp.minimum(state.memory_count + 1, memory_size)
    position = (state.memory_position + 1) % memory_size
    return (
        observations,
        actions,
        rewards,
        next_observations,
        priorities,
        utilities,
        count,
        position,
    )


def _select_planning_anchor(
    memory_observations: Array,
    memory_rewards: Array,
    memory_next_observations: Array,
    memory_priorities: Array,
    memory_utilities: Array,
    memory_count: Array,
    reference_observation: Array,
    key: Array,
    strategy: Step7PlanningStrategy,
) -> tuple[Array, Array, Array]:
    """Select a replay-memory anchor for search control."""
    memory_size = memory_rewards.shape[0]
    valid = jnp.arange(memory_size, dtype=jnp.int32) < memory_count
    safe_scores = jnp.where(valid, 0.0, -jnp.inf)
    random_index = jr.randint(key, (), 0, jnp.maximum(memory_count, 1)).astype(jnp.int32)

    reward_scores = jnp.where(valid, jnp.abs(memory_rewards), -jnp.inf)
    surprise_scores = jnp.where(valid, memory_priorities, -jnp.inf)
    # Learned search control: per-anchor utility is an EMA of imagined-rollout
    # |TD| (seeded at insertion with the model prediction error).  The fixed
    # 0.1 bonus is a hand-set blend, not a learned quantity; it keeps the
    # ranking tilted toward high-model-surprise anchors after utilities adapt.
    learned_scores = jnp.where(
        valid,
        memory_utilities + 0.1 * memory_priorities,
        -jnp.inf,
    )
    predecessor_similarity = _divide_by_one_plus_mean_square(
        1.0,
        memory_next_observations - reference_observation[None, :],
        axis=1,
    )
    # 1/(1 + d) is a bounded similarity kernel on the mean-squared distance
    # between each stored successor and the reference observation — a soft
    # predecessor test for continuous observations (exact predecessor lookup
    # is unavailable), maximal for transitions that lead exactly here.
    predecessor_scores = jnp.where(
        valid,
        memory_priorities + predecessor_similarity,
        -jnp.inf,
    )
    priority_scores = (
        reward_scores
        if strategy == "reward"
        else predecessor_scores
        if strategy in ("predecessor", "prioritized")
        else learned_scores
        if strategy == "learned"
        else surprise_scores
    )
    priority_index = jnp.argmax(priority_scores).astype(jnp.int32)
    index = jnp.where(strategy == "random", random_index, priority_index).astype(jnp.int32)
    score = jnp.where(
        strategy == "random",
        safe_scores[index],
        priority_scores[index],
    )
    anchor = memory_observations[index]
    return anchor, index, jnp.where(memory_count > 0, score, 0.0)


def _skip_zero_scale(scale: Array, value: Array) -> Array:
    """Return ``scale * value``, or exact zero when ``scale`` is zero.

    A zero blend weight means the term is not applied at all, so it must
    contribute zero even when ``value`` is non-finite.  Taking the raw
    product first turns ``0 * inf`` into ``NaN``.
    """
    return jnp.where(scale == 0.0, jnp.zeros_like(value), scale * value)


def _update_planning_utility(
    memory_utilities: Array,
    index: Array,
    td_signal: Array,
    step_size: float,
) -> Array:
    """Update learned search-control utility for a planned transition.

    Both blend weights are skipped at exactly zero.  ``step_size`` is a
    validated unit-interval real, so ``0.0`` (freeze the utility) and
    ``1.0`` (replace it outright) are both admissible, while
    ``td_signal`` comes from an unclamped imagined rollout and can be
    non-finite.  Without the skip, the ignored term's ``0 * inf`` wrote
    ``NaN`` into the stored utility, and a ``NaN`` utility poisons the
    ``learned`` strategy's ranking for the rest of the run.
    """
    alpha = jnp.asarray(step_size, dtype=jnp.float32)
    old_utility = memory_utilities[index]
    retained = _skip_zero_scale(1.0 - alpha, old_utility)
    applied = _skip_zero_scale(alpha, jnp.abs(td_signal))
    new_utility = retained + applied
    return memory_utilities.at[index].set(new_utility)


def _pop_prioritized_planning_anchor(
    memory_observations: Array,
    memory_priorities: Array,
    memory_count: Array,
) -> tuple[Array, Array, Array, Array]:
    """Pop the highest-priority replay item from the bounded planning queue."""
    memory_size = memory_priorities.shape[0]
    valid = jnp.arange(memory_size, dtype=jnp.int32) < memory_count
    scores = jnp.where(valid, memory_priorities, -jnp.inf)
    index = jnp.argmax(scores).astype(jnp.int32)
    priority = jnp.where(memory_count > 0, scores[index], 0.0)
    queue = memory_priorities.at[index].set(0.0)
    return memory_observations[index], index, priority, queue


def _propagate_predecessor_priorities(
    memory_next_observations: Array,
    memory_priorities: Array,
    memory_count: Array,
    anchor_observation: Array,
    td_error: Array,
    propagation_scale: float,
) -> Array:
    """Propagate backup priority to predecessor transitions in the queue.

    ``propagation_scale`` is a validated non-negative real, so ``0.0``
    (propagation disabled) is admissible, while ``td_error`` comes from an
    unclamped imagined rollout and can be non-finite.  The scale is skipped
    at exactly zero: the raw ``0 * inf`` produced ``NaN``, and because
    ``jnp.maximum`` propagates ``NaN`` that wrote ``NaN`` over every live
    queue priority — so disabling propagation destroyed the queue instead
    of leaving it alone.
    """
    memory_size = memory_priorities.shape[0]
    valid = jnp.arange(memory_size, dtype=jnp.int32) < memory_count
    scale = jnp.asarray(propagation_scale, dtype=jnp.float32)
    magnitude = jnp.abs(td_error)
    # Keep the original (scale * |td|) / (1 + d) association on finite direct
    # distances, while still short-circuiting the disabled zero-scale lane.
    scaled = jnp.where(scale == 0.0, jnp.zeros_like(magnitude), scale * magnitude)
    propagated = _divide_by_one_plus_mean_square(
        scaled,
        memory_next_observations - anchor_observation[None, :],
        axis=1,
    )
    return jnp.where(valid, jnp.maximum(memory_priorities, propagated), memory_priorities)


def _epsilon_greedy_action_probability(
    agent: DifferentialSARSAAgent,
    state: DifferentialSARSAState,
    observation: Array,
    action: Array,
) -> Array:
    """Return the current epsilon-greedy target-policy probability."""
    q_values = agent.q_values(state, observation)
    max_q = jnp.max(q_values)
    greedy_mask = jnp.isclose(q_values, max_q)
    greedy_count = jnp.maximum(jnp.sum(greedy_mask), 1)
    action_is_greedy = greedy_mask[action.astype(jnp.int32)]
    random_prob = state.epsilon / agent.config.n_actions
    greedy_prob = (1.0 - state.epsilon) / greedy_count
    return random_prob + jnp.where(action_is_greedy, greedy_prob, 0.0)


def _maybe_accept_planning_state(
    accepted: Array,
    new_state: DifferentialSARSAState,
    old_state: DifferentialSARSAState,
) -> DifferentialSARSAState:
    return cast(
        DifferentialSARSAState,
        jax.tree_util.tree_map(
            lambda new, old: jnp.where(accepted, new, old),
            new_state,
            old_state,
        ),
    )


def _apply_planning_importance_correction(
    old_state: DifferentialSARSAState,
    planned_state: DifferentialSARSAState,
    importance_ratio: Array,
) -> DifferentialSARSAState:
    """Scale imagined SARSA parameter and trace deltas by an IS ratio."""
    rho = jnp.asarray(importance_ratio, dtype=jnp.float32)
    return cast(
        DifferentialSARSAState,
        planned_state.replace(  # type: ignore[attr-defined]
            q_weights=old_state.q_weights
            + _skip_zero_scale(rho, planned_state.q_weights - old_state.q_weights),
            q_bias=old_state.q_bias
            + _skip_zero_scale(rho, planned_state.q_bias - old_state.q_bias),
            q_trace_weights=old_state.q_trace_weights
            + _skip_zero_scale(
                rho, planned_state.q_trace_weights - old_state.q_trace_weights
            ),
            q_trace_bias=old_state.q_trace_bias
            + _skip_zero_scale(rho, planned_state.q_trace_bias - old_state.q_trace_bias),
            average_reward=old_state.average_reward
            + _skip_zero_scale(
                rho, planned_state.average_reward - old_state.average_reward
            ),
        ),
    )


def step7_update(
    config: Step7DynaConfig,
    agent: DifferentialSARSAAgent,
    model: OneStepWorldModel,
    state: Step7DynaState,
    reward: Array,
    next_observation: Array,
) -> Step7DynaUpdateResult:
    """Run one foreground real update plus bounded background planning."""
    if type(config) is not Step7DynaConfig:
        raise TypeError("config must be an actual Step7DynaConfig")
    agent, model = _require_components(config, agent, model)
    state = _validate_step7_state(config, state)
    reward = _trusted_array("reward", reward, shape=(), dtype=jnp.float32)
    next_observation = _trusted_array(
        "next_observation",
        next_observation,
        shape=(config.world_model.observation_dim,),
        dtype=jnp.float32,
    )
    real_observation = state.control_state.last_observation
    real_action = state.control_state.last_action
    real_model_result = model.update(
        state.world_model_state,
        real_observation,
        real_action,
        reward,
        next_observation,
    )
    if config.planning_steps == 0:
        # Preserve the exact real-only path, including transactional RNG
        # rollback, when no planning work is requested.
        real_control_result = agent.update(
            state.control_state,
            reward,
            next_observation,
        )
    else:
        # The planner must start below the real action selection's reserved
        # child even when the real numerical update rolls back.
        real_control_result = _update_control_with_linear_rng(
            agent,
            state.control_state,
            reward,
            next_observation,
        )
    control_after_real = real_control_result.state
    model_state = cast(WorldModelState, real_model_result.state)
    planning_ready = model_state.step_count >= config.planning_warmup_steps
    (
        memory_observations,
        memory_actions,
        memory_rewards,
        memory_next_observations,
        memory_priorities,
        memory_utilities,
        memory_count,
        memory_position,
    ) = _store_real_transition(
        state,
        real_observation,
        real_action,
        reward,
        next_observation,
        real_model_result.prediction_error,
    )

    def planning_step(
        carry: tuple[DifferentialSARSAState, Array, Array],
        _: Array,
    ) -> tuple[tuple[DifferentialSARSAState, Array, Array], tuple[Array, ...]]:
        carry_state, queue_priorities, utility_values = carry
        random_action, key = _select_planning_action(
            carry_state,
            config.control.n_actions,
        )
        key, anchor_key = jr.split(key)
        replay_anchor, replay_index, replay_priority = _select_planning_anchor(
            memory_observations,
            memory_rewards,
            memory_next_observations,
            queue_priorities,
            utility_values,
            memory_count,
            control_after_real.last_observation,
            anchor_key,
            config.planning_strategy,
        )
        (
            prioritized_anchor,
            prioritized_index,
            prioritized_priority,
            popped_queue_priorities,
        ) = _pop_prioritized_planning_anchor(
            memory_observations,
            queue_priorities,
            memory_count,
        )
        anchor_observation = jnp.where(
            config.planning_strategy == "prioritized",
            prioritized_anchor,
            replay_anchor,
        )
        anchor_index = jnp.where(
            config.planning_strategy == "prioritized",
            prioritized_index,
            replay_index,
        )
        anchor_priority = jnp.where(
            config.planning_strategy == "prioritized",
            prioritized_priority,
            replay_priority,
        )
        ranked_action, priority = _score_planning_actions(
            model,
            model_state,
            anchor_observation,
            config.planning_strategy
            if config.planning_strategy != "random"
            else "surprise",
            config.control.n_actions,
        )
        action = jnp.where(
            config.planning_strategy == "random",
            random_action,
            ranked_action,
        ).astype(jnp.int32)
        behavior_prob = jnp.where(
            config.planning_strategy == "random",
            1.0 / config.control.n_actions,
            1.0,
        )
        target_prob = _epsilon_greedy_action_probability(
            agent,
            carry_state,
            anchor_observation,
            action,
        )
        # The 1e-6 floor only guards the division: behavior_prob is either
        # 1/n_actions (random strategy) or 1.0 (deterministic ranked action),
        # so the floor never binds in practice.
        importance_ratio = jnp.minimum(
            target_prob / jnp.maximum(behavior_prob, 1e-6),
            config.planning_importance_ratio_clip,
        )
        priority = jnp.where(
            config.planning_strategy == "random",
            anchor_priority,
            anchor_priority + priority,
        )
        def rollout_step(
            rollout_carry: tuple[DifferentialSARSAState, Array, Array, Array],
            _: Array,
        ) -> tuple[
            tuple[DifferentialSARSAState, Array, Array, Array], tuple[Array, Array, Array]
        ]:
            rollout_state, rollout_observation, rollout_action, rollout_key = (
                rollout_carry
            )
            prediction = model.predict(
                model_state,
                rollout_observation,
                rollout_action,
            )
            temp_state = rollout_state.replace(  # type: ignore[attr-defined]
                last_observation=rollout_observation,
                last_action=rollout_action,
                rng_key=rollout_key,
            )
            planned = _update_control_with_linear_rng(
                agent,
                temp_state,
                prediction.reward,
                prediction.next_observation,
            )
            planned_state = planned.state
            if not config.planning_update_average_reward:
                # Planning backups improve value estimates only: restore the
                # pre-backup reward-rate estimate so imagined rewards can
                # never move rbar (Step 9 documents the same doctrine in
                # ``dreams_update_average_reward``).
                planned_state = planned_state.replace(  # type: ignore[attr-defined]
                    average_reward=temp_state.average_reward
                )
            return (
                planned_state,
                prediction.next_observation,
                planned.action,
                planned_state.rng_key,
            ), (planned.td_error, prediction.reward, planned.update_applied)

        # An imagined rollout starts from empty eligibility: the real traces
        # must neither receive imagined TD errors nor absorb imagined
        # gradients that the next real TD error would then credit.
        rollout_start_state = carry_state.replace(  # type: ignore[attr-defined]
            q_trace_weights=jnp.zeros_like(carry_state.q_trace_weights),
            q_trace_bias=jnp.zeros_like(carry_state.q_trace_bias),
        )
        (
            (rollout_state, _rollout_observation, _rollout_action, _rollout_key),
            (rollout_td_errors, rollout_rewards, rollout_updates_applied),
        ) = jax.lax.scan(
            rollout_step,
            (rollout_start_state, anchor_observation, action, key),
            jnp.arange(config.planning_rollout_depth, dtype=jnp.int32),
        )
        # A backup counts as accepted only if the core learner actually applied
        # every imagined update; a rolled-back update leaves the state
        # unchanged and must not be reported as planning progress.
        rollout_accepted = planning_ready & jnp.all(rollout_updates_applied)
        rollout_td_signal = jnp.sum(rollout_td_errors)
        root_reward = rollout_rewards[0]
        restored_state = cast(
            DifferentialSARSAState,
            rollout_state.replace(  # type: ignore[attr-defined]
                last_observation=control_after_real.last_observation,
                last_action=control_after_real.last_action,
                epsilon=control_after_real.epsilon,
                step_count=control_after_real.step_count,
                step_words=control_after_real.step_words,
                q_trace_weights=carry_state.q_trace_weights,
                q_trace_bias=carry_state.q_trace_bias,
                previous_discount=carry_state.previous_discount,
            ),
        )
        corrected_state = jax.lax.cond(
            config.planning_apply_importance_correction,
            lambda: _apply_planning_importance_correction(
                carry_state,
                restored_state,
                importance_ratio,
            ),
            lambda: restored_state,
        )
        next_state = _maybe_accept_planning_state(
            rollout_accepted,
            corrected_state,
            carry_state,
        )
        # Always thread the advanced RNG key: even when the planning output is
        # rejected (pre-warmup gate), reverting to the old key would freeze the
        # stream and make every rejected iteration re-sample identical
        # anchors/actions.
        next_state = cast(
            DifferentialSARSAState,
            next_state.replace(  # type: ignore[attr-defined]
                rng_key=corrected_state.rng_key
            ),
        )
        propagated_queue_priorities = _propagate_predecessor_priorities(
            memory_next_observations,
            popped_queue_priorities,
            memory_count,
            anchor_observation,
            rollout_td_signal,
            config.planning_priority_propagation,
        )
        next_queue_priorities = jnp.where(
            rollout_accepted & (config.planning_strategy == "prioritized"),
            propagated_queue_priorities,
            queue_priorities,
        )
        updated_utility_values = _update_planning_utility(
            utility_values,
            anchor_index,
            rollout_td_signal,
            config.planning_utility_step_size,
        )
        next_utility_values = jnp.where(
            rollout_accepted & (config.planning_strategy == "learned"),
            updated_utility_values,
            utility_values,
        )
        return (next_state, next_queue_priorities, next_utility_values), (
            jnp.where(planning_ready, rollout_td_signal, 0.0),
            jnp.where(planning_ready, root_reward, 0.0),
            action,
            jnp.where(planning_ready, priority, 0.0),
            jnp.where(planning_ready, anchor_index, -1),
            jnp.where(planning_ready, behavior_prob, 0.0),
            jnp.where(planning_ready, target_prob, 0.0),
            jnp.where(planning_ready, importance_ratio, 0.0),
            rollout_accepted,
        )

    (
        (planned_state, planned_memory_priorities, planned_memory_utilities),
        (
            planning_td_errors,
            planning_rewards,
            planning_actions,
            planning_priorities,
            planning_anchor_indices,
            planning_behavior_probs,
            planning_target_probs,
            planning_importance_ratios,
            planning_accepted,
        ),
    ) = jax.lax.scan(
        planning_step,
        (control_after_real, memory_priorities, memory_utilities),
        jnp.arange(config.planning_steps, dtype=jnp.int32),
    )
    planning_accepted = planning_accepted.astype(jnp.bool_)
    # The real control and model updates are jitted, so their host-only
    # lifecycle clocks come back narrowed to float32. One foreground
    # transition advances neither clock, so restore the exact incoming
    # values on the returned state.
    control_state = planned_state.replace(  # type: ignore[attr-defined]
        birth_timestamp=state.control_state.birth_timestamp,
        uptime_s=state.control_state.uptime_s,
    )
    model_state = model_state.replace(  # type: ignore[attr-defined]
        learner_state=model_state.learner_state.replace(  # type: ignore[attr-defined]
            birth_timestamp=state.world_model_state.learner_state.birth_timestamp,
            uptime_s=state.world_model_state.learner_state.uptime_s,
        ),
    )
    new_state = Step7DynaState(
        control_state=control_state,
        world_model_state=model_state,
        memory_observations=memory_observations,
        memory_actions=memory_actions,
        memory_rewards=memory_rewards,
        memory_next_observations=memory_next_observations,
        memory_priorities=planned_memory_priorities,
        memory_utilities=planned_memory_utilities,
        memory_count=memory_count,
        memory_position=memory_position,
        step_count=_saturating_int32_counter_increment(state.step_count),
    )
    return Step7DynaUpdateResult(
        state=new_state,
        real_control_result=_restore_differential_sarsa_result_host_clocks(
            real_control_result, state.control_state
        ),
        real_model_result=real_model_result,
        planning_td_errors=planning_td_errors,
        planning_rewards=planning_rewards,
        planning_actions=planning_actions,
        planning_priorities=planning_priorities,
        planning_anchor_indices=planning_anchor_indices,
        planning_behavior_probs=planning_behavior_probs,
        planning_target_probs=planning_target_probs,
        planning_importance_ratios=planning_importance_ratios,
        planning_accepted=planning_accepted,
    )


def run_step7_scan(
    config: Step7DynaConfig,
    agent: DifferentialSARSAAgent,
    model: OneStepWorldModel,
    state: Step7DynaState,
    rewards: Array,
    next_observations: Array,
) -> Step7DynaArrayResult:
    """Run Step 7 Dyna over real continuing transition arrays."""
    if type(config) is not Step7DynaConfig:
        raise TypeError("config must be an actual Step7DynaConfig")
    agent, model = _require_components(config, agent, model)
    state = _validate_step7_state(config, state)
    actual_type = type(rewards)
    if not (
        actual_type is np.ndarray
        or issubclass(actual_type, jax.Array)
        or issubclass(actual_type, jax.core.Tracer)
    ):
        raise TypeError("rewards must be a trusted array")
    try:
        steps = int(rewards.shape[0])
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise TypeError("rewards must expose trusted shape metadata") from error
    if not 1 <= steps <= _INT32_MAX:
        raise ValueError("rewards must contain between 1 and signed-int32 steps")
    rewards = _trusted_array("rewards", rewards, shape=(steps,), dtype=jnp.float32)
    next_observations = _trusted_array(
        "next_observations",
        next_observations,
        shape=(steps, config.world_model.observation_dim),
        dtype=jnp.float32,
    )

    def scan_step(
        carry: Step7DynaState,
        inputs: tuple[Array, Array],
    ) -> tuple[Step7DynaState, tuple[Array, ...]]:
        reward, next_observation = inputs
        result = step7_update(config, agent, model, carry, reward, next_observation)
        return result.state, (
            result.real_control_result.td_error,
            result.real_control_result.average_reward,
            result.real_control_result.action,
            result.real_model_result.reward_error,
            result.real_model_result.next_observation_errors,
            result.real_model_result.update_applied,
            result.planning_td_errors,
            result.planning_priorities,
            result.planning_anchor_indices,
            result.planning_behavior_probs,
            result.planning_target_probs,
            result.planning_importance_ratios,
            result.planning_accepted,
        )

    t0 = time.time()
    final_state, (
        real_td_errors,
        average_rewards,
        actions,
        model_reward_errors,
        model_next_observation_errors,
        model_updates_applied,
        planning_td_errors,
        planning_priorities,
        planning_anchor_indices,
        planning_behavior_probs,
        planning_target_probs,
        planning_importance_ratios,
        planning_accepted,
    ) = jax.lax.scan(scan_step, state, (rewards, next_observations))
    elapsed = time.time() - t0
    # Preserve the host-only lifecycle clocks at the batch boundary. The
    # scan restores the model's clocks already (with elapsed time added);
    # the control state passes through the same scan and needs its clocks
    # restored exactly, or its wall-clock birth time comes back narrowed
    # to float32. Control uptime is kept exact here, not advanced by the
    # scan's wall time, so repeated scans of the same state stay equal.
    final_state = final_state.replace(  # type: ignore[attr-defined]
        control_state=final_state.control_state.replace(  # type: ignore[attr-defined]
            birth_timestamp=state.control_state.birth_timestamp,
            uptime_s=state.control_state.uptime_s,
        ),
        world_model_state=final_state.world_model_state.replace(  # type: ignore[attr-defined]
            learner_state=final_state.world_model_state.learner_state.replace(  # type: ignore[attr-defined]
                birth_timestamp=state.world_model_state.learner_state.birth_timestamp,
                uptime_s=state.world_model_state.learner_state.uptime_s + elapsed,
            ),
        ),
    )
    return Step7DynaArrayResult(
        state=final_state,
        real_td_errors=real_td_errors,
        average_rewards=average_rewards,
        actions=actions,
        model_reward_errors=model_reward_errors,
        model_next_observation_errors=model_next_observation_errors,
        model_updates_applied=model_updates_applied,
        planning_td_errors=planning_td_errors,
        planning_priorities=planning_priorities,
        planning_anchor_indices=planning_anchor_indices,
        planning_behavior_probs=planning_behavior_probs,
        planning_target_probs=planning_target_probs,
        planning_importance_ratios=planning_importance_ratios,
        planning_accepted=planning_accepted,
    )


def run_step7_smoke(
    config: Step7DynaConfig | None = None,
    *,
    steps: int = 32,
    seed: int = 0,
) -> Step7SmokeResult:
    """Run a tiny deterministic Step 7 Dyna integration probe."""
    steps = _require_int("steps", steps, minimum=1, maximum=_INT32_MAX)
    seed = require_jax_seed(seed, name="seed")

    cfg = Step7DynaConfig() if config is None else config
    if type(cfg) is not Step7DynaConfig:
        raise TypeError("config must be an actual Step7DynaConfig")
    observation_dim = cfg.world_model.observation_dim
    input_bytes = 4 * ((steps + 1) * observation_dim + steps)
    # Six scalar numeric/bool outputs plus the vector model error are retained
    # for every real transition. Six numeric arrays and one bool array are
    # retained for every planning backup.
    real_output_bytes = steps * (17 + 4 * observation_dim)
    planning_output_bytes = steps * cfg.planning_steps * 25
    memory_scalars = (
        2 * cfg.planning_memory_size * observation_dim
        + 4 * cfg.planning_memory_size
        + 3
    )
    memory_bytes = 4 * memory_scalars
    total_bytes = input_bytes + real_output_bytes + planning_output_bytes + memory_bytes
    if any(
        count > _INT32_MAX
        for count in (
            input_bytes,
            real_output_bytes,
            planning_output_bytes,
            memory_bytes,
            total_bytes,
        )
    ):
        raise ValueError("derived Step 7 smoke resources exceed signed-int32 bounds")
    agent, model = make_step7_components(cfg)
    data_key, state_key = jr.split(jr.key(seed, impl="threefry2x32"))
    observations = jr.normal(
        data_key,
        (steps + 1, cfg.world_model.observation_dim),
        dtype=jnp.float32,
    )
    rewards = jnp.tanh(observations[1:, 0])
    state = init_step7_state(
        agent,
        model,
        key=state_key,
        initial_observation=observations[0],
        memory_size=cfg.planning_memory_size,
    )
    result = run_step7_scan(cfg, agent, model, state, rewards, observations[1:])
    result.real_td_errors.block_until_ready()
    finite = bool(
        jnp.all(jnp.isfinite(result.real_td_errors))
        & jnp.all(jnp.isfinite(result.average_rewards))
        & jnp.all(jnp.isfinite(result.model_reward_errors))
        & jnp.all(jnp.isfinite(result.model_next_observation_errors))
        & jnp.all(jnp.isfinite(result.planning_td_errors))
        & jnp.all(jnp.isfinite(result.planning_priorities))
        & jnp.all(jnp.isfinite(result.planning_importance_ratios))
        & jnp.all(result.planning_anchor_indices < cfg.planning_memory_size)
        & jnp.all(result.actions >= 0)
        & jnp.all(result.actions < cfg.control.n_actions)
    )
    return Step7SmokeResult(
        config=cfg,
        steps=steps,
        seed=seed,
        real_td_errors_shape=tuple(int(dim) for dim in result.real_td_errors.shape),
        planning_td_errors_shape=tuple(int(dim) for dim in result.planning_td_errors.shape),
        planning_priorities_shape=tuple(
            int(dim) for dim in result.planning_priorities.shape
        ),
        planning_anchor_indices_shape=tuple(
            int(dim) for dim in result.planning_anchor_indices.shape
        ),
        planning_importance_ratios_shape=tuple(
            int(dim) for dim in result.planning_importance_ratios.shape
        ),
        actions_shape=tuple(int(dim) for dim in result.actions.shape),
        finite=finite,
        planning_acceptance_count=int(jnp.sum(result.planning_accepted)),
        control_config=agent.to_config(),
        world_model_config=model.to_config(),
    )
