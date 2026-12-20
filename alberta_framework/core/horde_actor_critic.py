"""Horde-backed actor-critic control (Alberta Plan Step 4 on the Step 3 critic).

This module connects Step 4 softmax policy-gradient actors to the Step 3
:class:`~alberta_framework.core.horde.HordeLearner` critic. Four agents cover
the critic-form x actor-form design space:

* :class:`HordeActorCriticAgent` — linear actor, state-value critic. The
  configured GVF head is the scalar critic ``V(s)`` whose TD error drives the
  actor; remaining heads are auxiliary prediction demons updated on the same
  transition.
* :class:`QHordeActorCriticAgent` — linear actor, action-value critic: one
  control-demon head per action learning an (expected) SARSA target; only the
  taken action's head updates each transition.
* :class:`NonlinearHordeActorCriticAgent` — MLP actor with the state-value
  critic; the canonical nonlinear Step 4 agent. The policy gradient is taken
  by ``jax.grad`` through the full softmax forward pass.
* :class:`NonlinearQHordeActorCriticAgent` — MLP actor with the action-value
  critic, plus an optional expected-advantage actor objective.

All actors implement AC(lambda), ``theta += alpha * delta * e``, with an
eligibility trace over log-policy gradients (Sutton & Barto 2018, Ch. 13).
The critic update is always delegated to ``HordeLearner.update()``,
preserving per-head trace decay and auxiliary demons. A zero value-head
discount ends the episode for the value head: the state-value agents clear
its critic trace after the update, as they clear the actor traces.

References:
    Sutton & Barto (2018). "Reinforcement Learning: An Introduction,"
        2nd ed., Ch. 13 (actor-critic policy-gradient methods).
    Sutton et al. (2011). "Horde: A Scalable Real-time Architecture for
        Learning Knowledge from Unsupervised Sensorimotor Interaction."
"""

from __future__ import annotations

import dataclasses
import functools
import operator
from typing import Any, SupportsIndex, cast

import chex
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jaxtyping import Bool, Float, Int

from alberta_framework.core._float32_scalars import validated_float32_scalar
from alberta_framework.core.horde import HordeLearner, HordeUpdateResult
from alberta_framework.core.initializers import sparse_init
from alberta_framework.core.learners import (
    _gradient_step_error,
    _update_from_gradient_with_diagnostics,
)
from alberta_framework.core.multi_head_learner import MultiHeadMLPLearner, MultiHeadMLPState
from alberta_framework.core.normalizers import _saturating_int32_counter_increment
from alberta_framework.core.optimizers import (
    Autostep,
    Bounder,
    bounder_from_config,
    optimizer_from_config,
)
from alberta_framework.core.types import AutostepParamState, DemonType, MLPParams
from alberta_framework.core.update_safety import (
    checked_integer_action_array,
)
from alberta_framework.core.update_safety import (
    floating_tree_is_finite as _floating_tree_is_finite,
)

_INT32_MAX = 2**31 - 1
_FLOAT32_MIN = float(np.finfo(np.float32).min)
_ACTUAL_INT_TYPES = frozenset({int, *(np.dtype(code).type for code in "bBhHiIlLqQpP")})
_ACTUAL_FLOAT_TYPES = frozenset(
    {float, *(np.dtype(code).type for code in ("e", "f", "d", "g"))}
)


def _finite_cancelling_matvec(weights: Array, vector: Array) -> Array:
    """Matrix-vector product that recovers finite rows when products cancel.

    The direct product overflows float32 when a row's products are large
    and cancelling (``2**64 * 2**64 - 2**64 * 2**64`` is NaN, not 0), so
    the softmax policy is NaN and the step is rejected even though the
    exact logit is representable. Rows whose direct result is non-finite
    are recomputed from power-of-two-scaled operands (exact scaling, so
    the recovered row keeps the direct rounding); rows whose exact value
    stays outside float32 remain non-finite and the caller still rejects
    them. The scaling exponents are integers, so gradients through the
    recovered rows stay the exact matvec gradients.
    """
    direct = weights @ vector
    all_finite = jnp.all(jnp.isfinite(weights)) & jnp.all(jnp.isfinite(vector))
    row_scale = jnp.max(jnp.abs(weights), axis=1)
    _, row_exp = jnp.frexp(
        jnp.where(all_finite & (row_scale > 0.0), row_scale, jnp.float32(1.0))
    )
    vector_scale = jnp.max(jnp.abs(vector))
    _, vector_exp = jnp.frexp(
        jnp.where(
            all_finite & (vector_scale > 0.0), vector_scale, jnp.float32(1.0)
        )
    )
    row_shift = jnp.maximum(row_exp - jnp.int32(30), jnp.int32(0))
    vector_shift = jnp.maximum(vector_exp - jnp.int32(30), jnp.int32(0))
    scaled = jnp.ldexp(weights, -row_shift[:, None]) @ jnp.ldexp(
        vector, -vector_shift
    )
    rescaled = jnp.ldexp(scaled, row_shift + vector_shift)
    return jnp.where((~jnp.isfinite(direct)) & all_finite, rescaled, direct)


def _temperature_scaled_logits(logits: Array, temperature: float) -> Array:
    """Scale logits for softmax without exposing a rounded argmax to fusion.

    XLA may recompute ``logits * (1 / temperature)`` inside both fused
    subcomputations of a compiled ``jax.nn.softmax``/``jax.nn.log_softmax``.
    The contracted multiply-then-subtract leaves a rounding residual at the
    argmax instead of an exact zero; once ``|logits / temperature|`` is large
    enough that residual drives the exponential to ``inf`` or ``0`` and a
    finite input yields a NaN policy, a silently rejected update, or a dropped
    gradient (SlopDotCash/asi#2886).

    Both shifts below are exact (softmax and log-softmax are shift invariant),
    and each blocks one of the two recomputations.  When the temperature
    exceeds one, halving both operands first is equally exact and keeps the
    pre-scale centering finite for opposite finite extreme logits whose
    pairwise distance exceeds the float32 maximum — inputs where the plain
    ``logits / temperature`` expression stays finite and must stay finite.

    For temperatures at or below one, that centering subtraction and the
    division itself can still overflow: float32 cannot represent the pairwise
    distance of ``[3e38, -3e38]``, so the shifted quotient reaches ``-inf``
    and downstream ``probability * log_probability`` entropy products evaluate
    ``0 * -inf`` as NaN.  The negative tail is therefore clamped to the finite
    floating-point minimum, which is exact for every reported quantity:
    ``exp(floor)`` underflows to zero exactly like ``exp(-inf)``, so softmax
    results, derived probabilities, and the normalization sum are unchanged,
    while log-probabilities stay finite and gradients remain finite.
    """
    if temperature > 1.0:
        # Halving both operands is exact and prevents centering opposite finite
        # extremes from overflowing before a large temperature brings them in range.
        logits = logits * 0.5
        temperature *= 0.5
    # Both shifts preserve softmax/log-softmax while keeping division in range.
    centered = logits - jax.lax.stop_gradient(jnp.max(logits))
    scaled = centered / temperature
    shifted = scaled - jax.lax.stop_gradient(jnp.max(scaled))
    # NaN propagates through maximum, so genuine NaN inputs still surface.
    return jnp.maximum(shifted, _FLOAT32_MIN)


def _require_int32(name: str, value: object, *, minimum: int, maximum: int = _INT32_MAX) -> int:
    if type(value) not in _ACTUAL_INT_TYPES:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    canonical = operator.index(cast(SupportsIndex, value))
    if not minimum <= canonical <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return canonical


def _validate_hidden_sizes(sizes: object) -> tuple[int, ...]:
    if type(sizes) is not tuple:
        raise ValueError("hidden_sizes must be an actual tuple")
    return tuple(
        _require_int32(f"hidden_sizes[{index}]", size, minimum=1)
        for index, size in enumerate(sizes)
    )


def _validated_actor_float(name: str, value: object, **bounds: Any) -> float:
    if type(value) not in (_ACTUAL_INT_TYPES | _ACTUAL_FLOAT_TYPES):
        raise ValueError(f"{name} must be a finite real scalar")
    return validated_float32_scalar(name, value, **bounds)


def _validated_actor_temperature(value: object) -> float:
    temperature = _validated_actor_float("temperature", value, positive=True)
    minimum = float(np.finfo(np.float32).tiny)
    if temperature < minimum:
        raise ValueError(f"temperature must be at least {minimum} in float32")
    return temperature


def _exact_config_payload(config: object, expected: frozenset[str]) -> dict[str, Any]:
    if type(config) is not dict:
        raise ValueError("config must be an exact built-in dict")
    payload = cast(dict[object, Any], config)
    if any(type(key) is not str for key in payload) or set(payload) != expected:
        raise ValueError("config fields do not match the serialized schema")
    return cast(dict[str, Any], dict(payload))


def _exact_construction_payload(
    config: object,
    *,
    expected_type: str,
    expected_fields: frozenset[str],
) -> dict[str, Any]:
    """Require the complete outer identity of one serialized agent."""

    try:
        payload = _exact_config_payload(config, expected_fields | {"type"})
    except ValueError as error:
        raise ValueError(
            f"{expected_type} construction fields do not match the serialized schema"
        ) from error
    marker = payload.pop("type")
    if type(marker) is not str or marker != expected_type:
        raise ValueError(
            f"{expected_type} construction fields do not match the serialized schema"
        )
    return payload


def _check_actor_resources(resources: dict[str, int]) -> dict[str, int]:
    for name, value in resources.items():
        if value > _INT32_MAX:
            raise ValueError(f"derived actor {name} must be at most {_INT32_MAX}")
    return resources


# Matches the class of ceiling already established for other scan-driven
# array-loop runners in ``core`` (e.g. ``sarsa._SARSA_SEQUENCE_MAX_STEPS``,
# ``average_reward._AVERAGE_REWARD_SEQUENCE_MAX_STEPS``,
# ``learners._LEARNING_LOOP_MAX_STEPS``). Set with headroom above this
# module's largest exercised sequence (200 steps, see
# ``TestNonlinearHordeActorCriticScan.test_200_step_fineness``) while still
# bounding the leading axis that ``run_horde_actor_critic_from_arrays`` and
# ``run_nonlinear_horde_actor_critic_from_arrays`` hand straight to
# ``jax.lax.scan``.
_HORDE_AC_SEQUENCE_MAX_STEPS = 10_000


def _require_horde_ac_sequence_length(name: str, value: object) -> int:
    """Reject an oversized or malformed leading axis before it drives a scan.

    ``run_horde_actor_critic_from_arrays`` and
    ``run_nonlinear_horde_actor_critic_from_arrays`` hand their step arrays
    straight to ``jax.lax.scan`` with no bound on the leading (step)
    dimension. A hostile or mistaken caller supplying a huge leading length
    forces JAX to trace/compile a scan of that length, hanging the process
    well before any step executes.
    """
    if not (type(value) is np.ndarray or isinstance(value, jax.Array)):
        raise TypeError(f"{name} must be a JAX or NumPy array")
    if value.ndim < 1:
        raise ValueError(f"{name} must have a leading step axis")
    length = int(value.shape[0])
    if length < 1 or length > _HORDE_AC_SEQUENCE_MAX_STEPS:
        raise ValueError(f"{name} length must be an integer in [1, {_HORDE_AC_SEQUENCE_MAX_STEPS}]")
    return length


def _require_horde_ac_matching_length(name: str, value: object, *, expected: int) -> None:
    if not (type(value) is np.ndarray or isinstance(value, jax.Array)):
        raise TypeError(f"{name} must be a JAX or NumPy array")
    if value.ndim < 1 or int(value.shape[0]) != expected:
        raise ValueError(f"{name} must share the same leading length as rewards")


def _linear_actor_resources(
    n_actions: int, feature_dim: object, *, discount_history: bool = False
) -> dict[str, int]:
    width = _require_int32("feature_dim", feature_dim, minimum=1)
    parameters = n_actions * (width + 1)
    float32_state = 2 * parameters + width + int(discount_history)
    logical_state = float32_state + 4
    return _check_actor_resources(
        {
            "parameter_scalars": parameters,
            "float32_state_scalars": float32_state,
            "state_scalars": logical_state,
            "state_nbytes": 4 * logical_state,
        }
    )


def _nonlinear_actor_resources(
    n_actions: int,
    hidden_sizes: tuple[int, ...],
    feature_dim: object,
) -> dict[str, int]:
    width = _require_int32("feature_dim", feature_dim, minimum=1)
    parameters = 0
    previous = width
    for index, hidden in enumerate(hidden_sizes):
        product = hidden * previous
        _check_actor_resources({f"hidden_product[{index}]": product})
        parameters += product + hidden
        previous = hidden
    head_product = n_actions * previous
    _check_actor_resources({"head_product": head_product})
    parameters += head_product + n_actions
    tensor_count = 2 * (len(hidden_sizes) + 1)
    float32_state = 5 * parameters + 2 * tensor_count + 2 + width
    logical_state = float32_state + 4
    return _check_actor_resources(
        {
            "parameter_scalars": parameters,
            "optimizer_tensor_count": tensor_count,
            "float32_state_scalars": float32_state,
            "state_scalars": logical_state,
            "state_nbytes": 4 * logical_state,
        }
    )


def _commit_scan_safe_actor_state(
    previous: Any,
    proposed: Any,
    inputs_valid: Array,
    nested_update_applied: Array,
    previous_checked: Any | None = None,
) -> tuple[Any, Bool[Array, ""]]:
    """Commit one actor/critic transaction only when every component is valid."""
    checked = previous if previous_checked is None else previous_checked
    update_applied = (
        jnp.asarray(inputs_valid, dtype=jnp.bool_)
        & jnp.asarray(nested_update_applied, dtype=jnp.bool_)
        & _floating_tree_is_finite(checked)
        & _floating_tree_is_finite(proposed)
    )
    state = jax.lax.cond(update_applied, lambda: proposed, lambda: previous)
    return state, update_applied


def _skip_zero_scale(scale: Array, value: Array) -> Array:
    """Return 0 when ``scale`` is 0 so a 0*inf product cannot form."""
    return jnp.where(scale == 0.0, jnp.zeros_like(value), scale * value)


def _require_concrete_finite(name: str, value: Array) -> Array:
    """Reject non-finite values at an eager, state-committing boundary.

    ``start`` is the only public path that stores an observation into
    persistent state without a runtime gate. Every ``update`` commits only
    when the whole stored state is finite, so a non-finite value accepted
    here would be stored in ``last_observation`` and silently reject every
    later update with the state bitwise frozen. Traced inputs pass through:
    under ``jax.jit`` or ``scan`` tracing the runtime state-finiteness gates
    remain authoritative.
    """
    if not isinstance(value, jax.core.Tracer) and not bool(jnp.all(jnp.isfinite(value))):
        raise ValueError(f"{name} must contain only finite values")
    return value


def _rollback_critic_result(
    result: HordeUpdateResult,
    previous_state: MultiHeadMLPState,
    outer_update_applied: Array,
) -> HordeUpdateResult:
    """Make a nested Horde result describe the outer committed transaction."""
    requested = ~jnp.isnan(result.td_targets)
    head_updates_applied = result.head_updates_applied & outer_update_applied
    mask_shape = (requested.shape[0],) + (1,) * (result.per_demon_metrics.ndim - 1)
    requested_metrics = jnp.reshape(requested, mask_shape)
    applied_metrics = jnp.reshape(head_updates_applied, mask_shape)
    rejected_td = jnp.where(requested, jnp.zeros_like(result.td_errors), jnp.nan)
    rejected_targets = jnp.where(requested, jnp.zeros_like(result.td_targets), jnp.nan)
    rejected_metrics = jnp.where(
        requested_metrics,
        jnp.zeros_like(result.per_demon_metrics),
        jnp.nan,
    )
    return HordeUpdateResult(  # type: ignore[call-arg]
        state=jax.lax.cond(
            outer_update_applied,
            lambda: result.state,
            lambda: previous_state,
        ),
        predictions=jnp.where(
            outer_update_applied,
            result.predictions,
            jnp.zeros_like(result.predictions),
        ),
        td_errors=jnp.where(head_updates_applied, result.td_errors, rejected_td),
        td_targets=jnp.where(head_updates_applied, result.td_targets, rejected_targets),
        per_demon_metrics=jnp.where(
            applied_metrics,
            result.per_demon_metrics,
            rejected_metrics,
        ),
        trunk_bounding_metric=jnp.where(
            outer_update_applied,
            result.trunk_bounding_metric,
            jnp.asarray(0.0, dtype=jnp.float32),
        ),
        head_updates_applied=head_updates_applied,
        update_applied=result.update_applied & outer_update_applied,
    )


def _restore_critic_host_clocks(
    state: Any,
    source_critic_state: MultiHeadMLPState,
) -> Any:
    """Restore Python-float critic clocks after JIT or scan tracing."""
    if isinstance(state.step_count, jax.core.Tracer):
        return state
    return state.replace(
        critic_state=state.critic_state.replace(
            birth_timestamp=source_critic_state.birth_timestamp,
            uptime_s=source_critic_state.uptime_s,
        ),
    )


def _restore_update_result_critic_host_clocks(
    result: Any,
    source_critic_state: MultiHeadMLPState,
) -> Any:
    """Restore Python-float critic clocks on an update result outside tracing."""
    if isinstance(result.state.step_count, jax.core.Tracer):
        return result
    restored_critic = result.critic_result.state.replace(
        birth_timestamp=source_critic_state.birth_timestamp,
        uptime_s=source_critic_state.uptime_s,
    )
    return result.replace(
        state=result.state.replace(critic_state=restored_critic),
        critic_result=result.critic_result.replace(state=restored_critic),
    )


def _clear_terminal_value_trace(
    critic: HordeLearner,
    result: HordeUpdateResult,
    value_head_index: int,
    value_discount: Array,
) -> HordeUpdateResult:
    """End the value head's critic eligibility after a zero-discount update.

    The terminal update has already credited the finished episode along this
    trace. Clearing it afterwards keeps that eligibility out of the next
    episode, as the actor traces are cleared. Auxiliary demons keep their
    configured gammas and traces. ``HordeLearner`` itself stays unchanged
    because SARSA passes it zero discounts on continuing transitions.
    """
    demon = critic.horde_spec.demons[value_head_index]
    if np.float32(demon.gamma) * np.float32(demon.lamda) == 0.0:
        # The next update rebuilds this trace from the gradient alone.
        return result
    terminal = value_discount == 0.0
    head_traces = list(result.state.head_traces)
    head_traces[value_head_index] = tuple(
        jnp.where(terminal, jnp.zeros_like(trace), trace) for trace in head_traces[value_head_index]
    )
    return cast(
        HordeUpdateResult,
        result.replace(  # type: ignore[attr-defined]
            state=result.state.replace(head_traces=tuple(head_traces)),  # type: ignore[attr-defined]
        ),
    )


@dataclasses.dataclass(frozen=True)
class HordeActorCriticConfig:
    """Configuration for a Horde-backed discrete actor-critic agent.

    Attributes:
        n_actions: Number of discrete actions.
        actor_step_size: Step-size for policy parameters.
        actor_lamda: Eligibility trace decay ``lambda`` for the actor's
            AC(lambda) trace. ``0`` gives one-step policy-gradient credit;
            values near ``1`` spread credit over longer action histories.
        temperature: Softmax temperature.
        value_head_index: Horde head used as the scalar critic.
        actor_td_error_clip: Optional absolute clip applied only to the actor's
            policy-gradient TD error. The critic still receives the unclipped
            TD target/error.
    """

    n_actions: int
    actor_step_size: float = 0.01
    actor_lamda: float = 0.9
    temperature: float = 1.0
    value_head_index: int = 0
    actor_td_error_clip: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "n_actions",
            _require_int32("n_actions", self.n_actions, minimum=1),
        )
        object.__setattr__(
            self,
            "value_head_index",
            _require_int32("value_head_index", self.value_head_index, minimum=0),
        )
        actor_step_size = _validated_actor_float(
            "actor_step_size", self.actor_step_size, positive=True
        )
        actor_lamda = _validated_actor_float(
            "actor_lamda", self.actor_lamda, lower=0.0, upper=1.0
        )
        temperature = _validated_actor_temperature(self.temperature)
        actor_td_error_clip = (
            _validated_actor_float(
                "actor_td_error_clip",
                self.actor_td_error_clip,
                positive=True,
            )
            if self.actor_td_error_clip is not None
            else None
        )
        object.__setattr__(self, "actor_step_size", actor_step_size)
        object.__setattr__(self, "actor_lamda", actor_lamda)
        object.__setattr__(self, "temperature", temperature)
        object.__setattr__(self, "actor_td_error_clip", actor_td_error_clip)
        _linear_actor_resources(self.n_actions, 1, discount_history=True)

    def actor_resource_budget(self, feature_dim: object) -> dict[str, int]:
        """Return the exact actor-only state budget for an input width."""
        return _linear_actor_resources(self.n_actions, feature_dim, discount_history=True)

    def to_config(self) -> dict[str, Any]:
        """Serialize this configuration to a dictionary."""
        return dataclasses.asdict(self)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> HordeActorCriticConfig:
        """Reconstruct a ``HordeActorCriticConfig`` from a dictionary."""
        fields = frozenset(field.name for field in dataclasses.fields(cls))
        return cls(**_exact_config_payload(config, fields))


@chex.dataclass(frozen=True)
class HordeActorCriticState:
    """Immutable state for ``HordeActorCriticAgent``.

    Attributes:
        actor_weights: Policy weight matrix, shape ``(n_actions, feature_dim)``.
        actor_bias: Policy bias vector, shape ``(n_actions,)``.
        actor_trace_weights: Eligibility trace for actor weights.
        actor_trace_bias: Eligibility trace for actor bias.
        previous_discount: Last accepted value transition discount for actor eligibility.
        critic_state: Underlying Horde learner state.
        last_observation: Previous observation ``s_t``.
        last_action: Previous action ``a_t``.
        rng_key: Random key used for action sampling.
        step_count: Number of actor-critic updates taken.
    """

    actor_weights: Float[Array, "n_actions feature_dim"]
    actor_bias: Float[Array, " n_actions"]
    actor_trace_weights: Float[Array, "n_actions feature_dim"]
    actor_trace_bias: Float[Array, " n_actions"]
    previous_discount: Float[Array, ""]
    critic_state: MultiHeadMLPState
    last_observation: Float[Array, " feature_dim"]
    last_action: Int[Array, ""]
    rng_key: Array
    step_count: Int[Array, ""]


@chex.dataclass(frozen=True)
class HordeActorCriticUpdateResult:
    """Result from one Horde-backed actor-critic update."""

    state: HordeActorCriticState
    action: Int[Array, ""]
    policy: Float[Array, " n_actions"]
    value: Float[Array, ""]
    next_value: Float[Array, ""]
    td_error: Float[Array, ""]
    bound_metric: Float[Array, ""]
    critic_result: HordeUpdateResult
    update_applied: Bool[Array, ""]


@chex.dataclass(frozen=True)
class HordeActorCriticArrayResult:
    """Result from scan-based Horde actor-critic learning.

    ``policies[t]`` is the pre-update policy at ``observations[t]`` — the
    sampling distribution (or the model policy when actions are supplied), matching
    :class:`~alberta_framework.core.actor_critic.ActorCriticArrayResult`.
    """

    state: HordeActorCriticState
    actions: Int[Array, " num_steps"]
    policies: Float[Array, "num_steps n_actions"]
    values: Float[Array, " num_steps"]
    td_errors: Float[Array, " num_steps"]
    critic_td_errors: Float[Array, "num_steps n_demons"]
    updates_applied: Bool[Array, " num_steps"]


@dataclasses.dataclass(frozen=True)
class QHordeActorCriticConfig:
    """Configuration for an action-value Horde actor-critic agent.

    The critic uses one Horde control head per action and learns an expected
    SARSA target, while the actor is updated by the taken action's TD error.
    This keeps the policy-gradient actor but gives Step 4 actor-critic the
    same action-conditioned critic interface as the SARSA baseline.
    """

    n_actions: int
    gamma: float = 0.99
    actor_step_size: float = 0.01
    actor_lamda: float = 0.9
    temperature: float = 1.0
    actor_td_error_clip: float | None = None
    critic_target: str = "expected_sarsa"
    actor_update: str = "td_error"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "n_actions",
            _require_int32("n_actions", self.n_actions, minimum=1),
        )
        gamma = _validated_actor_float("gamma", self.gamma, lower=0.0, upper=1.0)
        actor_step_size = _validated_actor_float(
            "actor_step_size", self.actor_step_size, positive=True
        )
        actor_lamda = _validated_actor_float(
            "actor_lamda", self.actor_lamda, lower=0.0, upper=1.0
        )
        temperature = _validated_actor_temperature(self.temperature)
        actor_td_error_clip = (
            _validated_actor_float(
                "actor_td_error_clip",
                self.actor_td_error_clip,
                positive=True,
            )
            if self.actor_td_error_clip is not None
            else None
        )
        if type(self.critic_target) is not str or self.critic_target not in {
            "expected_sarsa",
            "sampled_sarsa",
        }:
            raise ValueError("critic_target must be 'expected_sarsa' or 'sampled_sarsa'")
        if type(self.actor_update) is not str or self.actor_update not in {
            "td_error",
            "expected_advantage",
        }:
            raise ValueError("actor_update must be 'td_error' or 'expected_advantage'")
        object.__setattr__(self, "gamma", gamma)
        object.__setattr__(self, "actor_step_size", actor_step_size)
        object.__setattr__(self, "actor_lamda", actor_lamda)
        object.__setattr__(self, "temperature", temperature)
        object.__setattr__(self, "actor_td_error_clip", actor_td_error_clip)
        _linear_actor_resources(self.n_actions, 1)

    def actor_resource_budget(self, feature_dim: object) -> dict[str, int]:
        """Return the exact actor-only state budget for an input width."""
        return _linear_actor_resources(self.n_actions, feature_dim)

    def to_config(self) -> dict[str, Any]:
        """Serialize this configuration to a dictionary."""
        return dataclasses.asdict(self)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> QHordeActorCriticConfig:
        """Reconstruct a ``QHordeActorCriticConfig`` from a dictionary."""
        fields = frozenset(field.name for field in dataclasses.fields(cls))
        return cls(**_exact_config_payload(config, fields))


@chex.dataclass(frozen=True)
class QHordeActorCriticState:
    """Immutable state for ``QHordeActorCriticAgent``."""

    actor_weights: Float[Array, "n_actions feature_dim"]
    actor_bias: Float[Array, " n_actions"]
    actor_trace_weights: Float[Array, "n_actions feature_dim"]
    actor_trace_bias: Float[Array, " n_actions"]
    critic_state: MultiHeadMLPState
    last_observation: Float[Array, " feature_dim"]
    last_action: Int[Array, ""]
    rng_key: Array
    step_count: Int[Array, ""]


@chex.dataclass(frozen=True)
class QHordeActorCriticUpdateResult:
    """Result from one action-value Horde actor-critic update."""

    state: QHordeActorCriticState
    action: Int[Array, ""]
    policy: Float[Array, " n_actions"]
    q_values: Float[Array, " n_actions"]
    next_q_values: Float[Array, " n_actions"]
    target: Float[Array, ""]
    td_error: Float[Array, ""]
    bound_metric: Float[Array, ""]
    critic_result: HordeUpdateResult
    update_applied: Bool[Array, ""]


class QHordeActorCriticAgent:
    """Softmax actor with an action-value Horde critic.

    The first ``n_actions`` Horde heads must be control demons with externally
    supplied targets. Only the head for the action taken at ``s_t`` is updated
    on each transition; optional prediction demons after the action heads may
    update from supplied cumulants.
    """

    def __init__(
        self,
        config: QHordeActorCriticConfig,
        critic: HordeLearner,
        actor_bounder: Bounder | None = None,
    ) -> None:
        if config.n_actions <= 0:
            raise ValueError("n_actions must be positive")
        if not 0.0 <= config.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if config.temperature <= 0:
            raise ValueError("temperature must be positive")
        if config.actor_td_error_clip is not None and config.actor_td_error_clip <= 0:
            raise ValueError("actor_td_error_clip must be positive when provided")
        if type(config.critic_target) is not str or config.critic_target not in {
            "expected_sarsa",
            "sampled_sarsa",
        }:
            raise ValueError("critic_target must be 'expected_sarsa' or 'sampled_sarsa'")
        if type(config.actor_update) is not str or config.actor_update not in {
            "td_error",
            "expected_advantage",
        }:
            raise ValueError("actor_update must be 'td_error' or 'expected_advantage'")
        if critic.n_demons < config.n_actions:
            raise ValueError("critic must have at least one head per action")
        for idx, demon in enumerate(critic.horde_spec.demons[: config.n_actions]):
            if demon.demon_type is not DemonType.CONTROL:
                raise ValueError(f"critic head {idx} must be a control demon")
            if demon.gamma != 0.0:
                raise ValueError(
                    f"critic action head {idx} must use gamma=0 because the "
                    "adapter supplies an already-bootstrapped SARSA target"
                )
        self._config = config
        self._critic = critic
        self._actor_bounder = actor_bounder

    @property
    def config(self) -> QHordeActorCriticConfig:
        """Actor configuration."""
        return self._config

    @property
    def critic(self) -> HordeLearner:
        """Underlying action-value Horde critic."""
        return self._critic

    @property
    def actor_bounder(self) -> Bounder | None:
        """Optional actor update bounder."""
        return self._actor_bounder

    def to_config(self) -> dict[str, Any]:
        """Serialize this agent to a dictionary."""
        return {
            "type": "QHordeActorCriticAgent",
            "config": self._config.to_config(),
            "critic": self._critic.to_config(),
            "actor_bounder": (
                self._actor_bounder.to_config() if self._actor_bounder is not None else None
            ),
        }

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> QHordeActorCriticAgent:
        """Reconstruct a ``QHordeActorCriticAgent`` from a dictionary."""
        payload = _exact_construction_payload(
            config,
            expected_type="QHordeActorCriticAgent",
            expected_fields=frozenset({"config", "critic", "actor_bounder"}),
        )
        return cls(
            config=QHordeActorCriticConfig.from_config(payload["config"]),
            critic=HordeLearner.from_config(payload["critic"]),
            actor_bounder=bounder_from_config(payload["actor_bounder"])
            if payload["actor_bounder"] is not None
            else None,
        )

    def init(self, feature_dim: int, key: Array) -> QHordeActorCriticState:
        """Initialize actor and Horde critic state."""
        self._config.actor_resource_budget(feature_dim)
        actor_key, critic_key = jr.split(key)
        zeros_actor = jnp.zeros((self._config.n_actions, feature_dim), dtype=jnp.float32)
        zeros_bias = jnp.zeros((self._config.n_actions,), dtype=jnp.float32)
        return QHordeActorCriticState(  # type: ignore[call-arg]
            actor_weights=zeros_actor,
            actor_bias=zeros_bias,
            actor_trace_weights=zeros_actor,
            actor_trace_bias=zeros_bias,
            critic_state=self._critic.init(feature_dim, critic_key),
            last_observation=jnp.zeros((feature_dim,), dtype=jnp.float32),
            last_action=jnp.array(-1, dtype=jnp.int32),
            rng_key=actor_key,
            step_count=jnp.array(0, dtype=jnp.int32),
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def policy(
        self,
        state: QHordeActorCriticState,
        observation: Array,
    ) -> Float[Array, " n_actions"]:
        """Compute softmax action probabilities for one observation."""
        logits = _finite_cancelling_matvec(state.actor_weights, observation) + state.actor_bias
        return jax.nn.softmax(
            _temperature_scaled_logits(logits, self._config.temperature)
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def q_values(self, state: QHordeActorCriticState, observation: Array) -> Array:
        """Compute action values from the first ``n_actions`` Horde heads."""
        values = self._critic.predict(state.critic_state, observation)
        return cast(Array, values[: self._config.n_actions])

    @functools.partial(jax.jit, static_argnums=(0,))
    def select_action(
        self,
        state: QHordeActorCriticState,
        observation: Array,
    ) -> tuple[Int[Array, ""], Array, Float[Array, " n_actions"]]:
        """Sample one action from the current softmax policy."""
        key, sample_key = jr.split(state.rng_key)
        probs = self.policy(state, observation)
        action = jr.categorical(
            sample_key,
            jnp.log(probs),
            mode="high",
        ).astype(jnp.int32)
        return action, key, probs

    def start(
        self,
        state: QHordeActorCriticState,
        observation: Array,
    ) -> tuple[QHordeActorCriticState, Int[Array, ""], Float[Array, " n_actions"]]:
        """Select and store the first action for a stream or episode.

        The observation is validated eagerly at this state-committing
        boundary: ``update`` commits only when the stored state is finite, so
        a non-finite value accepted here would be stored in
        ``last_observation`` and silently reject every later update. Traced
        inputs pass through to those runtime gates.
        """
        observation = _require_concrete_finite("observation", observation)
        new_state, action, probs = self._start(state, observation)
        return (
            _restore_critic_host_clocks(new_state, state.critic_state),
            action,
            probs,
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def _start(
        self,
        state: QHordeActorCriticState,
        observation: Array,
    ) -> tuple[QHordeActorCriticState, Int[Array, ""], Float[Array, " n_actions"]]:
        """Jitted implementation of one checked episode start."""
        action, key, probs = self.select_action(state, observation)
        new_state = state.replace(  # type: ignore[attr-defined]
            last_observation=observation,
            last_action=action,
            rng_key=key,
        )
        return new_state, action, probs

    def update(
        self,
        state: QHordeActorCriticState,
        reward: Array,
        observation: Array,
        terminated: Array,
        prediction_cumulants: Array | None = None,
    ) -> QHordeActorCriticUpdateResult:
        """Update actor and action-value Horde critic from one transition."""
        result = self._update(state, reward, observation, terminated, prediction_cumulants)
        return cast(
            QHordeActorCriticUpdateResult,
            _restore_update_result_critic_host_clocks(result, state.critic_state),
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def _update(
        self,
        state: QHordeActorCriticState,
        reward: Array,
        observation: Array,
        terminated: Array,
        prediction_cumulants: Array | None = None,
    ) -> QHordeActorCriticUpdateResult:
        cfg = self._config
        prev_obs = state.last_observation
        action_valid = (state.last_action >= 0) & (state.last_action < cfg.n_actions)
        safe_last_action = jnp.clip(state.last_action, 0, cfg.n_actions - 1)
        old_policy = self.policy(state, prev_obs)
        next_policy = self.policy(state, observation)
        sampled_next_action, sampled_key, sampled_policy = self.select_action(
            state,
            observation,
        )
        q_previous = self.q_values(state, prev_obs)
        q_next = self.q_values(state, observation)
        effective_gamma = jnp.where(terminated, 0.0, cfg.gamma)
        next_value = (
            q_next[sampled_next_action]
            if cfg.critic_target == "sampled_sarsa"
            else jnp.dot(next_policy, q_next)
        )
        target = jnp.asarray(reward, dtype=jnp.float32) + _skip_zero_scale(
            effective_gamma, next_value
        )
        q_old = q_previous[safe_last_action]
        td_error = target - q_old

        cumulants = jnp.full(self._critic.n_demons, jnp.nan, dtype=jnp.float32)
        cumulants = cumulants.at[safe_last_action].set(target)
        if prediction_cumulants is not None:
            cumulants = cumulants.at[cfg.n_actions :].set(prediction_cumulants)
        # A terminal transition must not bootstrap any demon: in continuing
        # mode the observation is already the next episode's reset
        # observation, so every discount is zero and a prediction target is
        # its cumulant plus the demon's terminal reward. Action heads already
        # use gamma=0, so only the prediction demons change.
        critic_discounts = jnp.where(
            terminated,
            jnp.zeros_like(self._critic.horde_spec.gammas),
            self._critic.horde_spec.gammas,
        )
        critic_result = self._critic.update_with_discounts(
            state.critic_state,
            prev_obs,
            cumulants,
            observation,
            critic_discounts,
        )
        # A terminal transition ends the episode for the prediction demons
        # too: their traces decay by the spec gamma * lamda, so the stored
        # trace would be credited to the next episode's first TD error.
        # The terminal update above has already used the traces; clear them
        # now. Action heads keep theirs: gamma=0 forces gamma * lamda = 0.
        if self._critic.n_demons > cfg.n_actions:
            _pred_traces = list(critic_result.state.head_traces)
            for _i in range(cfg.n_actions, self._critic.n_demons):
                _w, _b = _pred_traces[_i]
                _pred_traces[_i] = (
                    jnp.where(terminated, jnp.zeros_like(_w), _w),
                    jnp.where(terminated, jnp.zeros_like(_b), _b),
                )
            critic_result = critic_result.replace(  # type: ignore[attr-defined]
                state=critic_result.state.replace(  # type: ignore[attr-defined]
                    head_traces=tuple(_pred_traces)
                )
            )

        actor_td_error = (
            td_error
            if cfg.actor_td_error_clip is None
            else jnp.clip(td_error, -cfg.actor_td_error_clip, cfg.actor_td_error_clip)
        )
        one_hot = jax.nn.one_hot(safe_last_action, cfg.n_actions, dtype=jnp.float32)
        sampled_actor_grad_bias = (one_hot - old_policy) / cfg.temperature
        state_value = jnp.dot(old_policy, q_previous)
        expected_actor_grad_bias = old_policy * (q_previous - state_value) / cfg.temperature
        actor_grad_bias = (
            expected_actor_grad_bias
            if cfg.actor_update == "expected_advantage"
            else sampled_actor_grad_bias
        )
        actor_grad_weights = actor_grad_bias[:, None] * prev_obs[None, :]
        # Credit retained within-episode eligibility before clearing terminal traces.
        actor_decay = jnp.asarray(cfg.gamma, dtype=jnp.float32) * cfg.actor_lamda
        actor_trace_weights = (
            _skip_zero_scale(actor_decay, state.actor_trace_weights) + actor_grad_weights
        )
        actor_trace_bias = _skip_zero_scale(actor_decay, state.actor_trace_bias) + actor_grad_bias
        actor_scale = (
            jnp.array(1.0, dtype=jnp.float32)
            if cfg.actor_update == "expected_advantage"
            else actor_td_error
        )
        actor_steps: tuple[Array, ...] = (
            cfg.actor_step_size * actor_trace_weights,
            cfg.actor_step_size * actor_trace_bias,
        )
        bound_metric = jnp.array(1.0, dtype=jnp.float32)
        if self._actor_bounder is not None:
            actor_steps, bound_metric = self._actor_bounder.bound(
                actor_steps,
                actor_scale,
                (state.actor_weights, state.actor_bias),
            )
        actor_steps = tuple(actor_scale * step for step in actor_steps)
        carry_traces = effective_gamma != 0.0
        updated = state.replace(  # type: ignore[attr-defined]
            actor_weights=state.actor_weights + actor_steps[0],
            actor_bias=state.actor_bias + actor_steps[1],
            actor_trace_weights=jnp.where(
                carry_traces, actor_trace_weights, jnp.zeros_like(actor_trace_weights)
            ),
            actor_trace_bias=jnp.where(
                carry_traces, actor_trace_bias, jnp.zeros_like(actor_trace_bias)
            ),
            critic_state=critic_result.state,
            step_count=_saturating_int32_counter_increment(state.step_count),
        )
        next_action, key, policy = (
            (sampled_next_action, sampled_key, sampled_policy)
            if cfg.critic_target == "sampled_sarsa"
            else self.select_action(updated, observation)
        )
        proposed_state = updated.replace(
            last_observation=observation,
            last_action=next_action,
            rng_key=key,
        )
        inputs_valid = (
            (state.step_count >= 0)
            & action_valid
            & jnp.isfinite(jnp.squeeze(reward))
            & jnp.all(jnp.isfinite(observation))
            & jnp.all(jnp.isfinite(old_policy))
            & jnp.all(jnp.isfinite(next_policy))
            & jnp.all(jnp.isfinite(q_previous))
            & ((effective_gamma == 0.0) | jnp.all(jnp.isfinite(q_next)))
            & jnp.isfinite(target)
            & jnp.isfinite(td_error)
            & jnp.isfinite(bound_metric)
            & jnp.all(jnp.isfinite(policy))
            & (next_action >= 0)
            & (next_action < cfg.n_actions)
        )
        nested_update_applied = (
            critic_result.update_applied & critic_result.head_updates_applied[safe_last_action]
        )
        new_state, update_applied = _commit_scan_safe_actor_state(
            state,
            proposed_state,
            inputs_valid,
            nested_update_applied,
        )
        committed_critic_result = _rollback_critic_result(
            critic_result,
            state.critic_state,
            update_applied,
        )
        return QHordeActorCriticUpdateResult(  # type: ignore[call-arg]
            state=new_state,
            action=jnp.where(update_applied, next_action, state.last_action),
            policy=jnp.where(update_applied, policy, jnp.zeros_like(policy)),
            q_values=jnp.where(update_applied, q_previous, jnp.zeros_like(q_previous)),
            next_q_values=jnp.where(
                update_applied & (effective_gamma != 0.0),
                q_next,
                jnp.zeros_like(q_next),
            ),
            target=jnp.where(update_applied, target, 0.0),
            td_error=jnp.where(update_applied, td_error, 0.0),
            bound_metric=jnp.where(update_applied, bound_metric, 0.0),
            critic_result=committed_critic_result,
            update_applied=update_applied,
        )


class HordeActorCriticAgent:
    """Discrete AC(lambda) actor using a Step 3 Horde/GVF critic.

    The actor uses the policy-gradient AC(lambda) update
    ``theta += alpha * delta * e``. The advantage ``delta`` is supplied by the
    configured Horde value head. The critic update is delegated entirely to
    ``HordeLearner.update()``, preserving per-head trace decay and auxiliary
    prediction demons. After a zero value-head discount the value head's
    critic trace is cleared, as the actor traces are.
    """

    def __init__(
        self,
        config: HordeActorCriticConfig,
        critic: HordeLearner,
        actor_bounder: Bounder | None = None,
    ):
        """Initialize the agent.

        Args:
            config: Actor hyperparameters.
            critic: Horde learner. The configured value head must exist and be
                a prediction GVF; additional heads are auxiliary predictions.
            actor_bounder: Optional ObGD-style or compatible bounder applied to
                the actor's proposed policy-gradient step.
        """
        if config.n_actions <= 0:
            raise ValueError("n_actions must be positive")
        if config.temperature <= 0:
            raise ValueError("temperature must be positive")
        if config.actor_td_error_clip is not None and config.actor_td_error_clip <= 0:
            raise ValueError("actor_td_error_clip must be positive when provided")
        if not 0 <= config.value_head_index < critic.n_demons:
            raise ValueError("value_head_index must reference an existing demon")
        value_demon = critic.horde_spec.demons[config.value_head_index]
        if value_demon.demon_type is not DemonType.PREDICTION:
            raise ValueError("value critic head must be a prediction GVF")
        self._config = config
        self._critic = critic
        self._actor_bounder = actor_bounder

    @property
    def config(self) -> HordeActorCriticConfig:
        """Actor configuration."""
        return self._config

    @property
    def critic(self) -> HordeLearner:
        """Underlying Horde critic."""
        return self._critic

    @property
    def actor_bounder(self) -> Bounder | None:
        """Optional actor update bounder."""
        return self._actor_bounder

    def to_config(self) -> dict[str, Any]:
        """Serialize this agent to a dictionary."""
        return {
            "type": "HordeActorCriticAgent",
            "config": self._config.to_config(),
            "critic": self._critic.to_config(),
            "actor_bounder": (
                self._actor_bounder.to_config() if self._actor_bounder is not None else None
            ),
        }

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> HordeActorCriticAgent:
        """Reconstruct a ``HordeActorCriticAgent`` from a dictionary."""
        payload = _exact_construction_payload(
            config,
            expected_type="HordeActorCriticAgent",
            expected_fields=frozenset({"config", "critic", "actor_bounder"}),
        )
        return cls(
            config=HordeActorCriticConfig.from_config(payload["config"]),
            critic=HordeLearner.from_config(payload["critic"]),
            actor_bounder=bounder_from_config(payload["actor_bounder"])
            if payload["actor_bounder"] is not None
            else None,
        )

    def init(self, feature_dim: int, key: Array) -> HordeActorCriticState:
        """Initialize actor and Horde critic state."""
        self._config.actor_resource_budget(feature_dim)
        actor_key, critic_key = jr.split(key)
        zeros_actor = jnp.zeros((self._config.n_actions, feature_dim), dtype=jnp.float32)
        zeros_bias = jnp.zeros((self._config.n_actions,), dtype=jnp.float32)
        return HordeActorCriticState(  # type: ignore[call-arg]
            actor_weights=zeros_actor,
            actor_bias=zeros_bias,
            actor_trace_weights=zeros_actor,
            actor_trace_bias=zeros_bias,
            previous_discount=jnp.array(1.0, dtype=jnp.float32),
            critic_state=self._critic.init(feature_dim, critic_key),
            last_observation=jnp.zeros((feature_dim,), dtype=jnp.float32),
            last_action=jnp.array(-1, dtype=jnp.int32),
            rng_key=actor_key,
            step_count=jnp.array(0, dtype=jnp.int32),
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def policy(
        self,
        state: HordeActorCriticState,
        observation: Array,
    ) -> Float[Array, " n_actions"]:
        """Compute softmax action probabilities for one observation."""
        logits = _finite_cancelling_matvec(state.actor_weights, observation) + state.actor_bias
        return jax.nn.softmax(
            _temperature_scaled_logits(logits, self._config.temperature)
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def values(self, state: HordeActorCriticState, observation: Array) -> Array:
        """Compute all Horde critic predictions for one observation."""
        return cast(Array, self._critic.predict(state.critic_state, observation))

    @functools.partial(jax.jit, static_argnums=(0,))
    def value(
        self,
        state: HordeActorCriticState,
        observation: Array,
    ) -> Float[Array, ""]:
        """Compute the configured scalar value head prediction."""
        return cast(
            Float[Array, ""],
            self.values(state, observation)[self._config.value_head_index],
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def select_action(
        self,
        state: HordeActorCriticState,
        observation: Array,
    ) -> tuple[Int[Array, ""], Array, Float[Array, " n_actions"]]:
        """Sample one action from the current softmax policy."""
        key, sample_key = jr.split(state.rng_key)
        probs = self.policy(state, observation)
        action = jr.categorical(
            sample_key,
            jnp.log(probs),
            mode="high",
        ).astype(jnp.int32)
        return action, key, probs

    def start(
        self,
        state: HordeActorCriticState,
        observation: Array,
    ) -> tuple[HordeActorCriticState, Int[Array, ""], Float[Array, " n_actions"]]:
        """Select and store the first action for a stream or episode.

        The observation is validated eagerly at this state-committing
        boundary: ``update`` commits only when the stored state is finite, so
        a non-finite value accepted here would be stored in
        ``last_observation`` and silently reject every later update. Traced
        inputs pass through to those runtime gates.
        """
        observation = _require_concrete_finite("observation", observation)
        new_state, action, probs = self._start(state, observation)
        return (
            _restore_critic_host_clocks(new_state, state.critic_state),
            action,
            probs,
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def _start(
        self,
        state: HordeActorCriticState,
        observation: Array,
    ) -> tuple[HordeActorCriticState, Int[Array, ""], Float[Array, " n_actions"]]:
        """Jitted implementation of one checked episode start."""
        action, key, probs = self.select_action(state, observation)
        new_state = state.replace(  # type: ignore[attr-defined]
            last_observation=observation,
            last_action=action,
            rng_key=key,
        )
        return new_state, action, probs

    def update(
        self,
        state: HordeActorCriticState,
        reward: Array,
        observation: Array,
        auxiliary_cumulants: Array | None = None,
        discount: Array | None = None,
    ) -> HordeActorCriticUpdateResult:
        """Update actor and Horde critic from one transition."""
        result = self._update(state, reward, observation, auxiliary_cumulants, discount)
        return cast(
            HordeActorCriticUpdateResult,
            _restore_update_result_critic_host_clocks(result, state.critic_state),
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def _update(
        self,
        state: HordeActorCriticState,
        reward: Array,
        observation: Array,
        auxiliary_cumulants: Array | None = None,
        discount: Array | None = None,
    ) -> HordeActorCriticUpdateResult:
        """Update actor and Horde critic from one transition.

        The actor follows the AC(lambda) policy-gradient update
        ``theta += alpha * delta_t * e_t``, where ``delta_t`` is the TD error
        from the configured Horde value head and
        ``e_t = gamma_t * lambda * e_{t-1} + grad log pi(A_t | S_t)``. When an
        actor bounder is configured, the proposed actor step is scaled by the
        same ``Bounder`` interface used elsewhere in the framework.

        Args:
            state: Current state with a valid previous observation/action.
            reward: Scalar reward cumulant for the value head.
            observation: Next observation.
            auxiliary_cumulants: Optional cumulants for all non-value heads,
                ordered by Horde head index with the value head removed.
            discount: Optional scalar per-transition value-head discount. When
                omitted, the value head's configured demon gamma is used. This
                outgoing discount is saved for the next accepted actor update.

        Returns:
            ``HordeActorCriticUpdateResult`` with actor and critic metrics.
        """
        if state.previous_discount.shape != () or state.previous_discount.dtype != jnp.float32:
            raise ValueError("state.previous_discount must be a scalar float32")
        cfg = self._config
        prev_obs = state.last_observation
        action_valid = (state.last_action >= 0) & (state.last_action < cfg.n_actions)
        safe_last_action = jnp.clip(state.last_action, 0, cfg.n_actions - 1)
        old_policy = self.policy(state, prev_obs)
        value = self.value(state, prev_obs)
        next_value = self.value(state, observation)
        value_gamma = self._critic.horde_spec.gammas[cfg.value_head_index]
        value_discount = (
            value_gamma if discount is None else jnp.asarray(discount, dtype=jnp.float32)
        )

        if auxiliary_cumulants is None:
            auxiliary_cumulants = jnp.zeros((self._critic.n_demons - 1,), dtype=jnp.float32)
        auxiliary_cumulants = jnp.asarray(auxiliary_cumulants, dtype=jnp.float32)
        cumulants_before = auxiliary_cumulants[: cfg.value_head_index]
        cumulants_after = auxiliary_cumulants[cfg.value_head_index :]
        cumulants = jnp.concatenate(
            (
                cumulants_before,
                jnp.asarray(reward, dtype=jnp.float32)[None],
                cumulants_after,
            )
        )
        if discount is None:
            critic_result = self._critic.update(
                state.critic_state,
                prev_obs,
                cumulants,
                observation,
            )
        else:
            discounts = self._critic.horde_spec.gammas.at[cfg.value_head_index].set(value_discount)
            critic_result = self._critic.update_with_discounts(
                state.critic_state,
                prev_obs,
                cumulants,
                observation,
                discounts,
            )
        critic_result = _clear_terminal_value_trace(
            self._critic, critic_result, cfg.value_head_index, value_discount
        )
        td_error = critic_result.td_errors[cfg.value_head_index]
        actor_td_error = (
            td_error
            if cfg.actor_td_error_clip is None
            else jnp.clip(td_error, -cfg.actor_td_error_clip, cfg.actor_td_error_clip)
        )

        one_hot = jax.nn.one_hot(safe_last_action, cfg.n_actions, dtype=jnp.float32)
        actor_grad_bias = (one_hot - old_policy) / cfg.temperature
        actor_grad_weights = actor_grad_bias[:, None] * prev_obs[None, :]
        # Incoming gamma_t retains earlier credit; outgoing gamma_{t+1}
        # controls bootstrapping and clears traces only after reward learning.
        actor_decay = state.previous_discount * cfg.actor_lamda
        actor_trace_weights = (
            _skip_zero_scale(actor_decay, state.actor_trace_weights) + actor_grad_weights
        )
        actor_trace_bias = _skip_zero_scale(actor_decay, state.actor_trace_bias) + actor_grad_bias
        actor_steps: tuple[Array, ...] = (
            cfg.actor_step_size * actor_trace_weights,
            cfg.actor_step_size * actor_trace_bias,
        )
        bound_metric = jnp.array(1.0, dtype=jnp.float32)
        if self._actor_bounder is not None:
            actor_steps, bound_metric = self._actor_bounder.bound(
                actor_steps,
                actor_td_error,
                (state.actor_weights, state.actor_bias),
            )
        actor_steps = tuple(actor_td_error * step for step in actor_steps)
        carry_traces = value_discount != 0.0

        updated = state.replace(  # type: ignore[attr-defined]
            actor_weights=state.actor_weights + actor_steps[0],
            actor_bias=state.actor_bias + actor_steps[1],
            actor_trace_weights=jnp.where(
                carry_traces, actor_trace_weights, jnp.zeros_like(actor_trace_weights)
            ),
            actor_trace_bias=jnp.where(
                carry_traces, actor_trace_bias, jnp.zeros_like(actor_trace_bias)
            ),
            previous_discount=value_discount,
            critic_state=critic_result.state,
            step_count=_saturating_int32_counter_increment(state.step_count),
        )
        next_action, key, next_policy = self.select_action(updated, observation)
        proposed_state = updated.replace(
            last_observation=observation,
            last_action=next_action,
            rng_key=key,
        )
        inputs_valid = (
            (state.step_count >= 0)
            & action_valid
            & jnp.isfinite(jnp.squeeze(reward))
            & jnp.all(jnp.isfinite(observation))
            & jnp.isfinite(value_discount)
            & (value_discount >= 0.0)
            & (value_discount <= 1.0)
            & (state.previous_discount >= 0.0)
            & (state.previous_discount <= 1.0)
            & jnp.all(jnp.isfinite(old_policy))
            & jnp.isfinite(value)
            & ((value_discount == 0.0) | jnp.isfinite(next_value))
            & jnp.isfinite(td_error)
            & jnp.isfinite(bound_metric)
            & jnp.all(jnp.isfinite(next_policy))
            & (next_action >= 0)
            & (next_action < cfg.n_actions)
        )
        nested_update_applied = (
            critic_result.update_applied & critic_result.head_updates_applied[cfg.value_head_index]
        )
        new_state, update_applied = _commit_scan_safe_actor_state(
            state,
            proposed_state,
            inputs_valid,
            nested_update_applied,
        )
        committed_critic_result = _rollback_critic_result(
            critic_result,
            state.critic_state,
            update_applied,
        )
        return HordeActorCriticUpdateResult(  # type: ignore[call-arg]
            state=new_state,
            action=jnp.where(update_applied, next_action, state.last_action),
            policy=jnp.where(update_applied, next_policy, jnp.zeros_like(next_policy)),
            value=jnp.where(update_applied, value, 0.0),
            next_value=jnp.where(update_applied & (value_discount != 0.0), next_value, 0.0),
            td_error=jnp.where(update_applied, td_error, 0.0),
            bound_metric=jnp.where(update_applied, bound_metric, 0.0),
            critic_result=committed_critic_result,
            update_applied=update_applied,
        )


def run_horde_actor_critic_from_arrays(
    agent: HordeActorCriticAgent,
    state: HordeActorCriticState,
    observations: Float[Array, "num_steps feature_dim"],
    rewards: Float[Array, " num_steps"],
    next_observations: Float[Array, "num_steps feature_dim"],
    actions: Int[Array, " num_steps"] | None = None,
    auxiliary_cumulants: Float[Array, "num_steps n_aux"] | None = None,
    discounts: Float[Array, " num_steps"] | None = None,
) -> HordeActorCriticArrayResult:
    """Run Horde actor-critic updates over arrays with ``jax.lax.scan``.

    This loop is scan-compatible for fixed-shape arrays. It uses the Horde's
    fixed per-head ``gamma`` values; variable per-transition discounts remain a
    future extension to ``HordeLearner.update`` itself.

    Raises:
        TypeError: If an input is not a JAX or NumPy array.
        ValueError: If ``rewards`` is empty, exceeds the documented
            scan-length ceiling (``_HORDE_AC_SEQUENCE_MAX_STEPS``), or the
            other step arrays do not share its leading length.
    """
    num_steps = _require_horde_ac_sequence_length("rewards", rewards)
    _require_horde_ac_matching_length("observations", observations, expected=num_steps)
    _require_horde_ac_matching_length("next_observations", next_observations, expected=num_steps)
    if auxiliary_cumulants is not None:
        _require_horde_ac_matching_length(
            "auxiliary_cumulants", auxiliary_cumulants, expected=num_steps
        )
    if discounts is not None:
        _require_horde_ac_matching_length("discounts", discounts, expected=num_steps)
    if actions is None:
        actions = jnp.full_like(rewards, -1, dtype=jnp.int32)
        actions_valid = jnp.ones((num_steps,), dtype=jnp.bool_)
        use_fixed_actions = False
    else:
        actions, actions_valid = checked_integer_action_array(
            actions,
            agent.config.n_actions,
            name="actions",
            expected_shape=(num_steps,),
            range_message="actions must lie in [0, n_actions)",
        )
        use_fixed_actions = True
    if auxiliary_cumulants is None:
        auxiliary_cumulants = jnp.zeros(
            (rewards.shape[0], agent.critic.n_demons - 1),
            dtype=jnp.float32,
        )
    if discounts is None:
        discounts = jnp.full_like(
            rewards,
            agent.critic.horde_spec.gammas[agent.config.value_head_index],
            dtype=jnp.float32,
        )

    def _scan_fn(
        carry: HordeActorCriticState,
        inputs: tuple[Array, Array, Array, Array, Array, Array, Array],
    ) -> tuple[
        HordeActorCriticState,
        tuple[Array, Array, Array, Array, Array, Array],
    ]:
        (
            obs,
            reward,
            next_obs,
            fixed_action,
            fixed_action_valid,
            aux,
            transition_discount,
        ) = inputs
        if use_fixed_actions:
            started_state = carry.replace(  # type: ignore[attr-defined]
                last_observation=obs,
                last_action=fixed_action.astype(jnp.int32),
            )
            current_action = fixed_action.astype(jnp.int32)
            current_policy = agent.policy(started_state, obs)
        else:
            started_state, current_action, current_policy = agent.start(carry, obs)
        result = agent.update(
            started_state,
            reward,
            next_obs,
            aux,
            transition_discount,
        )
        update_applied = result.update_applied & fixed_action_valid
        committed_state = jax.lax.cond(
            update_applied,
            lambda: result.state,
            lambda: carry,
        )
        return committed_state, (
            # The action for this row was selected (or supplied) even when
            # the learning update is rejected; only an invalid action
            # itself falls back to 0. Reporting 0 for a valid action would
            # falsify the recorded trajectory.
            jnp.where(
                fixed_action_valid,
                current_action,
                jnp.asarray(0, dtype=jnp.int32),
            ),
            jnp.where(update_applied, current_policy, jnp.zeros_like(current_policy)),
            jnp.where(update_applied, result.value, 0.0),
            jnp.where(update_applied, result.td_error, 0.0),
            jnp.where(
                update_applied,
                result.critic_result.td_errors,
                jnp.zeros_like(result.critic_result.td_errors),
            ),
            update_applied,
        )

    (
        final_state,
        (
            out_actions,
            policies,
            values,
            td_errors,
            critic_td_errors,
            updates_applied,
        ),
    ) = jax.lax.scan(
        _scan_fn,
        state,
        (
            observations,
            rewards,
            next_observations,
            actions,
            actions_valid,
            auxiliary_cumulants,
            discounts,
        ),
    )
    final_state = _restore_critic_host_clocks(final_state, state.critic_state)
    return HordeActorCriticArrayResult(  # type: ignore[call-arg]
        state=final_state,
        actions=out_actions,
        policies=policies,
        values=values,
        td_errors=td_errors,
        critic_td_errors=critic_td_errors,
        updates_applied=updates_applied,
    )


# =============================================================================
# Nonlinear MLP actor-critic — canonical Step 4
# =============================================================================


def _nlhac_log_prob(
    actor_params: tuple[tuple[Array, ...], tuple[Array, ...], Array, Array],
    obs: Array,
    action: Array,
    leaky_relu_slope: float,
    use_layer_norm: bool,
    temperature: float,
    actor_epsilon: float,
) -> Array:
    """Log pi(action | obs) for an MLP softmax policy.

    ``actor_params`` is ``(trunk_weights, trunk_biases, head_w, head_b)``
    where ``head_w`` has shape ``(n_actions, H_last)`` and ``head_b`` shape
    ``(n_actions,)``.  When no hidden layers are used, the trunk is empty and
    ``H_last`` equals the input feature dimension.
    """
    trunk_weights, trunk_biases, head_w, head_b = actor_params
    hidden = MultiHeadMLPLearner._trunk_forward(
        trunk_weights, trunk_biases, obs, leaky_relu_slope, use_layer_norm
    )
    logits = _finite_cancelling_matvec(head_w, hidden) + head_b
    # Keep the score in log space so finite extreme logits retain finite gradients.
    log_probs = jax.nn.log_softmax(
        _temperature_scaled_logits(logits, temperature)
    )
    epsilon = jnp.asarray(actor_epsilon, dtype=log_probs.dtype)
    uniform_log_prob = jnp.log(epsilon) - jnp.log(
        jnp.asarray(log_probs.shape[0], dtype=log_probs.dtype)
    )
    return jnp.logaddexp(
        jnp.log1p(-epsilon) + log_probs[action],
        uniform_log_prob,
    )


_nlhac_grad = jax.grad(_nlhac_log_prob, argnums=0)


def _nlqhac_expected_advantage_objective(
    actor_params: tuple[tuple[Array, ...], tuple[Array, ...], Array, Array],
    obs: Array,
    advantages: Array,
    leaky_relu_slope: float,
    use_layer_norm: bool,
    temperature: float,
) -> Array:
    """Expected action-value advantage under the MLP policy.

    ``advantages`` is treated as a constant critic signal. Differentiating this
    objective gives ``sum_a grad pi(a|s) A(s,a)``, the all-action analogue of
    the sampled policy-gradient update.
    """
    trunk_weights, trunk_biases, head_w, head_b = actor_params
    hidden = MultiHeadMLPLearner._trunk_forward(
        trunk_weights, trunk_biases, obs, leaky_relu_slope, use_layer_norm
    )
    logits = _finite_cancelling_matvec(head_w, hidden) + head_b
    probs = jax.nn.softmax(_temperature_scaled_logits(logits, temperature))
    return jnp.dot(probs, advantages)


_nlqhac_expected_advantage_grad = jax.grad(_nlqhac_expected_advantage_objective, argnums=0)


def _clip_nlhac_actor_grads(
    grad_trunk_w: tuple[Array, ...],
    grad_trunk_b: tuple[Array, ...],
    grad_head_w: Array,
    grad_head_b: Array,
    max_norm: float | None,
) -> tuple[tuple[Array, ...], tuple[Array, ...], Array, Array]:
    """Clip one actor policy-gradient PyTree by global norm when requested."""
    if max_norm is None:
        return grad_trunk_w, grad_trunk_b, grad_head_w, grad_head_b
    squared_norm = jnp.sum(jnp.square(grad_head_w)) + jnp.sum(jnp.square(grad_head_b))
    for grad in (*grad_trunk_w, *grad_trunk_b):
        squared_norm = squared_norm + jnp.sum(jnp.square(grad))
    norm = jnp.sqrt(squared_norm)
    # Recover squared-sum overflow of finite gradients by scaling before squaring.
    grads = (grad_head_w, grad_head_b, *grad_trunk_w, *grad_trunk_b)
    finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(grad)) for grad in grads]))
    largest = jnp.max(jnp.stack([jnp.max(jnp.abs(grad), initial=0.0) for grad in grads]))
    safe_largest = jnp.where(largest > 0.0, largest, 1.0)
    _, scale_exponent = jnp.frexp(safe_largest)
    rescaled = jnp.sum(
        jnp.stack(
            [
                jnp.sum(jnp.square(jnp.ldexp(grad, -scale_exponent)))
                for grad in grads
            ]
        )
    )
    recover = jnp.isinf(norm) & finite
    scaled_norm = jnp.sqrt(rescaled)
    scale = jnp.minimum(1.0, jnp.asarray(max_norm, dtype=jnp.float32) / (norm + 1e-8))
    scaled_scale = jnp.asarray(max_norm, dtype=jnp.float32) / (scaled_norm + 1e-8)
    return (
        tuple(
            jnp.where(
                recover,
                scaled_scale * jnp.ldexp(grad, -scale_exponent),
                scale * grad,
            )
            for grad in grad_trunk_w
        ),
        tuple(
            jnp.where(
                recover,
                scaled_scale * jnp.ldexp(grad, -scale_exponent),
                scale * grad,
            )
            for grad in grad_trunk_b
        ),
        jnp.where(
            recover,
            scaled_scale * jnp.ldexp(grad_head_w, -scale_exponent),
            scale * grad_head_w,
        ),
        jnp.where(
            recover,
            scaled_scale * jnp.ldexp(grad_head_b, -scale_exponent),
            scale * grad_head_b,
        ),
    )


@dataclasses.dataclass(frozen=True)
class NonlinearHordeActorCriticConfig:
    """Configuration for an MLP actor with a Step 3 Horde critic.

    Attributes:
        n_actions: Number of discrete actions.
        actor_lamda: Eligibility-trace decay for the actor.
        temperature: Softmax temperature (lower = more greedy).
        value_head_index: Horde head used as the scalar critic.
        hidden_sizes: MLP actor hidden-layer widths. ``()`` gives linear.
        actor_sparsity: Sparse-init fraction for actor weights.
        leaky_relu_slope: LeakyReLU negative slope.
        use_layer_norm: Whether to apply parameterless layer norm.
        actor_epsilon: Uniform policy-mixture floor used for both action
            selection and policy-gradient log-probability. ``0.0`` recovers
            the pure softmax actor.
        actor_td_error_normalizer_decay: Optional EMA decay for normalizing
            the actor-only TD error by its recent absolute magnitude. The
            critic update and reported TD error are unchanged.
        actor_td_error_clip: Optional absolute clip applied only to the actor's
            policy-gradient TD error.
        actor_gradient_clip_norm: Optional global-norm clip applied to the
            actor policy gradient before eligibility-trace accumulation.
    """

    n_actions: int
    actor_lamda: float = 0.9
    temperature: float = 0.5
    value_head_index: int = 0
    hidden_sizes: tuple[int, ...] = (64,)
    actor_sparsity: float = 0.9
    leaky_relu_slope: float = 0.01
    use_layer_norm: bool = True
    actor_epsilon: float = 0.0
    actor_td_error_normalizer_decay: float | None = None
    actor_td_error_clip: float | None = None
    actor_gradient_clip_norm: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "n_actions",
            _require_int32("n_actions", self.n_actions, minimum=1),
        )
        object.__setattr__(
            self,
            "value_head_index",
            _require_int32("value_head_index", self.value_head_index, minimum=0),
        )
        object.__setattr__(
            self,
            "hidden_sizes",
            _validate_hidden_sizes(self.hidden_sizes),
        )
        if type(self.use_layer_norm) is not bool:
            raise ValueError("use_layer_norm must be an exact bool")
        actor_lamda = _validated_actor_float(
            "actor_lamda", self.actor_lamda, lower=0.0, upper=1.0
        )
        temperature = _validated_actor_temperature(self.temperature)
        actor_sparsity = _validated_actor_float(
            "actor_sparsity", self.actor_sparsity, lower=0.0, upper=1.0
        )
        leaky_relu_slope = _validated_actor_float(
            "leaky_relu_slope", self.leaky_relu_slope, lower=0.0
        )
        actor_epsilon = _validated_actor_float(
            "actor_epsilon", self.actor_epsilon, lower=0.0, upper=1.0, upper_inclusive=False
        )
        actor_td_error_normalizer_decay = (
            _validated_actor_float(
                "actor_td_error_normalizer_decay",
                self.actor_td_error_normalizer_decay,
                lower=0.0,
                upper=1.0,
                upper_inclusive=False,
            )
            if self.actor_td_error_normalizer_decay is not None
            else None
        )
        actor_td_error_clip = (
            _validated_actor_float(
                "actor_td_error_clip",
                self.actor_td_error_clip,
                positive=True,
            )
            if self.actor_td_error_clip is not None
            else None
        )
        actor_gradient_clip_norm = (
            _validated_actor_float(
                "actor_gradient_clip_norm",
                self.actor_gradient_clip_norm,
                positive=True,
            )
            if self.actor_gradient_clip_norm is not None
            else None
        )
        object.__setattr__(self, "actor_lamda", actor_lamda)
        object.__setattr__(self, "temperature", temperature)
        object.__setattr__(self, "actor_sparsity", actor_sparsity)
        object.__setattr__(self, "leaky_relu_slope", leaky_relu_slope)
        object.__setattr__(self, "actor_epsilon", actor_epsilon)
        object.__setattr__(self, "actor_td_error_normalizer_decay", actor_td_error_normalizer_decay)
        object.__setattr__(self, "actor_td_error_clip", actor_td_error_clip)
        object.__setattr__(self, "actor_gradient_clip_norm", actor_gradient_clip_norm)
        _nonlinear_actor_resources(self.n_actions, self.hidden_sizes, 1)

    def actor_resource_budget(self, feature_dim: object) -> dict[str, int]:
        """Return the exact actor-only state budget for an input width."""
        return _nonlinear_actor_resources(self.n_actions, self.hidden_sizes, feature_dim)

    def to_config(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        d = dataclasses.asdict(self)
        d["hidden_sizes"] = list(self.hidden_sizes)
        return d

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> NonlinearHordeActorCriticConfig:
        """Reconstruct from :meth:`to_config` output."""
        c = _exact_config_payload(
            cfg,
            frozenset(field.name for field in dataclasses.fields(cls)),
        )
        if type(c["hidden_sizes"]) is not list:
            raise ValueError("serialized hidden_sizes must be an exact built-in list")
        c["hidden_sizes"] = tuple(c["hidden_sizes"])
        return cls(**c)


@chex.dataclass(frozen=True)
class NonlinearHordeActorCriticState:
    """Immutable state for the MLP actor + Horde critic agent.

    Attributes:
        actor_trunk: Trunk weight/bias params (empty for linear actor).
        actor_head_w: Output layer weights, shape ``(n_actions, H_last)``.
        actor_head_b: Output layer biases, shape ``(n_actions,)``.
        actor_trunk_traces: Interleaved trace arrays ``(w0_tr, b0_tr, …)``.
        actor_head_trace_w: Trace for ``actor_head_w``.
        actor_head_trace_b: Trace for ``actor_head_b``.
        actor_trunk_opt_states: Interleaved Autostep states ``(w0_opt, b0_opt, …)``.
        actor_head_opt_w: Optimizer state for ``actor_head_w``.
        actor_head_opt_b: Optimizer state for ``actor_head_b``.
        actor_td_error_normalizer: EMA scale for actor-only TD-error
            normalization.
        previous_discount: Last accepted value transition discount for actor
            eligibility. The shared nonlinear Q actor leaves this field unused.
        critic_state: Underlying Horde learner state.
        last_observation: Previous observation for the next update call.
        last_action: Previous action index.
        rng_key: JAX random key.
        step_count: Number of updates taken.
    """

    actor_trunk: MLPParams
    actor_head_w: Float[Array, "n_actions h_last"]
    actor_head_b: Float[Array, " n_actions"]
    actor_trunk_traces: tuple[Array, ...]
    actor_head_trace_w: Float[Array, "n_actions h_last"]
    actor_head_trace_b: Float[Array, " n_actions"]
    actor_trunk_opt_states: tuple[AutostepParamState, ...]
    actor_head_opt_w: AutostepParamState
    actor_head_opt_b: AutostepParamState
    actor_td_error_normalizer: Float[Array, ""]
    previous_discount: Float[Array, ""]
    critic_state: MultiHeadMLPState
    last_observation: Float[Array, " feature_dim"]
    last_action: Int[Array, ""]
    rng_key: Array
    step_count: Int[Array, ""]


@chex.dataclass(frozen=True)
class NonlinearHordeActorCriticUpdateResult:
    """Result from one nonlinear Horde actor-critic update."""

    state: NonlinearHordeActorCriticState
    action: Int[Array, ""]
    policy: Float[Array, " n_actions"]
    value: Float[Array, ""]
    next_value: Float[Array, ""]
    td_error: Float[Array, ""]
    bound_metric: Float[Array, ""]
    critic_result: HordeUpdateResult
    update_applied: Bool[Array, ""]


@chex.dataclass(frozen=True)
class NonlinearHordeActorCriticArrayResult:
    """Result from a scan-based nonlinear Horde actor-critic loop.

    ``policies[t]`` is the pre-update policy at ``observations[t]`` — the
    sampling distribution (or the model policy when actions are supplied), matching
    :class:`~alberta_framework.core.actor_critic.ActorCriticArrayResult`.
    """

    state: NonlinearHordeActorCriticState
    actions: Int[Array, " num_steps"]
    policies: Float[Array, "num_steps n_actions"]
    values: Float[Array, " num_steps"]
    td_errors: Float[Array, " num_steps"]
    critic_td_errors: Float[Array, "num_steps n_demons"]
    updates_applied: Bool[Array, " num_steps"]


class NonlinearHordeActorCriticAgent:
    """MLP policy-gradient actor with a Step 3 Horde/GVF critic.

    This is the canonical nonlinear Step 4 agent.  The actor is an MLP whose
    policy gradient is computed by ``jax.grad`` through the full softmax
    forward pass.  The critic is delegated to a
    :class:`~alberta_framework.core.horde.HordeLearner`; after a zero
    value-head discount the value head's critic trace is cleared, as the
    actor traces are.

    The update rule is AC(lambda) with MLP actor:

    ``delta = R + gamma * V(S') - V(S)``

    ``e_t = gamma * lambda * e_{t-1} + grad_theta log pi(A_t | S_t; theta)``

    ``theta += alpha * delta * e_t``

    where ``grad_theta log pi`` is computed through the full MLP, including
    the trunk, via ``jax.grad``.
    """

    def __init__(
        self,
        config: NonlinearHordeActorCriticConfig,
        critic: HordeLearner,
        actor_optimizer: Autostep | None = None,
        actor_bounder: Bounder | None = None,
    ) -> None:
        if config.n_actions <= 0:
            raise ValueError("n_actions must be positive")
        if config.temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0.0 <= config.actor_epsilon < 1.0:
            raise ValueError("actor_epsilon must be in [0, 1)")
        if (
            config.actor_td_error_normalizer_decay is not None
            and not 0.0 <= config.actor_td_error_normalizer_decay < 1.0
        ):
            raise ValueError("actor_td_error_normalizer_decay must be in [0, 1)")
        if config.actor_td_error_clip is not None and config.actor_td_error_clip <= 0:
            raise ValueError("actor_td_error_clip must be positive when provided")
        if config.actor_gradient_clip_norm is not None and config.actor_gradient_clip_norm <= 0:
            raise ValueError("actor_gradient_clip_norm must be positive when provided")
        if not 0 <= config.value_head_index < critic.n_demons:
            raise ValueError(
                f"value_head_index {config.value_head_index} out of range "
                f"for {critic.n_demons} demon(s)"
            )
        value_demon = critic.horde_spec.demons[config.value_head_index]
        if value_demon.demon_type != DemonType.PREDICTION:
            raise ValueError("value critic head must be a prediction GVF")
        self._config = config
        self._critic = critic
        self._actor_optimizer = (
            actor_optimizer if actor_optimizer is not None else Autostep(initial_step_size=0.01)
        )
        if self._actor_optimizer.supported_for_mlp() is not True:
            raise ValueError(
                f"actor_optimizer {type(self._actor_optimizer).__name__} does not support "
                "the MLP shape-generic update API"
            )
        self._actor_bounder = actor_bounder

    @property
    def config(self) -> NonlinearHordeActorCriticConfig:
        """Agent configuration."""
        return self._config

    @property
    def critic(self) -> HordeLearner:
        """Underlying Horde critic."""
        return self._critic

    @property
    def actor_optimizer(self) -> Autostep:
        """Per-weight actor optimizer."""
        return self._actor_optimizer

    @property
    def actor_bounder(self) -> Bounder | None:
        """Optional actor update bounder."""
        return self._actor_bounder

    def to_config(self) -> dict[str, Any]:
        """Serialize this agent."""
        return {
            "type": "NonlinearHordeActorCriticAgent",
            "config": self._config.to_config(),
            "critic": self._critic.to_config(),
            "actor_optimizer": self._actor_optimizer.to_config(),
            "actor_bounder": (
                self._actor_bounder.to_config() if self._actor_bounder is not None else None
            ),
        }

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> NonlinearHordeActorCriticAgent:
        """Reconstruct from :meth:`to_config` output."""
        payload = _exact_construction_payload(
            cfg,
            expected_type="NonlinearHordeActorCriticAgent",
            expected_fields=frozenset(
                {"config", "critic", "actor_optimizer", "actor_bounder"}
            ),
        )
        actor_opt: Autostep | None = None
        actor_optimizer_cfg = payload["actor_optimizer"]
        if actor_optimizer_cfg is not None:
            actor_opt = cast(Autostep, optimizer_from_config(actor_optimizer_cfg))
        return cls(
            config=NonlinearHordeActorCriticConfig.from_config(payload["config"]),
            critic=HordeLearner.from_config(payload["critic"]),
            actor_optimizer=actor_opt,
            actor_bounder=bounder_from_config(payload["actor_bounder"])
            if payload["actor_bounder"] is not None
            else None,
        )

    def init(self, feature_dim: int, key: Array) -> NonlinearHordeActorCriticState:
        """Initialize MLP actor and Horde critic state.

        Args:
            feature_dim: Input observation dimension.
            key: JAX random key split between actor and critic.

        Returns:
            Zeroed initial state with sparse-initialized actor weights.
        """
        self._config.actor_resource_budget(feature_dim)
        actor_key, critic_key = jr.split(key)
        cfg = self._config
        trunk_weights: list[Array] = []
        trunk_biases: list[Array] = []
        trunk_traces: list[Array] = []
        trunk_opt_states: list[AutostepParamState] = []

        in_dim = feature_dim
        for h in cfg.hidden_sizes:
            subkey, actor_key = jr.split(actor_key)
            w = sparse_init(subkey, (h, in_dim), sparsity=cfg.actor_sparsity)
            b = jnp.zeros((h,), dtype=jnp.float32)
            trunk_weights.append(w)
            trunk_biases.append(b)
            trunk_traces.extend([jnp.zeros_like(w), jnp.zeros_like(b)])
            trunk_opt_states.append(self._actor_optimizer.init_for_shape(w.shape))
            trunk_opt_states.append(self._actor_optimizer.init_for_shape(b.shape))
            in_dim = h

        subkey, actor_key = jr.split(actor_key)
        actor_head_w = sparse_init(subkey, (cfg.n_actions, in_dim), sparsity=cfg.actor_sparsity)
        actor_head_b = jnp.zeros((cfg.n_actions,), dtype=jnp.float32)

        return NonlinearHordeActorCriticState(  # type: ignore[call-arg]
            actor_trunk=MLPParams(  # type: ignore[call-arg]
                {"weights": tuple(trunk_weights), "biases": tuple(trunk_biases)}
            ),
            actor_head_w=actor_head_w,
            actor_head_b=actor_head_b,
            actor_trunk_traces=tuple(trunk_traces),
            actor_head_trace_w=jnp.zeros_like(actor_head_w),
            actor_head_trace_b=jnp.zeros_like(actor_head_b),
            actor_trunk_opt_states=tuple(trunk_opt_states),
            actor_head_opt_w=self._actor_optimizer.init_for_shape(actor_head_w.shape),
            actor_head_opt_b=self._actor_optimizer.init_for_shape(actor_head_b.shape),
            actor_td_error_normalizer=jnp.array(0.0, dtype=jnp.float32),
            previous_discount=jnp.array(1.0, dtype=jnp.float32),
            critic_state=self._critic.init(feature_dim, critic_key),
            last_observation=jnp.zeros((feature_dim,), dtype=jnp.float32),
            last_action=jnp.array(-1, dtype=jnp.int32),
            rng_key=actor_key,
            step_count=jnp.array(0, dtype=jnp.int32),
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def policy(
        self,
        state: NonlinearHordeActorCriticState,
        observation: Array,
    ) -> Float[Array, " n_actions"]:
        """Compute softmax action probabilities for one observation."""
        cfg = self._config
        hidden = MultiHeadMLPLearner._trunk_forward(
            state.actor_trunk.weights,
            state.actor_trunk.biases,
            observation,
            cfg.leaky_relu_slope,
            cfg.use_layer_norm,
        )
        logits = _finite_cancelling_matvec(state.actor_head_w, hidden) + state.actor_head_b
        probs = jax.nn.softmax(
            _temperature_scaled_logits(logits, cfg.temperature)
        )
        return (1.0 - cfg.actor_epsilon) * probs + cfg.actor_epsilon / cfg.n_actions

    @functools.partial(jax.jit, static_argnums=(0,))
    def value(
        self,
        state: NonlinearHordeActorCriticState,
        observation: Array,
    ) -> Float[Array, ""]:
        """Compute the critic value estimate."""
        preds = self._critic.predict(state.critic_state, observation)
        return cast(Float[Array, ""], preds[self._config.value_head_index])

    @functools.partial(jax.jit, static_argnums=(0,))
    def select_action(
        self,
        state: NonlinearHordeActorCriticState,
        observation: Array,
    ) -> tuple[Int[Array, ""], Array, Float[Array, " n_actions"]]:
        """Sample one action from the current softmax policy."""
        key, sample_key = jr.split(state.rng_key)
        probs = self.policy(state, observation)
        action = jr.categorical(
            sample_key,
            jnp.log(probs),
            mode="high",
        ).astype(jnp.int32)
        return action, key, probs

    def start(
        self,
        state: NonlinearHordeActorCriticState,
        observation: Array,
    ) -> tuple[NonlinearHordeActorCriticState, Int[Array, ""], Float[Array, " n_actions"]]:
        """Select and store the first action for a stream or episode.

        The observation is validated eagerly at this state-committing
        boundary: ``update`` commits only when the stored state is finite, so
        a non-finite value accepted here would be stored in
        ``last_observation`` and silently reject every later update. Traced
        inputs pass through to those runtime gates.
        """
        observation = _require_concrete_finite("observation", observation)
        new_state, action, probs = self._start(state, observation)
        return (
            _restore_critic_host_clocks(new_state, state.critic_state),
            action,
            probs,
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def _start(
        self,
        state: NonlinearHordeActorCriticState,
        observation: Array,
    ) -> tuple[NonlinearHordeActorCriticState, Int[Array, ""], Float[Array, " n_actions"]]:
        """Jitted implementation of one checked episode start."""
        action, key, probs = self.select_action(state, observation)
        new_state = state.replace(  # type: ignore[attr-defined]
            last_observation=observation,
            last_action=action,
            rng_key=key,
        )
        return new_state, action, probs

    def update(
        self,
        state: NonlinearHordeActorCriticState,
        reward: Array,
        observation: Array,
        auxiliary_cumulants: Array | None = None,
        discount: Array | None = None,
    ) -> NonlinearHordeActorCriticUpdateResult:
        """Update MLP actor and Horde critic from one transition."""
        result = self._update(state, reward, observation, auxiliary_cumulants, discount)
        return cast(
            NonlinearHordeActorCriticUpdateResult,
            _restore_update_result_critic_host_clocks(result, state.critic_state),
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def _update(
        self,
        state: NonlinearHordeActorCriticState,
        reward: Array,
        observation: Array,
        auxiliary_cumulants: Array | None = None,
        discount: Array | None = None,
    ) -> NonlinearHordeActorCriticUpdateResult:
        """Update MLP actor and Horde critic from one transition.

        Args:
            state: Current state with a valid previous observation/action.
            reward: Scalar reward for the value head.
            observation: Next observation.
            auxiliary_cumulants: Optional cumulants for non-value heads.
            discount: Optional outgoing value-head discount, saved for the
                next accepted actor update; prior eligibility uses the last
                accepted transition discount.

        Returns:
            :class:`NonlinearHordeActorCriticUpdateResult`.
        """
        if state.previous_discount.shape != () or state.previous_discount.dtype != jnp.float32:
            raise ValueError("state.previous_discount must be a scalar float32")
        cfg = self._config
        prev_obs = state.last_observation
        action_valid = (state.last_action >= 0) & (state.last_action < cfg.n_actions)
        safe_last_action = jnp.clip(state.last_action, 0, cfg.n_actions - 1)
        value = self.value(state, prev_obs)
        next_value = self.value(state, observation)

        value_gamma = self._critic.horde_spec.gammas[cfg.value_head_index]
        value_discount = (
            value_gamma if discount is None else jnp.asarray(discount, dtype=jnp.float32)
        )

        if auxiliary_cumulants is None:
            auxiliary_cumulants = jnp.zeros((self._critic.n_demons - 1,), dtype=jnp.float32)
        auxiliary_cumulants = jnp.asarray(auxiliary_cumulants, dtype=jnp.float32)
        idx = cfg.value_head_index
        cumulants_before = auxiliary_cumulants[:idx]
        cumulants_after = auxiliary_cumulants[idx:]
        cumulants = jnp.concatenate(
            (cumulants_before, jnp.asarray(reward, dtype=jnp.float32)[None], cumulants_after)
        )

        if discount is None:
            critic_result = self._critic.update(
                state.critic_state, prev_obs, cumulants, observation
            )
        else:
            discounts = self._critic.horde_spec.gammas.at[idx].set(value_discount)
            critic_result = self._critic.update_with_discounts(
                state.critic_state, prev_obs, cumulants, observation, discounts
            )
        critic_result = _clear_terminal_value_trace(
            self._critic, critic_result, idx, value_discount
        )
        td_error = critic_result.td_errors[idx]
        actor_td_error = (
            td_error
            if cfg.actor_td_error_clip is None
            else jnp.clip(td_error, -cfg.actor_td_error_clip, cfg.actor_td_error_clip)
        )
        actor_td_error_normalizer = state.actor_td_error_normalizer
        if cfg.actor_td_error_normalizer_decay is not None:
            decay = jnp.asarray(cfg.actor_td_error_normalizer_decay, dtype=jnp.float32)
            actor_td_error_normalizer = _skip_zero_scale(decay, actor_td_error_normalizer) + (
                1.0 - decay
            ) * jnp.abs(actor_td_error)
            # Divide by the EMA itself. Because the EMA always contains the
            # (1 - decay) * |td| term, |td / EMA| <= 1 / (1 - decay), so no
            # stability floor is needed; a fixed positive floor would silently
            # substitute its own scale whenever the recent magnitude drops
            # below it and distort the normalized magnitude there.
            normalizer_denominator = jnp.where(
                actor_td_error_normalizer > 0.0, actor_td_error_normalizer, 1.0
            )
            actor_td_error = actor_td_error / normalizer_denominator

        # Policy gradient via jax.grad through the full MLP forward pass
        actor_params = (
            state.actor_trunk.weights,
            state.actor_trunk.biases,
            state.actor_head_w,
            state.actor_head_b,
        )
        grads = _nlhac_grad(
            actor_params,
            prev_obs,
            safe_last_action,
            cfg.leaky_relu_slope,
            cfg.use_layer_norm,
            cfg.temperature,
            cfg.actor_epsilon,
        )
        grad_trunk_w, grad_trunk_b, grad_head_w, grad_head_b = grads
        grad_trunk_w, grad_trunk_b, grad_head_w, grad_head_b = _clip_nlhac_actor_grads(
            grad_trunk_w,
            grad_trunk_b,
            grad_head_w,
            grad_head_b,
            cfg.actor_gradient_clip_norm,
        )

        # Incoming gamma_t retains earlier credit; outgoing gamma_{t+1}
        # controls bootstrapping and clears traces only after reward learning.
        actor_decay = state.previous_discount * cfg.actor_lamda
        n_hidden = len(cfg.hidden_sizes)

        new_trunk_traces: list[Array] = []
        for i in range(n_hidden):
            new_trunk_traces.append(
                _skip_zero_scale(actor_decay, state.actor_trunk_traces[2 * i]) + grad_trunk_w[i]
            )
            new_trunk_traces.append(
                _skip_zero_scale(actor_decay, state.actor_trunk_traces[2 * i + 1]) + grad_trunk_b[i]
            )

        new_head_trace_w = _skip_zero_scale(actor_decay, state.actor_head_trace_w) + grad_head_w
        new_head_trace_b = _skip_zero_scale(actor_decay, state.actor_head_trace_b) + grad_head_b

        # Per-weight Autostep updates: step = alpha_i * z_i; caller applies error * step
        new_trunk_opt_states: list[AutostepParamState] = []
        trunk_w_steps: list[Array] = []
        trunk_b_steps: list[Array] = []
        optimizer_updates_applied: list[Array] = []
        for i in range(n_hidden):
            raw_w, new_opt_w, w_update_applied = _update_from_gradient_with_diagnostics(
                self._actor_optimizer,
                state.actor_trunk_opt_states[2 * i],
                new_trunk_traces[2 * i],
                error=actor_td_error,
                param=state.actor_trunk.weights[i],
            )
            raw_b, new_opt_b, b_update_applied = _update_from_gradient_with_diagnostics(
                self._actor_optimizer,
                state.actor_trunk_opt_states[2 * i + 1],
                new_trunk_traces[2 * i + 1],
                error=actor_td_error,
                param=state.actor_trunk.biases[i],
            )
            new_trunk_opt_states.extend([new_opt_w, new_opt_b])
            trunk_w_steps.append(raw_w)
            trunk_b_steps.append(raw_b)
            optimizer_updates_applied.extend((w_update_applied, b_update_applied))

        raw_head_w, new_head_opt_w, head_w_update_applied = _update_from_gradient_with_diagnostics(
            self._actor_optimizer,
            state.actor_head_opt_w,
            new_head_trace_w,
            error=actor_td_error,
            param=state.actor_head_w,
        )
        raw_head_b, new_head_opt_b, head_b_update_applied = _update_from_gradient_with_diagnostics(
            self._actor_optimizer,
            state.actor_head_opt_b,
            new_head_trace_b,
            error=actor_td_error,
            param=state.actor_head_b,
        )
        optimizer_updates_applied.extend((head_w_update_applied, head_b_update_applied))
        head_w_step = raw_head_w
        head_b_step = raw_head_b
        step_error = _gradient_step_error(self._actor_optimizer, actor_td_error)

        bound_metric = jnp.array(1.0, dtype=jnp.float32)
        if self._actor_bounder is not None:
            flat_steps = (
                *trunk_w_steps,
                *trunk_b_steps,
                head_w_step,
                head_b_step,
            )
            flat_params = (
                *state.actor_trunk.weights,
                *state.actor_trunk.biases,
                state.actor_head_w,
                state.actor_head_b,
            )
            bounded_steps, bound_metric = self._actor_bounder.bound(
                flat_steps,
                step_error,
                flat_params,
            )
            trunk_w_steps = list(bounded_steps[:n_hidden])
            trunk_b_steps = list(bounded_steps[n_hidden : 2 * n_hidden])
            head_w_step = bounded_steps[2 * n_hidden]
            head_b_step = bounded_steps[2 * n_hidden + 1]
        trunk_w_steps = [step_error * step for step in trunk_w_steps]
        trunk_b_steps = [step_error * step for step in trunk_b_steps]
        head_w_step = step_error * head_w_step
        head_b_step = step_error * head_b_step

        new_trunk_weights = tuple(
            w + step for w, step in zip(state.actor_trunk.weights, trunk_w_steps)
        )
        new_trunk_biases = tuple(
            b + step for b, step in zip(state.actor_trunk.biases, trunk_b_steps)
        )
        new_head_w = state.actor_head_w + head_w_step
        new_head_b = state.actor_head_b + head_b_step

        carry_traces = value_discount != 0.0
        zeroed_trunk_traces = tuple(
            jnp.where(carry_traces, t, jnp.zeros_like(t)) for t in new_trunk_traces
        )

        updated = state.replace(  # type: ignore[attr-defined]
            actor_trunk=MLPParams(  # type: ignore[call-arg]
                {"weights": new_trunk_weights, "biases": new_trunk_biases}
            ),
            actor_head_w=new_head_w,
            actor_head_b=new_head_b,
            actor_trunk_traces=zeroed_trunk_traces,
            actor_head_trace_w=jnp.where(
                carry_traces, new_head_trace_w, jnp.zeros_like(new_head_trace_w)
            ),
            actor_head_trace_b=jnp.where(
                carry_traces, new_head_trace_b, jnp.zeros_like(new_head_trace_b)
            ),
            actor_trunk_opt_states=tuple(new_trunk_opt_states),
            actor_head_opt_w=new_head_opt_w,
            actor_head_opt_b=new_head_opt_b,
            actor_td_error_normalizer=actor_td_error_normalizer,
            previous_discount=value_discount,
            critic_state=critic_result.state,
            step_count=_saturating_int32_counter_increment(state.step_count),
        )
        next_action, key, next_policy = self.select_action(updated, observation)
        proposed_state = updated.replace(
            last_observation=observation,
            last_action=next_action,
            rng_key=key,
        )
        inputs_valid = (
            (state.step_count >= 0)
            & action_valid
            & jnp.isfinite(jnp.squeeze(reward))
            & jnp.all(jnp.isfinite(observation))
            & jnp.isfinite(value_discount)
            & (value_discount >= 0.0)
            & (value_discount <= 1.0)
            & (state.previous_discount >= 0.0)
            & (state.previous_discount <= 1.0)
            & jnp.isfinite(value)
            & ((value_discount == 0.0) | jnp.isfinite(next_value))
            & jnp.isfinite(td_error)
            & jnp.isfinite(bound_metric)
            & jnp.all(jnp.isfinite(next_policy))
            & (next_action >= 0)
            & (next_action < cfg.n_actions)
        )
        nested_update_applied = (
            critic_result.update_applied
            & critic_result.head_updates_applied[cfg.value_head_index]
            & jnp.all(jnp.stack(optimizer_updates_applied))
        )
        previous_checked = state
        if cfg.actor_td_error_normalizer_decay == 0.0:
            previous_checked = state.replace(  # type: ignore[attr-defined]
                actor_td_error_normalizer=jnp.zeros_like(state.actor_td_error_normalizer),
            )
        new_state, update_applied = _commit_scan_safe_actor_state(
            state,
            proposed_state,
            inputs_valid,
            nested_update_applied,
            previous_checked,
        )
        committed_critic_result = _rollback_critic_result(
            critic_result,
            state.critic_state,
            update_applied,
        )
        return NonlinearHordeActorCriticUpdateResult(  # type: ignore[call-arg]
            state=new_state,
            action=jnp.where(update_applied, next_action, state.last_action),
            policy=jnp.where(update_applied, next_policy, jnp.zeros_like(next_policy)),
            value=jnp.where(update_applied, value, 0.0),
            next_value=jnp.where(update_applied & (value_discount != 0.0), next_value, 0.0),
            td_error=jnp.where(update_applied, td_error, 0.0),
            bound_metric=jnp.where(update_applied, bound_metric, 0.0),
            critic_result=committed_critic_result,
            update_applied=update_applied,
        )


def run_nonlinear_horde_actor_critic_from_arrays(
    agent: NonlinearHordeActorCriticAgent,
    state: NonlinearHordeActorCriticState,
    observations: Float[Array, "num_steps feature_dim"],
    rewards: Float[Array, " num_steps"],
    next_observations: Float[Array, "num_steps feature_dim"],
    auxiliary_cumulants: Float[Array, "num_steps n_aux"] | None = None,
    discounts: Float[Array, " num_steps"] | None = None,
) -> NonlinearHordeActorCriticArrayResult:
    """Scan-based nonlinear Horde actor-critic loop.

    Args:
        agent: Nonlinear Horde actor-critic agent.
        state: Initial state (must have been primed via :meth:`start`).
        observations: Observations at each step, shape ``(T, D)``.
        rewards: Scalar rewards, shape ``(T,)``.
        next_observations: Next observations, shape ``(T, D)``.
        auxiliary_cumulants: Optional per-step auxiliary cumulants.
        discounts: Optional per-step value-head discounts.

    Returns:
        :class:`NonlinearHordeActorCriticArrayResult`.

    Raises:
        TypeError: If an input is not a JAX or NumPy array.
        ValueError: If ``rewards`` is empty, exceeds the documented
            scan-length ceiling (``_HORDE_AC_SEQUENCE_MAX_STEPS``), or the
            other step arrays do not share its leading length.
    """
    num_steps = _require_horde_ac_sequence_length("rewards", rewards)
    _require_horde_ac_matching_length("observations", observations, expected=num_steps)
    _require_horde_ac_matching_length("next_observations", next_observations, expected=num_steps)
    if auxiliary_cumulants is not None:
        _require_horde_ac_matching_length(
            "auxiliary_cumulants", auxiliary_cumulants, expected=num_steps
        )
    if discounts is not None:
        _require_horde_ac_matching_length("discounts", discounts, expected=num_steps)
    if auxiliary_cumulants is None:
        auxiliary_cumulants = jnp.zeros(
            (rewards.shape[0], agent.critic.n_demons - 1), dtype=jnp.float32
        )
    if discounts is None:
        discounts = jnp.full_like(
            rewards,
            agent.critic.horde_spec.gammas[agent.config.value_head_index],
        )

    def _scan_fn(
        carry: NonlinearHordeActorCriticState,
        inputs: tuple[Array, Array, Array, Array, Array],
    ) -> tuple[
        NonlinearHordeActorCriticState,
        tuple[Array, Array, Array, Array, Array, Array],
    ]:
        obs, reward, next_obs, aux, disc = inputs
        started, current_action, current_policy = agent.start(carry, obs)
        result = agent.update(started, reward, next_obs, aux, disc)
        committed_state = jax.lax.cond(
            result.update_applied,
            lambda: result.state,
            lambda: carry,
        )
        return committed_state, (
            # The action for this row was sampled even when the learning
            # update is rejected; reporting 0 would falsify the recorded
            # trajectory. (This runner samples on-policy only, so the
            # action is always a valid index.)
            current_action,
            jnp.where(result.update_applied, current_policy, jnp.zeros_like(current_policy)),
            result.value,
            result.td_error,
            result.critic_result.td_errors,
            result.update_applied,
        )

    (
        final_state,
        (
            out_actions,
            policies,
            values,
            td_errors,
            critic_td_errors,
            updates_applied,
        ),
    ) = jax.lax.scan(
        _scan_fn,
        state,
        (observations, rewards, next_observations, auxiliary_cumulants, discounts),
    )
    final_state = _restore_critic_host_clocks(final_state, state.critic_state)
    return NonlinearHordeActorCriticArrayResult(  # type: ignore[call-arg]
        state=final_state,
        actions=out_actions,
        policies=policies,
        values=values,
        td_errors=td_errors,
        critic_td_errors=critic_td_errors,
        updates_applied=updates_applied,
    )


@dataclasses.dataclass(frozen=True)
class NonlinearQHordeActorCriticConfig:
    """Configuration for an MLP actor with an action-value Horde critic."""

    n_actions: int
    gamma: float = 0.99
    actor_lamda: float = 0.9
    temperature: float = 0.5
    hidden_sizes: tuple[int, ...] = (64,)
    actor_sparsity: float = 0.9
    leaky_relu_slope: float = 0.01
    use_layer_norm: bool = True
    actor_td_error_clip: float | None = None
    actor_gradient_clip_norm: float | None = None
    critic_target: str = "expected_sarsa"
    actor_update: str = "td_error"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "n_actions",
            _require_int32("n_actions", self.n_actions, minimum=1),
        )
        object.__setattr__(
            self,
            "hidden_sizes",
            _validate_hidden_sizes(self.hidden_sizes),
        )
        if type(self.use_layer_norm) is not bool:
            raise ValueError("use_layer_norm must be an exact bool")
        gamma = _validated_actor_float("gamma", self.gamma, lower=0.0, upper=1.0)
        actor_lamda = _validated_actor_float(
            "actor_lamda", self.actor_lamda, lower=0.0, upper=1.0
        )
        temperature = _validated_actor_temperature(self.temperature)
        actor_sparsity = _validated_actor_float(
            "actor_sparsity", self.actor_sparsity, lower=0.0, upper=1.0
        )
        leaky_relu_slope = _validated_actor_float(
            "leaky_relu_slope", self.leaky_relu_slope, lower=0.0
        )
        actor_td_error_clip = (
            _validated_actor_float(
                "actor_td_error_clip",
                self.actor_td_error_clip,
                positive=True,
            )
            if self.actor_td_error_clip is not None
            else None
        )
        actor_gradient_clip_norm = (
            _validated_actor_float(
                "actor_gradient_clip_norm",
                self.actor_gradient_clip_norm,
                positive=True,
            )
            if self.actor_gradient_clip_norm is not None
            else None
        )
        if type(self.critic_target) is not str or self.critic_target not in {
            "expected_sarsa",
            "sampled_sarsa",
        }:
            raise ValueError("critic_target must be 'expected_sarsa' or 'sampled_sarsa'")
        if type(self.actor_update) is not str or self.actor_update not in {
            "td_error",
            "expected_advantage",
        }:
            raise ValueError("actor_update must be 'td_error' or 'expected_advantage'")
        object.__setattr__(self, "gamma", gamma)
        object.__setattr__(self, "actor_lamda", actor_lamda)
        object.__setattr__(self, "temperature", temperature)
        object.__setattr__(self, "actor_sparsity", actor_sparsity)
        object.__setattr__(self, "leaky_relu_slope", leaky_relu_slope)
        object.__setattr__(self, "actor_td_error_clip", actor_td_error_clip)
        object.__setattr__(self, "actor_gradient_clip_norm", actor_gradient_clip_norm)
        _nonlinear_actor_resources(self.n_actions, self.hidden_sizes, 1)

    def actor_resource_budget(self, feature_dim: object) -> dict[str, int]:
        """Return the exact actor-only state budget for an input width."""
        return _nonlinear_actor_resources(self.n_actions, self.hidden_sizes, feature_dim)

    def to_config(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        config = dataclasses.asdict(self)
        config["hidden_sizes"] = list(self.hidden_sizes)
        return config

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> NonlinearQHordeActorCriticConfig:
        """Reconstruct from :meth:`to_config` output."""
        payload = _exact_config_payload(
            config,
            frozenset(field.name for field in dataclasses.fields(cls)),
        )
        if type(payload["hidden_sizes"]) is not list:
            raise ValueError("serialized hidden_sizes must be an exact built-in list")
        payload["hidden_sizes"] = tuple(payload["hidden_sizes"])
        return cls(**payload)


@chex.dataclass(frozen=True)
class NonlinearQHordeActorCriticUpdateResult:
    """Result from one nonlinear action-value Horde actor-critic update."""

    state: NonlinearHordeActorCriticState
    action: Int[Array, ""]
    policy: Float[Array, " n_actions"]
    q_values: Float[Array, " n_actions"]
    next_q_values: Float[Array, " n_actions"]
    target: Float[Array, ""]
    td_error: Float[Array, ""]
    bound_metric: Float[Array, ""]
    critic_result: HordeUpdateResult
    update_applied: Bool[Array, ""]


class NonlinearQHordeActorCriticAgent:
    """MLP policy-gradient actor with an action-value Step 3 Horde critic."""

    def __init__(
        self,
        config: NonlinearQHordeActorCriticConfig,
        critic: HordeLearner,
        actor_optimizer: Autostep | None = None,
        actor_bounder: Bounder | None = None,
    ) -> None:
        if config.n_actions <= 0:
            raise ValueError("n_actions must be positive")
        if not 0.0 <= config.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if config.temperature <= 0:
            raise ValueError("temperature must be positive")
        if config.actor_td_error_clip is not None and config.actor_td_error_clip <= 0:
            raise ValueError("actor_td_error_clip must be positive when provided")
        if config.actor_gradient_clip_norm is not None and config.actor_gradient_clip_norm <= 0:
            raise ValueError("actor_gradient_clip_norm must be positive when provided")
        if type(config.critic_target) is not str or config.critic_target not in {
            "expected_sarsa",
            "sampled_sarsa",
        }:
            raise ValueError("critic_target must be 'expected_sarsa' or 'sampled_sarsa'")
        if type(config.actor_update) is not str or config.actor_update not in {
            "td_error",
            "expected_advantage",
        }:
            raise ValueError("actor_update must be 'td_error' or 'expected_advantage'")
        if critic.n_demons < config.n_actions:
            raise ValueError("critic must have at least one head per action")
        for idx, demon in enumerate(critic.horde_spec.demons[: config.n_actions]):
            if demon.demon_type is not DemonType.CONTROL:
                raise ValueError(f"critic head {idx} must be a control demon")
            if demon.gamma != 0.0:
                raise ValueError(
                    f"critic action head {idx} must use gamma=0 because the "
                    "adapter supplies an already-bootstrapped SARSA target"
                )
        self._config = config
        self._critic = critic
        self._actor_optimizer = (
            actor_optimizer if actor_optimizer is not None else Autostep(initial_step_size=0.01)
        )
        if self._actor_optimizer.supported_for_mlp() is not True:
            raise ValueError(
                f"actor_optimizer {type(self._actor_optimizer).__name__} does not support "
                "the MLP shape-generic update API"
            )
        self._actor_bounder = actor_bounder

    @property
    def config(self) -> NonlinearQHordeActorCriticConfig:
        """Agent configuration."""
        return self._config

    @property
    def critic(self) -> HordeLearner:
        """Underlying action-value Horde critic."""
        return self._critic

    @property
    def actor_optimizer(self) -> Autostep:
        """Per-weight actor optimizer."""
        return self._actor_optimizer

    @property
    def actor_bounder(self) -> Bounder | None:
        """Optional actor update bounder."""
        return self._actor_bounder

    def to_config(self) -> dict[str, Any]:
        """Serialize this agent to a dictionary."""
        return {
            "type": "NonlinearQHordeActorCriticAgent",
            "config": self._config.to_config(),
            "critic": self._critic.to_config(),
            "actor_optimizer": self._actor_optimizer.to_config(),
            "actor_bounder": (
                self._actor_bounder.to_config() if self._actor_bounder is not None else None
            ),
        }

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> NonlinearQHordeActorCriticAgent:
        """Reconstruct from :meth:`to_config` output."""
        payload = _exact_construction_payload(
            config,
            expected_type="NonlinearQHordeActorCriticAgent",
            expected_fields=frozenset(
                {"config", "critic", "actor_optimizer", "actor_bounder"}
            ),
        )
        actor_opt: Autostep | None = None
        actor_optimizer_cfg = payload["actor_optimizer"]
        if actor_optimizer_cfg is not None:
            actor_opt = cast(Autostep, optimizer_from_config(actor_optimizer_cfg))
        return cls(
            config=NonlinearQHordeActorCriticConfig.from_config(payload["config"]),
            critic=HordeLearner.from_config(payload["critic"]),
            actor_optimizer=actor_opt,
            actor_bounder=bounder_from_config(payload["actor_bounder"])
            if payload["actor_bounder"] is not None
            else None,
        )

    def init(self, feature_dim: int, key: Array) -> NonlinearHordeActorCriticState:
        """Initialize MLP actor and action-value Horde critic state."""
        self._config.actor_resource_budget(feature_dim)
        actor_key, critic_key = jr.split(key)
        cfg = self._config
        trunk_weights: list[Array] = []
        trunk_biases: list[Array] = []
        trunk_traces: list[Array] = []
        trunk_opt_states: list[AutostepParamState] = []
        in_dim = feature_dim
        for hidden_dim in cfg.hidden_sizes:
            subkey, actor_key = jr.split(actor_key)
            weight = sparse_init(
                subkey,
                (hidden_dim, in_dim),
                sparsity=cfg.actor_sparsity,
            )
            bias = jnp.zeros((hidden_dim,), dtype=jnp.float32)
            trunk_weights.append(weight)
            trunk_biases.append(bias)
            trunk_traces.extend([jnp.zeros_like(weight), jnp.zeros_like(bias)])
            trunk_opt_states.append(self._actor_optimizer.init_for_shape(weight.shape))
            trunk_opt_states.append(self._actor_optimizer.init_for_shape(bias.shape))
            in_dim = hidden_dim

        subkey, actor_key = jr.split(actor_key)
        actor_head_w = sparse_init(
            subkey,
            (cfg.n_actions, in_dim),
            sparsity=cfg.actor_sparsity,
        )
        actor_head_b = jnp.zeros((cfg.n_actions,), dtype=jnp.float32)
        return NonlinearHordeActorCriticState(  # type: ignore[call-arg]
            actor_trunk=MLPParams(  # type: ignore[call-arg]
                {"weights": tuple(trunk_weights), "biases": tuple(trunk_biases)}
            ),
            actor_head_w=actor_head_w,
            actor_head_b=actor_head_b,
            actor_trunk_traces=tuple(trunk_traces),
            actor_head_trace_w=jnp.zeros_like(actor_head_w),
            actor_head_trace_b=jnp.zeros_like(actor_head_b),
            actor_trunk_opt_states=tuple(trunk_opt_states),
            actor_head_opt_w=self._actor_optimizer.init_for_shape(actor_head_w.shape),
            actor_head_opt_b=self._actor_optimizer.init_for_shape(actor_head_b.shape),
            actor_td_error_normalizer=jnp.array(0.0, dtype=jnp.float32),
            previous_discount=jnp.array(1.0, dtype=jnp.float32),
            critic_state=self._critic.init(feature_dim, critic_key),
            last_observation=jnp.zeros((feature_dim,), dtype=jnp.float32),
            last_action=jnp.array(-1, dtype=jnp.int32),
            rng_key=actor_key,
            step_count=jnp.array(0, dtype=jnp.int32),
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def policy(
        self,
        state: NonlinearHordeActorCriticState,
        observation: Array,
    ) -> Float[Array, " n_actions"]:
        """Compute softmax action probabilities for one observation."""
        cfg = self._config
        hidden = MultiHeadMLPLearner._trunk_forward(
            state.actor_trunk.weights,
            state.actor_trunk.biases,
            observation,
            cfg.leaky_relu_slope,
            cfg.use_layer_norm,
        )
        logits = _finite_cancelling_matvec(state.actor_head_w, hidden) + state.actor_head_b
        return jax.nn.softmax(
            _temperature_scaled_logits(logits, cfg.temperature)
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def q_values(self, state: NonlinearHordeActorCriticState, observation: Array) -> Array:
        """Compute action values from the first ``n_actions`` Horde heads."""
        values = self._critic.predict(state.critic_state, observation)
        return cast(Array, values[: self._config.n_actions])

    @functools.partial(jax.jit, static_argnums=(0,))
    def select_action(
        self,
        state: NonlinearHordeActorCriticState,
        observation: Array,
    ) -> tuple[Int[Array, ""], Array, Float[Array, " n_actions"]]:
        """Sample one action from the current softmax policy."""
        key, sample_key = jr.split(state.rng_key)
        probs = self.policy(state, observation)
        action = jr.categorical(
            sample_key,
            jnp.log(probs),
            mode="high",
        ).astype(jnp.int32)
        return action, key, probs

    def start(
        self,
        state: NonlinearHordeActorCriticState,
        observation: Array,
    ) -> tuple[NonlinearHordeActorCriticState, Int[Array, ""], Float[Array, " n_actions"]]:
        """Select and store the first action for a stream or episode.

        The observation is validated eagerly at this state-committing
        boundary: ``update`` commits only when the stored state is finite, so
        a non-finite value accepted here would be stored in
        ``last_observation`` and silently reject every later update. Traced
        inputs pass through to those runtime gates.
        """
        observation = _require_concrete_finite("observation", observation)
        new_state, action, probs = self._start(state, observation)
        return (
            _restore_critic_host_clocks(new_state, state.critic_state),
            action,
            probs,
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def _start(
        self,
        state: NonlinearHordeActorCriticState,
        observation: Array,
    ) -> tuple[NonlinearHordeActorCriticState, Int[Array, ""], Float[Array, " n_actions"]]:
        """Jitted implementation of one checked episode start."""
        action, key, probs = self.select_action(state, observation)
        return (
            state.replace(  # type: ignore[attr-defined]
                last_observation=observation,
                last_action=action,
                rng_key=key,
            ),
            action,
            probs,
        )

    def update(
        self,
        state: NonlinearHordeActorCriticState,
        reward: Array,
        observation: Array,
        terminated: Array,
        prediction_cumulants: Array | None = None,
    ) -> NonlinearQHordeActorCriticUpdateResult:
        """Update actor and action-value Horde critic from one transition."""
        result = self._update(state, reward, observation, terminated, prediction_cumulants)
        return cast(
            NonlinearQHordeActorCriticUpdateResult,
            _restore_update_result_critic_host_clocks(result, state.critic_state),
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def _update(
        self,
        state: NonlinearHordeActorCriticState,
        reward: Array,
        observation: Array,
        terminated: Array,
        prediction_cumulants: Array | None = None,
    ) -> NonlinearQHordeActorCriticUpdateResult:
        cfg = self._config
        prev_obs = state.last_observation
        action_valid = (state.last_action >= 0) & (state.last_action < cfg.n_actions)
        safe_last_action = jnp.clip(state.last_action, 0, cfg.n_actions - 1)
        next_policy = self.policy(state, observation)
        sampled_next_action, sampled_key, sampled_policy = self.select_action(
            state,
            observation,
        )
        q_previous = self.q_values(state, prev_obs)
        q_next = self.q_values(state, observation)
        effective_gamma = jnp.where(terminated, 0.0, cfg.gamma)
        next_value = (
            q_next[sampled_next_action]
            if cfg.critic_target == "sampled_sarsa"
            else jnp.dot(next_policy, q_next)
        )
        target = jnp.asarray(reward, dtype=jnp.float32) + _skip_zero_scale(
            effective_gamma, next_value
        )
        td_error = target - q_previous[safe_last_action]

        cumulants = jnp.full(self._critic.n_demons, jnp.nan, dtype=jnp.float32)
        cumulants = cumulants.at[safe_last_action].set(target)
        if prediction_cumulants is not None:
            cumulants = cumulants.at[cfg.n_actions :].set(prediction_cumulants)
        # A terminal transition must not bootstrap any demon: in continuing
        # mode the observation is already the next episode's reset
        # observation, so every discount is zero and a prediction target is
        # its cumulant plus the demon's terminal reward. Action heads already
        # use gamma=0, so only the prediction demons change.
        critic_discounts = jnp.where(
            terminated,
            jnp.zeros_like(self._critic.horde_spec.gammas),
            self._critic.horde_spec.gammas,
        )
        critic_result = self._critic.update_with_discounts(
            state.critic_state,
            prev_obs,
            cumulants,
            observation,
            critic_discounts,
        )
        # A terminal transition ends the episode for the prediction demons
        # too: their traces decay by the spec gamma * lamda, so the stored
        # trace would be credited to the next episode's first TD error.
        # The terminal update above has already used the traces; clear them
        # now. Action heads keep theirs: gamma=0 forces gamma * lamda = 0.
        if self._critic.n_demons > cfg.n_actions:
            _pred_traces = list(critic_result.state.head_traces)
            for _i in range(cfg.n_actions, self._critic.n_demons):
                _w, _b = _pred_traces[_i]
                _pred_traces[_i] = (
                    jnp.where(terminated, jnp.zeros_like(_w), _w),
                    jnp.where(terminated, jnp.zeros_like(_b), _b),
                )
            critic_result = critic_result.replace(  # type: ignore[attr-defined]
                state=critic_result.state.replace(  # type: ignore[attr-defined]
                    head_traces=tuple(_pred_traces)
                )
            )

        actor_td_error = (
            td_error
            if cfg.actor_td_error_clip is None
            else jnp.clip(td_error, -cfg.actor_td_error_clip, cfg.actor_td_error_clip)
        )
        actor_params = (
            state.actor_trunk.weights,
            state.actor_trunk.biases,
            state.actor_head_w,
            state.actor_head_b,
        )
        if cfg.actor_update == "expected_advantage":
            policy = self.policy(state, prev_obs)
            state_value = jnp.dot(policy, q_previous)
            advantages = q_previous - state_value
            grads = _nlqhac_expected_advantage_grad(
                actor_params,
                prev_obs,
                advantages,
                cfg.leaky_relu_slope,
                cfg.use_layer_norm,
                cfg.temperature,
            )
            actor_signal = jnp.array(1.0, dtype=jnp.float32)
        else:
            grads = _nlhac_grad(
                actor_params,
                prev_obs,
                safe_last_action,
                cfg.leaky_relu_slope,
                cfg.use_layer_norm,
                cfg.temperature,
                0.0,
            )
            actor_signal = actor_td_error
        grad_trunk_w, grad_trunk_b, grad_head_w, grad_head_b = grads
        grad_trunk_w, grad_trunk_b, grad_head_w, grad_head_b = _clip_nlhac_actor_grads(
            grad_trunk_w,
            grad_trunk_b,
            grad_head_w,
            grad_head_b,
            cfg.actor_gradient_clip_norm,
        )

        # Credit retained within-episode eligibility before clearing terminal traces.
        actor_decay = jnp.asarray(cfg.gamma, dtype=jnp.float32) * cfg.actor_lamda
        n_hidden = len(cfg.hidden_sizes)
        new_trunk_traces: list[Array] = []
        for i in range(n_hidden):
            new_trunk_traces.append(
                _skip_zero_scale(actor_decay, state.actor_trunk_traces[2 * i]) + grad_trunk_w[i]
            )
            new_trunk_traces.append(
                _skip_zero_scale(actor_decay, state.actor_trunk_traces[2 * i + 1]) + grad_trunk_b[i]
            )
        new_head_trace_w = _skip_zero_scale(actor_decay, state.actor_head_trace_w) + grad_head_w
        new_head_trace_b = _skip_zero_scale(actor_decay, state.actor_head_trace_b) + grad_head_b

        new_trunk_opt_states: list[AutostepParamState] = []
        trunk_w_steps: list[Array] = []
        trunk_b_steps: list[Array] = []
        optimizer_updates_applied: list[Array] = []
        for i in range(n_hidden):
            raw_w, new_opt_w, w_update_applied = _update_from_gradient_with_diagnostics(
                self._actor_optimizer,
                state.actor_trunk_opt_states[2 * i],
                new_trunk_traces[2 * i],
                error=actor_signal,
                param=state.actor_trunk.weights[i],
            )
            raw_b, new_opt_b, b_update_applied = _update_from_gradient_with_diagnostics(
                self._actor_optimizer,
                state.actor_trunk_opt_states[2 * i + 1],
                new_trunk_traces[2 * i + 1],
                error=actor_signal,
                param=state.actor_trunk.biases[i],
            )
            new_trunk_opt_states.extend([new_opt_w, new_opt_b])
            trunk_w_steps.append(raw_w)
            trunk_b_steps.append(raw_b)
            optimizer_updates_applied.extend((w_update_applied, b_update_applied))

        raw_head_w, new_head_opt_w, head_w_update_applied = _update_from_gradient_with_diagnostics(
            self._actor_optimizer,
            state.actor_head_opt_w,
            new_head_trace_w,
            error=actor_signal,
            param=state.actor_head_w,
        )
        raw_head_b, new_head_opt_b, head_b_update_applied = _update_from_gradient_with_diagnostics(
            self._actor_optimizer,
            state.actor_head_opt_b,
            new_head_trace_b,
            error=actor_signal,
            param=state.actor_head_b,
        )
        optimizer_updates_applied.extend((head_w_update_applied, head_b_update_applied))
        head_w_step = raw_head_w
        head_b_step = raw_head_b
        step_error = _gradient_step_error(self._actor_optimizer, actor_signal)

        bound_metric = jnp.array(1.0, dtype=jnp.float32)
        if self._actor_bounder is not None:
            bounded_steps, bound_metric = self._actor_bounder.bound(
                (*trunk_w_steps, *trunk_b_steps, head_w_step, head_b_step),
                step_error,
                (
                    *state.actor_trunk.weights,
                    *state.actor_trunk.biases,
                    state.actor_head_w,
                    state.actor_head_b,
                ),
            )
            trunk_w_steps = list(bounded_steps[:n_hidden])
            trunk_b_steps = list(bounded_steps[n_hidden : 2 * n_hidden])
            head_w_step = bounded_steps[2 * n_hidden]
            head_b_step = bounded_steps[2 * n_hidden + 1]
        trunk_w_steps = [step_error * step for step in trunk_w_steps]
        trunk_b_steps = [step_error * step for step in trunk_b_steps]
        head_w_step = step_error * head_w_step
        head_b_step = step_error * head_b_step

        carry_traces = effective_gamma != 0.0
        updated = state.replace(  # type: ignore[attr-defined]
            actor_trunk=MLPParams(  # type: ignore[call-arg]
                {
                    "weights": tuple(
                        w + step for w, step in zip(state.actor_trunk.weights, trunk_w_steps)
                    ),
                    "biases": tuple(
                        b + step for b, step in zip(state.actor_trunk.biases, trunk_b_steps)
                    ),
                }
            ),
            actor_head_w=state.actor_head_w + head_w_step,
            actor_head_b=state.actor_head_b + head_b_step,
            actor_trunk_traces=tuple(
                jnp.where(carry_traces, trace, jnp.zeros_like(trace)) for trace in new_trunk_traces
            ),
            actor_head_trace_w=jnp.where(
                carry_traces, new_head_trace_w, jnp.zeros_like(new_head_trace_w)
            ),
            actor_head_trace_b=jnp.where(
                carry_traces, new_head_trace_b, jnp.zeros_like(new_head_trace_b)
            ),
            actor_trunk_opt_states=tuple(new_trunk_opt_states),
            actor_head_opt_w=new_head_opt_w,
            actor_head_opt_b=new_head_opt_b,
            critic_state=critic_result.state,
            step_count=_saturating_int32_counter_increment(state.step_count),
        )
        next_action, key, policy = (
            (sampled_next_action, sampled_key, sampled_policy)
            if cfg.critic_target == "sampled_sarsa"
            else self.select_action(updated, observation)
        )
        proposed_state = updated.replace(
            last_observation=observation,
            last_action=next_action,
            rng_key=key,
        )
        inputs_valid = (
            (state.step_count >= 0)
            & action_valid
            & jnp.isfinite(jnp.squeeze(reward))
            & jnp.all(jnp.isfinite(observation))
            & jnp.all(jnp.isfinite(next_policy))
            & jnp.all(jnp.isfinite(q_previous))
            & ((effective_gamma == 0.0) | jnp.all(jnp.isfinite(q_next)))
            & jnp.isfinite(target)
            & jnp.isfinite(td_error)
            & jnp.isfinite(bound_metric)
            & jnp.all(jnp.isfinite(policy))
            & (next_action >= 0)
            & (next_action < cfg.n_actions)
        )
        nested_update_applied = (
            critic_result.update_applied
            & critic_result.head_updates_applied[safe_last_action]
            & jnp.all(jnp.stack(optimizer_updates_applied))
        )
        new_state, update_applied = _commit_scan_safe_actor_state(
            state,
            proposed_state,
            inputs_valid,
            nested_update_applied,
        )
        committed_critic_result = _rollback_critic_result(
            critic_result,
            state.critic_state,
            update_applied,
        )
        return NonlinearQHordeActorCriticUpdateResult(  # type: ignore[call-arg]
            state=new_state,
            action=jnp.where(update_applied, next_action, state.last_action),
            policy=jnp.where(update_applied, policy, jnp.zeros_like(policy)),
            q_values=jnp.where(update_applied, q_previous, jnp.zeros_like(q_previous)),
            next_q_values=jnp.where(
                update_applied & (effective_gamma != 0.0),
                q_next,
                jnp.zeros_like(q_next),
            ),
            target=jnp.where(update_applied, target, 0.0),
            td_error=jnp.where(update_applied, td_error, 0.0),
            bound_metric=jnp.where(update_applied, bound_metric, 0.0),
            critic_result=committed_critic_result,
            update_applied=update_applied,
        )
