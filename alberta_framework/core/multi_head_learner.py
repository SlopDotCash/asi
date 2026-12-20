"""Multi-head MLP learner for multi-task continual learning.

Implements a shared-trunk, multi-head MLP architecture where hidden layers
are shared across prediction heads. Each head can be independently active
or inactive at each time step (NaN targets = inactive).

Architecture: ``Input -> [Dense(H) -> LayerNorm -> LeakyReLU] x N -> {Head_i: Dense(1)} x n_heads``

When ``use_layer_norm=False``:
``Input -> [Dense(H) -> LeakyReLU] x N -> {Head_i: Dense(1)} x n_heads``

The update uses VJP with accumulated cotangents to perform a single backward
pass through the trunk regardless of the number of heads.

Reference: Elsayed et al. 2024, "Streaming Deep Reinforcement Learning Finally Works"
"""

import dataclasses
import functools
import math
import operator
import time
from collections.abc import Callable, Mapping
from typing import Any, SupportsIndex, cast

import chex
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import Bool, Float, UInt

from alberta_framework.core._float32_scalars import validated_float32_scalar_with_ratio
from alberta_framework.core.initializers import sparse_init
from alberta_framework.core.learners import (
    _gradient_step_error,
    _update_from_gradient_with_diagnostics,
)
from alberta_framework.core.normalizers import (
    AnyNormalizerState,
    Normalizer,
    _checked_lifetime_words_increment,
    _lifetime_counter_valid,
    _saturating_int32_counter_increment,
    migrate_legacy_normalizer_state,
)
from alberta_framework.core.optimizers import (
    LMS,
    Bounder,
    Optimizer,
)
from alberta_framework.core.types import (
    AutostepParamState,
    AutostepState,
    IDBDParamState,
    IDBDState,
    LMSState,
    MLPParams,
    ObGDState,
    TraceMode,
)
from alberta_framework.core.update_safety import (
    floating_tree_is_finite as _floating_tree_is_finite,
)

MULTI_HEAD_MLP_STATE_SCHEMA = "alberta.multi-head-mlp-state.v2"
MULTI_HEAD_LIFETIME_COUNTER_NBYTES = 12
MULTI_HEAD_LIFETIME_COUNTER_DELTA_NBYTES = 8

_INT32_MAX = 2**31 - 1
_FLOAT32_HALF_MIN_SUBNORMAL_DENOMINATOR = 1 << 150
_CONFIG_FIELDS = frozenset(
    {
        "type",
        "state_schema",
        "n_heads",
        "hidden_sizes",
        "optimizer",
        "bounder",
        "normalizer",
        "head_optimizer",
        "sparsity",
        "leaky_relu_slope",
        "use_layer_norm",
        "gamma",
        "lamda",
        "per_head_gamma_lamda",
        "trace_mode",
        "utility_decay",
    }
)

_ACTUAL_INT_TYPES: tuple[type, ...] = (int, *(np.dtype(code).type for code in "bBhHiIlLqQpP"))


def _validated_nonnegative_float32_scalar(
    name: str,
    value: object,
    *,
    upper: float | None = None,
    upper_inclusive: bool = True,
) -> float:
    """Validate a nonnegative float32 sink without erasing a nonzero."""
    stored, numerator, denominator = validated_float32_scalar_with_ratio(
        name,
        value,
        lower=0.0,
        upper=upper,
        upper_inclusive=upper_inclusive,
    )
    if (
        numerator != 0
        and numerator * _FLOAT32_HALF_MIN_SUBNORMAL_DENOMINATOR <= denominator
    ):
        raise ValueError(f"{name} must remain nonzero once narrowed to float32")
    return stored


def _require_int(
    name: str,
    value: object,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if type(value) not in _ACTUAL_INT_TYPES:
        raise ValueError(f"{name} must be an integer")
    number = operator.index(cast(SupportsIndex, value))
    if minimum is not None and number < minimum:
        if minimum == 1:
            raise ValueError(f"{name} must be positive, got {number}")
        if minimum == 0:
            raise ValueError(f"{name} must be non-negative, got {number}")
        raise ValueError(f"{name} must be >= {minimum}, got {number}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {number}")
    return number


def _require_int32_product(name: str, left: int, right: int) -> int:
    """Return a derived allocation count or reject it before array construction."""
    if left > _INT32_MAX // right:
        raise ValueError(f"derived {name} must be at most {_INT32_MAX}")
    return left * right


_PROBE_SIZES = (1, 2, 3)


def _state_leaf_scalars(state: object, *, name: str) -> int:
    """Count the persistent four-byte scalars in one built optimizer state."""
    total = 0
    for leaf in jax.tree.leaves(state):
        if not isinstance(leaf, Array):
            continue
        if int(leaf.dtype.itemsize) != 4:
            raise ValueError(
                f"{name} state leaf has {leaf.dtype.itemsize}-byte elements, "
                "so its scalar count is not defined"
            )
        total += int(leaf.size)
    return total


def _affine_state_scalars(
    build: Callable[[int], object],
    *,
    name: str,
) -> tuple[int, int]:
    """Split a state builder's persistent size into per-element and fixed parts.

    The builder is probed at three widths so a state that is not affine in the
    parameter width fails closed instead of being extrapolated from a guess.
    Every shape-generic optimizer and every feature normalizer in this tree
    builds an affine state, so this is exact by construction rather than by a
    maintained table.
    """
    probes = [_state_leaf_scalars(build(size), name=name) for size in _PROBE_SIZES]
    first, second, third = probes
    per_element = second - first
    fixed = 2 * first - second
    if per_element < 0 or fixed < 0 or per_element * 3 + fixed != third:
        raise ValueError(
            f"{name} persistent state is not affine in the parameter width "
            f"(probes {probes} at widths {_PROBE_SIZES})"
        )
    return per_element, fixed


def _optimizer_state_scalars(optimizer: "AnyOptimizer | None", size: int) -> int:
    """Exact persistent scalars in one optimizer state for ``size`` elements.

    The count comes from the state ``init_for_shape`` actually builds, probed
    at three widths, so LMS, IDBD, Autostep, Adam, AdamO and RMSprop are all
    counted from their real fields rather than from a per-class table. A
    subclass that only changes scalars keeps its parent count, and an object
    with no shape-generic state fails closed instead of being charged a
    guessed size.
    """
    if optimizer is None:
        return 1
    init_for_shape = getattr(type(optimizer), "init_for_shape", None)
    if init_for_shape is None or init_for_shape is Optimizer.init_for_shape:
        raise ValueError(
            f"optimizer {type(optimizer).__name__} has no shape-generic state, "
            "so this module cannot count its persistent bytes"
        )
    if type(optimizer) is LMS:
        # LMS.init_for_shape returns LMSState(step_size): one scalar, no
        # width term. This is the default optimizer on every hot path, so it
        # is answered without probing.
        return 1
    per_element, fixed = _affine_state_scalars(
        lambda width: optimizer.init_for_shape((width,)),
        name=f"optimizer {type(optimizer).__name__}",
    )
    return per_element * size + fixed


def _normalizer_state_scalars(
    normalizer: Normalizer[Any] | None, feature_dim: int
) -> int:
    """Exact persistent scalars in one feature normalizer state.

    As for optimizers, the count comes from the state ``init`` actually
    builds, probed at three widths, so EMA, Welford, streaming-batch and any
    compatible estimator are counted from their real fields. An object with no
    estimator state fails closed instead of being charged a guessed size.
    """
    if normalizer is None:
        return 0
    init = getattr(type(normalizer), "init", None)
    if init is None or init is Normalizer.init:
        raise ValueError(
            f"normalizer {type(normalizer).__name__} has no estimator state, "
            "so this module cannot count its persistent bytes"
        )
    per_element, fixed = _affine_state_scalars(
        lambda width: normalizer.init(width),
        name=f"normalizer {type(normalizer).__name__}",
    )
    return per_element * feature_dim + fixed


def _direct_state_scalars(
    n_heads: int,
    hidden_sizes: tuple[int, ...],
    feature_dim: int,
    *,
    optimizer: "AnyOptimizer | None" = None,
    head_optimizer: "AnyOptimizer | None" = None,
    normalizer: Normalizer[Any] | None = None,
) -> int:
    """Exact persistent scalars ``init`` allocates for one configuration.

    Params and traces are one copy each (2x). Each (weight, bias) pair also
    owns one optimizer state sized by the configured trunk or head optimizer,
    and a configured normalizer adds its own feature-width state. The +3
    covers step_count plus the two step_words.
    """
    layer_sizes = (feature_dim, *hidden_sizes)
    trunk_parameter_count = sum(
        fan_out * (fan_in + 1)
        for fan_in, fan_out in zip(layer_sizes, layer_sizes[1:], strict=False)
    )
    final_width = hidden_sizes[-1] if hidden_sizes else feature_dim
    head_parameter_count = n_heads * (final_width + 1)
    head_opt = head_optimizer if head_optimizer is not None else optimizer
    optimizer_scalars = 0
    for fan_in, fan_out in zip(layer_sizes, layer_sizes[1:], strict=False):
        optimizer_scalars += _optimizer_state_scalars(optimizer, fan_out * fan_in)
        optimizer_scalars += _optimizer_state_scalars(optimizer, fan_out)
    # Every head holds the same (weight, bias) pair, so its optimizer state is
    # counted once and multiplied. Counting per head would make the preflight
    # linear in ``n_heads``, and the bound has to be answerable for head counts
    # that are themselves near the int32 limit.
    per_head_optimizer_scalars = _optimizer_state_scalars(
        head_opt, final_width
    ) + _optimizer_state_scalars(head_opt, 1)
    optimizer_scalars += n_heads * per_head_optimizer_scalars
    return (
        2 * (trunk_parameter_count + head_parameter_count)
        + sum(hidden_sizes)
        + optimizer_scalars
        + _normalizer_state_scalars(normalizer, feature_dim)
        + 3
    )


def _validate_direct_state_resources(
    n_heads: int,
    hidden_sizes: tuple[int, ...],
    feature_dim: int,
    *,
    optimizer: "AnyOptimizer | None" = None,
    head_optimizer: "AnyOptimizer | None" = None,
    normalizer: Normalizer[Any] | None = None,
) -> None:
    """Preflight aggregate arrays allocated directly by ``init``.

    The count must match the state ``init`` actually builds, including the
    configured optimizer and normalizer. Charging one scalar per optimizer
    state is only true for LMS, so Autostep, IDBD, Adam, RMSprop and a
    normalizer previously admitted configurations whose true bytes exceed the
    signed-int32 bound.
    """
    layer_sizes = (feature_dim, *hidden_sizes)
    trunk_parameter_count = sum(
        fan_out * (fan_in + 1)
        for fan_in, fan_out in zip(layer_sizes, layer_sizes[1:], strict=False)
    )
    final_width = hidden_sizes[-1] if hidden_sizes else feature_dim
    head_parameter_count = n_heads * (final_width + 1)
    parameter_count = trunk_parameter_count + head_parameter_count
    direct_state_scalars = _direct_state_scalars(
        n_heads,
        hidden_sizes,
        feature_dim,
        optimizer=optimizer,
        head_optimizer=head_optimizer,
        normalizer=normalizer,
    )
    for name, value in (
        ("parameter_count", parameter_count),
        ("direct_state_scalars", direct_state_scalars),
        ("direct_state_bytes", 4 * direct_state_scalars),
    ):
        if not 1 <= value <= _INT32_MAX:
            raise ValueError(f"derived {name} must be at most {_INT32_MAX}")


def _direct_state_bytes(
    n_heads: int,
    hidden_sizes: tuple[int, ...],
    feature_dim: int,
    *,
    optimizer: "AnyOptimizer | None" = None,
    head_optimizer: "AnyOptimizer | None" = None,
    normalizer: Normalizer[Any] | None = None,
) -> int:
    """Named persist already preflighted by ``_validate_direct_state_resources``."""
    return 4 * _direct_state_scalars(
        n_heads,
        hidden_sizes,
        feature_dim,
        optimizer=optimizer,
        head_optimizer=head_optimizer,
        normalizer=normalizer,
    )


def _multi_head_update_result_extras_bytes(n_heads: int) -> int:
    """Returned ``MultiHeadMLPUpdateResult`` extras excluding persist.

    Nested ``state`` is persist and is already counted in the simultaneous
    persist copies. These extras are the published prediction, error, metric,
    clock-word, and diagnostic leaves.
    """
    return 20 * n_heads + 25


def _multi_head_update_working_set_bytes(
    n_heads: int,
    hidden_sizes: tuple[int, ...],
    feature_dim: int,
    *,
    optimizer: "AnyOptimizer | None" = None,
    head_optimizer: "AnyOptimizer | None" = None,
    normalizer: Normalizer[Any] | None = None,
) -> int:
    """Source persist, proposed persist, committed persist, and returned extras."""
    return 3 * _direct_state_bytes(
        n_heads,
        hidden_sizes,
        feature_dim,
        optimizer=optimizer,
        head_optimizer=head_optimizer,
        normalizer=normalizer,
    ) + _multi_head_update_result_extras_bytes(n_heads)


def _preflight_multi_head_update_working_set(
    n_heads: int,
    hidden_sizes: tuple[int, ...],
    feature_dim: int,
    *,
    optimizer: "AnyOptimizer | None" = None,
    head_optimizer: "AnyOptimizer | None" = None,
    normalizer: Normalizer[Any] | None = None,
) -> None:
    """Reject an update envelope the host cannot name in signed int32."""
    working_set_bytes = _multi_head_update_working_set_bytes(
        n_heads,
        hidden_sizes,
        feature_dim,
        optimizer=optimizer,
        head_optimizer=head_optimizer,
        normalizer=normalizer,
    )
    if working_set_bytes > _INT32_MAX:
        raise ValueError(
            "multi-head learner update working set byte count must fit signed int32"
        )


def _skip_zero_scale(scale: Array, value: Array) -> Array:
    """Return 0 when ``scale`` is 0 so IEEE ``0 * inf`` does not become NaN."""
    return jnp.where(scale == 0.0, jnp.zeros_like(value), scale * value)


def _finite_layer_norm(values: Array) -> Array:
    """Preserve parameterless layer norm when only its reductions overflow."""
    stopped = jax.lax.stop_gradient(values)
    reduction_overflowed = (
        (~jnp.isfinite(jnp.mean(stopped)) | ~jnp.isfinite(jnp.var(stopped)))
        & jnp.all(jnp.isfinite(stopped))
    )
    safe_values = jnp.where(reduction_overflowed, jnp.zeros_like(values), values)
    mean = jnp.mean(safe_values)
    variance = jnp.var(safe_values)
    direct = (safe_values - mean) / jnp.sqrt(variance + 1e-5)

    def scaled_layer_norm(finite_values: Array) -> Array:
        scale = jnp.max(jnp.abs(jax.lax.stop_gradient(finite_values)))
        _, exponent = jnp.frexp(scale)
        scaled = jnp.ldexp(finite_values, -exponent)
        centered = scaled - jnp.mean(scaled)
        scaled_variance = jnp.mean(centered * centered)
        stopped_scaled = jax.lax.stop_gradient(scaled)
        positive_variance = (jnp.max(stopped_scaled) > jnp.min(stopped_scaled)) & (
            jax.lax.stop_gradient(scaled_variance) > 0.0
        )
        safe_variance = jnp.where(
            positive_variance,
            scaled_variance,
            jnp.ones_like(scaled_variance),
        )
        safe_centered = jnp.where(positive_variance, centered, jnp.zeros_like(centered))
        contrast = safe_centered * jax.lax.rsqrt(safe_variance)
        unscaled_zero = finite_values - jax.lax.stop_gradient(finite_values)
        constant = (unscaled_zero - jnp.mean(unscaled_zero)) * jax.lax.rsqrt(
            jnp.asarray(1e-5, dtype=finite_values.dtype)
        )
        return jnp.where(positive_variance, contrast, constant)

    return cast(
        Array,
        jax.lax.cond(
            reduction_overflowed,
            scaled_layer_norm,
            lambda _: direct,
            values,
        ),
    )


def _extract_mean_step_size(
    opt_state: LMSState | AutostepParamState | IDBDParamState,
) -> Array:
    """Extract mean step-size from an optimizer state.

    Works at JAX trace time since it dispatches on Python-level attributes.
    """
    if hasattr(opt_state, "step_sizes"):
        # AutostepParamState
        return jnp.mean(opt_state.step_sizes)
    if hasattr(opt_state, "log_step_sizes"):
        # IDBDParamState
        return jnp.mean(jnp.exp(opt_state.log_step_sizes))
    if hasattr(opt_state, "step_size"):
        # LMSState
        return opt_state.step_size
    return jnp.array(0.0, dtype=jnp.float32)


# =============================================================================
# Types
# =============================================================================


@chex.dataclass(frozen=True)
class MultiHeadMLPState:
    """State for a multi-head MLP learner.

    The trunk (shared hidden layers) and heads (per-task output layers)
    maintain separate parameters, optimizer states, and eligibility traces.

    Trunk optimizer states and traces use an interleaved layout
    ``(w0, b0, w1, b1, ...)`` matching the ``MLPLearner`` convention.
    Head optimizer states and traces use a nested layout
    ``((w_opt, b_opt), ...)`` indexed by head.

    Attributes:
        trunk_params: Shared hidden layer parameters
        head_params: Per-head output layer parameters.
            ``weights[i]`` / ``biases[i]`` = head *i*.
        trunk_optimizer_states: Interleaved ``(w0, b0, w1, b1, ...)``
            optimizer states for trunk layers
        head_optimizer_states: Per-head ``((w_opt, b_opt), ...)``
        trunk_traces: Interleaved ``(w0, b0, w1, b1, ...)``
            eligibility traces for trunk layers
        head_traces: Per-head ``((w_trace, b_trace), ...)``
        hidden_unit_utilities: EMA utility diagnostics for each hidden layer,
            shape ``(hidden_sizes[layer],)``. Empty for linear models.
        normalizer_state: Optional online feature normalizer state
        step_count: Saturating int32 compatibility telemetry.
        step_words: Exact big-endian ``[high, low]`` uint32 lifetime identity.
        birth_timestamp: Host-only lifecycle metadata. This legacy Python
            float is not part of the persistent JAX learning-state bit
            contract because JIT coerces dynamic scalar leaves.
        uptime_s: Host-only timing metadata with the same limitation.
    """

    trunk_params: MLPParams
    head_params: MLPParams
    trunk_optimizer_states: tuple[
        LMSState | AutostepState | AutostepParamState | IDBDParamState, ...
    ]
    head_optimizer_states: tuple[Any, ...]  # tuple of (w_opt, b_opt) tuples
    trunk_traces: tuple[Array, ...]
    head_traces: tuple[Any, ...]  # tuple of (w_trace, b_trace) tuples
    hidden_unit_utilities: tuple[Array, ...] = ()
    normalizer_state: AnyNormalizerState | None = None
    step_count: Array = None  # type: ignore[assignment]
    step_words: UInt[Array, " 2"] = None  # type: ignore[assignment]
    birth_timestamp: float = 0.0
    uptime_s: float = 0.0


@chex.dataclass(frozen=True)
class _MultiHeadCounterStatus:
    """Preflight facts for one atomic learner/normalizer transaction."""

    proposed_step_words: UInt[Array, " 2"]
    lifetime_counter_valid: Bool[Array, ""]
    lifetime_capacity_available: Bool[Array, ""]
    normalizer_counter_aligned: Bool[Array, ""]
    normalizer_estimator_capacity_available: Bool[Array, ""]
    update_available: Bool[Array, ""]


@chex.dataclass(frozen=True)
class MultiHeadMLPUpdateResult:
    """Result of a multi-head MLP learner update step.

    Attributes:
        state: Updated multi-head MLP learner state
        predictions: Predictions from all heads, shape ``(n_heads,)``
        errors: Prediction errors, shape ``(n_heads,)``. NaN for inactive heads.
        per_head_metrics: Per-head metrics, shape ``(n_heads, 3)``.
            Columns: ``[squared_error, raw_error, mean_step_size]``.
            NaN for inactive heads.
        trunk_bounding_metric: Scalar trunk bounding metric
        lifetime_counter_valid: Whether the outer and nested counter state was
            structurally valid before this transaction.
        lifetime_capacity_available: Whether all exact word clocks had room.
        normalizer_counter_aligned: Whether the configured normalizer clock
            matched the learner clock.
        normalizer_estimator_capacity_available: Whether the configured
            estimator could honestly accept another sample.
        update_applied: Whether the complete learner transaction committed.
            In addition to the counter/normalizer preflight, source state,
            inputs, and the staged candidate must be finite. NaN targets are
            the sole allowed non-finite input and continue to mean an inactive
            head.
    """

    state: MultiHeadMLPState
    predictions: Float[Array, " n_heads"]
    errors: Float[Array, " n_heads"]
    per_head_metrics: Float[Array, "n_heads 3"]
    trunk_bounding_metric: Float[Array, ""]
    pre_step_words: UInt[Array, " 2"]
    post_step_words: UInt[Array, " 2"]
    lifetime_counter_valid: Bool[Array, ""]
    lifetime_capacity_available: Bool[Array, ""]
    normalizer_counter_aligned: Bool[Array, ""]
    normalizer_estimator_capacity_available: Bool[Array, ""]
    update_applied: Bool[Array, ""]


@chex.dataclass(frozen=True)
class MultiHeadLearningResult:
    """Result from multi-head learning loop.

    Attributes:
        state: Final multi-head MLP learner state
        per_head_metrics: Per-head metrics over time,
            shape ``(num_steps, n_heads, 3)``
        updates_applied: Per-event transaction verdicts. A false entry means
            the scan carried the preceding persistent state unchanged.
    """

    state: MultiHeadMLPState
    per_head_metrics: Float[Array, "num_steps n_heads 3"]
    updates_applied: Bool[Array, " num_steps"]


@chex.dataclass(frozen=True)
class BatchedMultiHeadResult:
    """Result from batched multi-head learning loop.

    Attributes:
        states: Batched multi-head MLP learner states
        per_head_metrics: Per-head metrics,
            shape ``(n_seeds, num_steps, n_heads, 3)``
        updates_applied: Per-seed, per-event transaction verdicts.
    """

    states: MultiHeadMLPState
    per_head_metrics: Float[Array, "n_seeds num_steps n_heads 3"]
    updates_applied: Bool[Array, "n_seeds num_steps"]


# =============================================================================
# Type alias (mirrors learners.py)
# =============================================================================

AnyOptimizer = (
    Optimizer[LMSState]
    | Optimizer[IDBDState]
    | Optimizer[AutostepState]
    | Optimizer[ObGDState]
    | Optimizer[AutostepParamState]
    | Optimizer[IDBDParamState]
)


# =============================================================================
# MultiHeadMLPLearner
# =============================================================================


class MultiHeadMLPLearner:
    """Multi-head MLP with shared trunk and independent prediction heads.

    Architecture:
    ``Input -> [Dense(H) -> LayerNorm -> LeakyReLU] x N -> {Head_i: Dense(1)} x n_heads``

    All hidden layers are shared (the *trunk*). Each head is an independent
    linear projection from the last hidden representation to a scalar.

    The ``update`` method uses VJP with accumulated cotangents so that
    only one backward pass through the trunk is needed regardless of the
    number of active heads.

    **Trunk trace constraint**: When ``hidden_sizes`` is non-empty (MLP mode),
    trunk ``gamma * lamda`` must be 0. The VJP backward pass folds per-head
    errors into the trunk cotangent *before* trace accumulation, so traces
    accumulate error-weighted gradients. For ``gamma * lamda = 0`` this is
    correct (traces reset each step). For ``gamma * lamda > 0`` it would
    produce biased trace updates that violate forward-view equivalence
    (Sutton & Barto Ch. 12). Use ``HordeLearner`` for per-head trace decay
    — it sets trunk ``gamma=0, lamda=0`` and applies per-head
    ``gamma * lambda`` only to the head layers. For linear baselines
    (``hidden_sizes=()``), there is no trunk, so any ``gamma * lamda`` is fine.

    Attributes:
        n_heads: Number of prediction heads
        hidden_sizes: Tuple of hidden layer sizes. Pass ``()`` for a multi-head
            linear model (heads project directly from input features).
        optimizer: Optimizer for per-weight step-size adaptation
        bounder: Optional update bounder (e.g. ObGDBounding)
        normalizer: Optional feature normalizer
        use_layer_norm: Whether to apply parameterless layer normalization
        gamma: Discount factor for trace decay
        lamda: Eligibility trace decay parameter
        sparsity: Fraction of weights zeroed out per output neuron
        leaky_relu_slope: Negative slope for LeakyReLU activation

    Single-Step (Daemon) Usage
    --------------------------
    Both ``predict()`` and ``update()`` work with single unbatched
    observations (1D arrays). This is the intended usage for daemon-style
    deployments where one observation arrives at a time.

    Both methods are JIT-compiled automatically. The first call triggers
    JAX's tracing; subsequent calls use the cached compilation. For
    low-latency startup, run a warmup call so the first real event is fast:

    ```python
    # At daemon startup, after learner.init():
    dummy_obs = jnp.zeros(feature_dim)
    dummy_targets = jnp.full(n_heads, jnp.nan)
    learner.predict(state, dummy_obs).block_until_ready()     # Warmup trace
    learner.update(state, dummy_obs, dummy_targets)            # Warmup trace
    # First real event will now be fast
    ```

    NaN target masking works per-step: pass ``jnp.nan`` for any head
    that should not update. Inactive heads preserve their params,
    traces, and optimizer states.
    """

    def __init__(
        self,
        n_heads: int,
        hidden_sizes: tuple[int, ...] = (128, 128),
        optimizer: AnyOptimizer | None = None,
        step_size: float = 1.0,
        bounder: Bounder | None = None,
        gamma: float = 0.0,
        lamda: float = 0.0,
        normalizer: Normalizer[Any] | None = None,
        sparsity: float = 0.9,
        leaky_relu_slope: float = 0.01,
        use_layer_norm: bool = True,
        head_optimizer: AnyOptimizer | None = None,
        per_head_gamma_lamda: tuple[float, ...] | None = None,
        trace_mode: TraceMode = TraceMode.ACCUMULATING,
        utility_decay: float = 0.99,
    ):
        """Initialize the multi-head MLP learner.

        Args:
            n_heads: Number of prediction heads
            hidden_sizes: Tuple of hidden layer sizes (default: two layers of 128)
            optimizer: Optimizer for weight updates. Defaults to LMS(step_size).
                Must support ``init_for_shape`` and ``update_from_gradient``.
            step_size: Base learning rate (used only when optimizer is None)
            bounder: Optional update bounder (e.g. ObGDBounding)
            gamma: Discount factor for trace decay (default: 0.0 for supervised)
            lamda: Eligibility trace decay parameter (default: 0.0)
            normalizer: Optional feature normalizer
            sparsity: Fraction of weights zeroed out per neuron (default: 0.9)
            leaky_relu_slope: Negative slope for LeakyReLU (default: 0.01)
            use_layer_norm: Whether to apply parameterless layer normalization
                (default: True)
            head_optimizer: Optional separate optimizer for the output heads.
                When None (default), all layers use ``optimizer``. When set,
                trunk (hidden) layers use ``optimizer`` while each head uses
                ``head_optimizer``. This enables hybrid configurations like
                stable LMS for the trunk with adaptive Autostep for the heads.
            per_head_gamma_lamda: Optional per-head trace decay factors.
                When set, each head uses its own ``gamma * lambda`` product
                for trace decay instead of the global ``gamma * lamda``.
                Length must equal ``n_heads``. Used by ``HordeLearner``
                to assign per-demon discount/trace parameters.
            trace_mode: Eligibility trace mode. ``ACCUMULATING`` (default)
                uses standard ``e_t = gl * e_{t-1} + grad``.
                ``REPLACING`` sets the trace to the gradient where the
                gradient is nonzero, decaying the old trace elsewhere.
            utility_decay: EMA decay for hidden-unit utility diagnostics.
        """
        n_heads = _require_int("n_heads", n_heads, minimum=1, maximum=_INT32_MAX)
        if type(hidden_sizes) is not tuple:
            raise ValueError(
                f"hidden_sizes must be an actual tuple, got {type(hidden_sizes).__name__}"
            )
        hidden_sizes = tuple(
            _require_int(f"hidden_sizes[{i}]", v, minimum=1, maximum=_INT32_MAX)
            for i, v in enumerate(hidden_sizes)
        )
        for layer_index, (fan_in, fan_out) in enumerate(
            zip(hidden_sizes, hidden_sizes[1:], strict=False)
        ):
            _require_int32_product(
                f"hidden_layer[{layer_index}]_scalars",
                fan_in,
                fan_out,
            )
        _require_int32_product("per_head_metrics_scalars", n_heads, 3)
        if hidden_sizes:
            _require_int32_product("head_weight_scalars", n_heads, hidden_sizes[-1])
        if per_head_gamma_lamda is not None and type(per_head_gamma_lamda) is not tuple:
            raise ValueError(
                "per_head_gamma_lamda must be an actual tuple when constructed directly"
            )
        sparsity = _validated_nonnegative_float32_scalar(
            "sparsity", sparsity, upper=1.0
        )
        leaky_relu_slope = _validated_nonnegative_float32_scalar(
            "leaky_relu_slope", leaky_relu_slope
        )
        gamma = _validated_nonnegative_float32_scalar("gamma", gamma, upper=1.0)
        lamda = _validated_nonnegative_float32_scalar("lamda", lamda, upper=1.0)
        if type(use_layer_norm) is not bool:
            raise ValueError("use_layer_norm must be an exact bool")
        if type(trace_mode) is not TraceMode:
            raise ValueError("trace_mode must be a TraceMode")
        utility_decay = _validated_nonnegative_float32_scalar(
            "utility_decay",
            utility_decay,
            upper=1.0,
            upper_inclusive=False,
        )

        self._n_heads = n_heads
        self._hidden_sizes = hidden_sizes
        self._optimizer: AnyOptimizer = (
            optimizer if optimizer is not None else LMS(step_size=step_size)
        )
        self._head_optimizer: AnyOptimizer | None = head_optimizer
        if self._optimizer.supported_for_mlp() is not True:
            raise ValueError(
                f"optimizer {type(self._optimizer).__name__} does not support the MLP "
                "shape-generic update API"
            )
        if (
            self._head_optimizer is not None
            and self._head_optimizer.supported_for_mlp() is not True
        ):
            raise ValueError(
                f"head_optimizer {type(self._head_optimizer).__name__} does not support the MLP "
                "shape-generic update API"
            )
        self._bounder = bounder
        self._gamma = gamma
        self._lamda = lamda
        self._normalizer = normalizer
        self._sparsity = sparsity
        self._leaky_relu_slope = leaky_relu_slope
        self._use_layer_norm = use_layer_norm
        self._per_head_gl: tuple[float, ...] | None = per_head_gamma_lamda
        self._trace_mode = trace_mode
        self._utility_decay = utility_decay

        # Bound the state this learner owns before any allocation. The check
        # runs after the capability gates above so an unsupported optimizer
        # keeps its own diagnostic, and it is sized from the resolved
        # optimizers rather than the raw arguments.
        _validate_direct_state_resources(
            n_heads,
            hidden_sizes,
            feature_dim=1,
            optimizer=self._optimizer,
            head_optimizer=self._head_optimizer,
            normalizer=self._normalizer,
        )
        _preflight_multi_head_update_working_set(
            n_heads,
            hidden_sizes,
            feature_dim=1,
            optimizer=self._optimizer,
            head_optimizer=self._head_optimizer,
            normalizer=self._normalizer,
        )

        # Validate trunk trace constraint: gamma*lamda > 0 is only safe
        # when there is no trunk (linear baseline). With a trunk, the VJP
        # cotangent folds error into gradients before trace accumulation,
        # producing biased traces when gamma*lamda > 0.
        if gamma * lamda > 0 and len(hidden_sizes) > 0:
            msg = (
                f"Trunk gamma*lamda must be 0 when hidden_sizes is non-empty "
                f"(got gamma={gamma}, lamda={lamda}, hidden_sizes={hidden_sizes}). "
                f"The VJP backward pass bakes error into trunk gradients before "
                f"trace accumulation, which is only correct when traces reset "
                f"each step (gamma*lamda=0). Use HordeLearner for per-head "
                f"trace decay with a shared trunk."
            )
            raise ValueError(msg)
        if gamma != 0.0 and lamda != 0.0:
            _validated_nonnegative_float32_scalar(
                "gamma * lamda",
                gamma * lamda,
                upper=1.0,
            )
        if per_head_gamma_lamda is not None:
            if len(per_head_gamma_lamda) != self._n_heads:
                raise ValueError(
                    f"per_head_gamma_lamda must have length n_heads ({self._n_heads}), "
                    f"got {len(per_head_gamma_lamda)}"
                )
            self._per_head_gl = tuple(
                _validated_nonnegative_float32_scalar(
                    f"per_head_gamma_lamda[{head_index}]",
                    gl,
                    upper=1.0,
                )
                for head_index, gl in enumerate(per_head_gamma_lamda)
            )

    @property
    def n_heads(self) -> int:
        """Number of prediction heads."""
        return self._n_heads

    @property
    def hidden_sizes(self) -> tuple[int, ...]:
        """Canonical hidden-layer widths."""
        return self._hidden_sizes

    @property
    def normalizer(self) -> Normalizer[Any] | None:
        """The feature normalizer, or None if normalization is disabled."""
        return self._normalizer

    @property
    def optimizer(self) -> AnyOptimizer:
        """The per-parameter trunk optimizer."""
        return self._optimizer

    @property
    def head_optimizer(self) -> AnyOptimizer | None:
        """The separate head optimizer, or None when heads share the trunk's."""
        return self._head_optimizer

    def to_config(self) -> dict[str, Any]:
        """Serialize learner configuration to dict.

        Returns:
            Dict with all constructor arguments needed to recreate
            the learner via ``from_config()``.
        """
        config: dict[str, Any] = {
            "type": "MultiHeadMLPLearner",
            "state_schema": MULTI_HEAD_MLP_STATE_SCHEMA,
            "n_heads": self._n_heads,
            "hidden_sizes": list(self._hidden_sizes),
            "optimizer": self._optimizer.to_config(),
            "bounder": self._bounder.to_config() if self._bounder is not None else None,
            "normalizer": (
                self._normalizer.to_config() if self._normalizer is not None else None
            ),
            "head_optimizer": (
                self._head_optimizer.to_config()
                if self._head_optimizer is not None
                else None
            ),
            "sparsity": self._sparsity,
            "leaky_relu_slope": self._leaky_relu_slope,
            "use_layer_norm": self._use_layer_norm,
            "gamma": self._gamma,
            "lamda": self._lamda,
            "per_head_gamma_lamda": (
                list(self._per_head_gl) if self._per_head_gl is not None else None
            ),
            "trace_mode": self._trace_mode.value,
            "utility_decay": self._utility_decay,
        }
        return config

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "MultiHeadMLPLearner":
        """Reconstruct learner from a config dict.

        Args:
            config: Dict as produced by ``to_config()``

        Returns:
            Reconstructed MultiHeadMLPLearner instance
        """
        from alberta_framework.core.normalizers import normalizer_from_config
        from alberta_framework.core.optimizers import (
            bounder_from_config,
            optimizer_from_config,
        )

        if type(config) is not dict:
            raise ValueError("MultiHeadMLPLearner config must be an actual dict")
        if not all(type(key) is str for key in config) or set(config) != _CONFIG_FIELDS:
            raise ValueError("MultiHeadMLPLearner config fields do not match the schema")
        if type(config["type"]) is not str or config["type"] != "MultiHeadMLPLearner":
            raise ValueError("unexpected MultiHeadMLPLearner config type")
        if (
            type(config["state_schema"]) is not str
            or config["state_schema"] != MULTI_HEAD_MLP_STATE_SCHEMA
        ):
            raise ValueError("unsupported MultiHeadMLP state schema")
        if type(config["hidden_sizes"]) is not list:
            raise ValueError("hidden_sizes must be a list")
        if (
            config["per_head_gamma_lamda"] is not None
            and type(config["per_head_gamma_lamda"]) is not list
        ):
            raise ValueError("per_head_gamma_lamda must be a list")
        config = config.copy()
        config.pop("type")
        config.pop("state_schema")

        optimizer = optimizer_from_config(config.pop("optimizer"))
        bounder_cfg = config.pop("bounder", None)
        bounder = bounder_from_config(bounder_cfg) if bounder_cfg is not None else None
        normalizer_cfg = config.pop("normalizer", None)
        normalizer = (
            normalizer_from_config(normalizer_cfg) if normalizer_cfg is not None else None
        )
        head_opt_cfg = config.pop("head_optimizer", None)
        head_optimizer = (
            optimizer_from_config(head_opt_cfg) if head_opt_cfg is not None else None
        )

        per_head_gl = config.pop("per_head_gamma_lamda")
        if per_head_gl is not None:
            per_head_gl = tuple(per_head_gl)

        trace_mode_str = config.pop("trace_mode")
        if type(trace_mode_str) is not str:
            raise ValueError("trace_mode must be a string")
        trace_mode = TraceMode(trace_mode_str)

        raw_hidden = config.pop("hidden_sizes")

        return cls(
            n_heads=config.pop("n_heads"),
            hidden_sizes=tuple(raw_hidden),
            optimizer=optimizer,
            bounder=bounder,
            normalizer=normalizer,
            head_optimizer=head_optimizer,
            per_head_gamma_lamda=per_head_gl,
            trace_mode=trace_mode,
            **config,
        )

    def init(self, feature_dim: int, key: Array) -> MultiHeadMLPState:
        """Initialize multi-head MLP learner state with sparse weights.

        Args:
            feature_dim: Dimension of the input feature vector
            key: JAX random key for weight initialization

        Returns:
            Initial state with sparse trunk weights, zero biases, and
            per-head output layers
        """
        feature_dim = _require_int(
            "feature_dim", feature_dim, minimum=1, maximum=_INT32_MAX
        )
        if self._hidden_sizes:
            _require_int32_product(
                "input_layer_scalars", feature_dim, self._hidden_sizes[0]
            )
        else:
            _require_int32_product("linear_head_weight_scalars", self._n_heads, feature_dim)
        _validate_direct_state_resources(
            self._n_heads,
            self._hidden_sizes,
            feature_dim,
            optimizer=self._optimizer,
            head_optimizer=self._head_optimizer,
            normalizer=self._normalizer,
        )
        _preflight_multi_head_update_working_set(
            self._n_heads,
            self._hidden_sizes,
            feature_dim,
            optimizer=self._optimizer,
            head_optimizer=self._head_optimizer,
            normalizer=self._normalizer,
        )
        # Trunk: [feature_dim, *hidden_sizes] — all hidden layers
        trunk_layer_sizes = [feature_dim, *self._hidden_sizes]

        trunk_weights: list[Array] = []
        trunk_biases: list[Array] = []
        trunk_traces: list[Array] = []
        trunk_opt_states: list[LMSState | AutostepParamState] = []

        for i in range(len(trunk_layer_sizes) - 1):
            fan_out = trunk_layer_sizes[i + 1]
            fan_in = trunk_layer_sizes[i]
            key, subkey = jax.random.split(key)
            w = sparse_init(subkey, (fan_out, fan_in), sparsity=self._sparsity)
            b = jnp.zeros(fan_out, dtype=jnp.float32)
            trunk_weights.append(w)
            trunk_biases.append(b)
            # Interleaved traces and optimizer states: w0, b0, w1, b1, ...
            trunk_traces.append(jnp.zeros_like(w))
            trunk_traces.append(jnp.zeros_like(b))
            trunk_opt_states.append(self._optimizer.init_for_shape(w.shape))
            trunk_opt_states.append(self._optimizer.init_for_shape(b.shape))

        trunk_params = MLPParams(
            weights=tuple(trunk_weights),
            biases=tuple(trunk_biases),
        )

        # Heads: n_heads output layers, each (1, h_last)
        # h_last = last hidden dim, or feature_dim when no trunk layers
        h_last = self._hidden_sizes[-1] if self._hidden_sizes else feature_dim
        head_weights: list[Array] = []
        head_biases: list[Array] = []
        head_traces_list: list[tuple[Array, Array]] = []
        head_opt_states_list: list[tuple[Any, ...]] = []

        head_opt = self._head_optimizer if self._head_optimizer is not None else self._optimizer
        for _ in range(self._n_heads):
            key, subkey = jax.random.split(key)
            w = sparse_init(subkey, (1, h_last), sparsity=self._sparsity)
            b = jnp.zeros(1, dtype=jnp.float32)
            head_weights.append(w)
            head_biases.append(b)
            head_traces_list.append((jnp.zeros_like(w), jnp.zeros_like(b)))
            head_opt_states_list.append((
                head_opt.init_for_shape(w.shape),
                head_opt.init_for_shape(b.shape),
            ))

        head_params = MLPParams(
            weights=tuple(head_weights),
            biases=tuple(head_biases),
        )

        normalizer_state = None
        if self._normalizer is not None:
            normalizer_state = self._normalizer.init(feature_dim)

        return MultiHeadMLPState(
            trunk_params=trunk_params,
            head_params=head_params,
            trunk_optimizer_states=tuple(trunk_opt_states),
            head_optimizer_states=tuple(head_opt_states_list),
            trunk_traces=tuple(trunk_traces),
            head_traces=tuple(head_traces_list),
            hidden_unit_utilities=tuple(
                jnp.zeros(hidden_size, dtype=jnp.float32)
                for hidden_size in self._hidden_sizes
            ),
            normalizer_state=normalizer_state,
            step_count=jnp.array(0, dtype=jnp.int32),
            step_words=jnp.zeros((2,), dtype=jnp.uint32),
            birth_timestamp=time.time(),
            uptime_s=0.0,
        )

    @staticmethod
    def _trunk_forward(
        weights: tuple[Array, ...],
        biases: tuple[Array, ...],
        observation: Array,
        leaky_relu_slope: float,
        use_layer_norm: bool = True,
    ) -> Array:
        """Pure forward pass through trunk (hidden layers only).

        Args:
            weights: Tuple of weight matrices for hidden layers
            biases: Tuple of bias vectors for hidden layers
            observation: Input feature vector
            leaky_relu_slope: Negative slope for LeakyReLU
            use_layer_norm: Whether to apply parameterless layer normalization

        Returns:
            Hidden representation of shape ``(H_last,)``
        """
        hidden, _ = MultiHeadMLPLearner._trunk_forward_with_activations(
            weights,
            biases,
            observation,
            leaky_relu_slope,
            use_layer_norm,
        )
        return hidden

    @staticmethod
    def _trunk_forward_with_activations(
        weights: tuple[Array, ...],
        biases: tuple[Array, ...],
        observation: Array,
        leaky_relu_slope: float,
        use_layer_norm: bool = True,
    ) -> tuple[Array, tuple[Array, ...]]:
        """Forward trunk and return each hidden layer activation."""
        if len(weights) == 0:
            return observation, ()

        activations: list[Array] = []
        x = observation
        for i in range(len(weights)):
            x = weights[i] @ x + biases[i]
            if use_layer_norm:
                x = _finite_layer_norm(x)
            x = jnp.where(x >= 0, x, leaky_relu_slope * x)
            activations.append(x)
        return x, tuple(activations)

    @staticmethod
    def _head_forward(head_w: Array, head_b: Array, hidden: Array) -> Array:
        """Forward a single head: ``squeeze(head_w @ hidden + head_b)``.

        Args:
            head_w: Head weight matrix, shape ``(1, H_last)``
            head_b: Head bias vector, shape ``(1,)``
            hidden: Trunk hidden representation, shape ``(H_last,)``

        Returns:
            Scalar prediction
        """
        return jnp.squeeze(head_w @ hidden + head_b)

    def _counter_status(
        self,
        state: MultiHeadMLPState,
    ) -> _MultiHeadCounterStatus:
        """Validate the outer clock and optional normalizer clock alignment."""

        proposed_words, outer_capacity = _checked_lifetime_words_increment(
            state.step_words
        )
        outer_valid = _lifetime_counter_valid(
            state.step_words,
            state.step_count,
        )
        aligned = jnp.asarray(True, dtype=jnp.bool_)
        nested_valid = jnp.asarray(True, dtype=jnp.bool_)
        nested_lifetime_capacity = jnp.asarray(True, dtype=jnp.bool_)
        nested_estimator_capacity = jnp.asarray(True, dtype=jnp.bool_)
        if self._normalizer is None:
            if state.normalizer_state is not None:
                raise ValueError(
                    "state has normalizer_state but learner has no normalizer"
                )
        else:
            if state.normalizer_state is None:
                raise ValueError(
                    "learner has a normalizer but state.normalizer_state is absent"
                )
            nested_status = self._normalizer.counter_status(
                state.normalizer_state
            )
            aligned = jnp.all(
                state.normalizer_state.sample_count_words == state.step_words
            )
            nested_valid = nested_status.counter_valid
            nested_lifetime_capacity = (
                nested_status.lifetime_capacity_available
            )
            nested_estimator_capacity = (
                nested_status.estimator_capacity_available
            )
        counter_valid = outer_valid & nested_valid & aligned
        lifetime_capacity = outer_capacity & nested_lifetime_capacity
        update_available = (
            counter_valid
            & lifetime_capacity
            & nested_estimator_capacity
        )
        return _MultiHeadCounterStatus(
            proposed_step_words=proposed_words,
            lifetime_counter_valid=counter_valid,
            lifetime_capacity_available=lifetime_capacity,
            normalizer_counter_aligned=aligned,
            normalizer_estimator_capacity_available=(
                nested_estimator_capacity
            ),
            update_available=update_available,
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def predict(self, state: MultiHeadMLPState, observation: Array) -> Array:
        """Compute predictions from all heads.

        JIT-compiled automatically. First call triggers tracing; subsequent
        calls with the same learner instance use the cached compilation.

        Args:
            state: Current multi-head MLP learner state
            observation: Input feature vector

        Returns:
            Array of shape ``(n_heads,)`` with one prediction per head
        """
        observation = jnp.asarray(observation, dtype=jnp.float32)
        obs = observation
        if self._normalizer is not None and state.normalizer_state is not None:
            obs = self._normalizer.normalize_only(state.normalizer_state, observation)

        hidden = self._trunk_forward(
            state.trunk_params.weights,
            state.trunk_params.biases,
            obs,
            self._leaky_relu_slope,
            self._use_layer_norm,
        )

        predictions = []
        for i in range(self._n_heads):
            pred = self._head_forward(
                state.head_params.weights[i],
                state.head_params.biases[i],
                hidden,
            )
            predictions.append(pred)

        return jnp.array(predictions)

    @functools.partial(jax.jit, static_argnums=(0,))
    def update(
        self,
        state: MultiHeadMLPState,
        observation: Array,
        targets: Array,
    ) -> MultiHeadMLPUpdateResult:
        """Update multi-head MLP given observation and per-head targets.

        JIT-compiled automatically. Uses VJP with accumulated cotangents
        for a single backward pass through the trunk. Error from each
        active head is folded into the trunk gradient before trace
        accumulation.

        Args:
            state: Current state
            observation: Input feature vector
            targets: Per-head targets, shape ``(n_heads,)``.
                NaN = inactive head.

        Returns:
            MultiHeadMLPUpdateResult with updated state, predictions,
            errors, and per-head metrics

        Raises:
            ValueError: If ``targets`` is not one value per head. A
                broadcastable scalar or length-1 target would silently reuse
                its single value for every head via JAX's clamped static
                indexing, training and reporting a finite (non-NaN) error for
                heads that were meant to be inactive.

        The learner and configured normalizer form one clock transaction. A
        validity, alignment, estimator-horizon, or uint64-capacity failure
        prevents the nested update call and preserves every persistent JAX
        learning/counter leaf. Host-only timing floats are legacy metadata and
        are outside that bit-exact contract.
        """
        n_heads = self._n_heads
        observation = jnp.asarray(observation, dtype=jnp.float32)
        targets = jnp.asarray(targets, dtype=jnp.float32)
        if targets.shape != (n_heads,):
            raise ValueError(
                f"targets must have shape ({n_heads},), got {targets.shape}"
            )
        counter_status = self._counter_status(state)
        inputs_valid = jnp.all(jnp.isfinite(observation)) & jnp.all(
            jnp.isfinite(targets) | jnp.isnan(targets)
        )
        gamma_lamda = jnp.array(self._gamma * self._lamda, dtype=jnp.float32)
        replacing = self._trace_mode == TraceMode.REPLACING
        previous_checked = state
        if self._gamma * self._lamda == 0.0:
            previous_checked = previous_checked.replace(  # type: ignore[attr-defined]
                trunk_traces=tuple(
                    jnp.zeros_like(trace) for trace in state.trunk_traces
                ),
            )
        checked_head_traces = []
        for i, (old_w_trace, old_b_trace) in enumerate(state.head_traces):
            head_decay_value = (
                self._per_head_gl[i]
                if self._per_head_gl is not None
                else self._gamma * self._lamda
            )
            if head_decay_value == 0.0:
                checked_head_traces.append(
                    (jnp.zeros_like(old_w_trace), jnp.zeros_like(old_b_trace))
                )
            else:
                checked_head_traces.append((old_w_trace, old_b_trace))
        previous_checked = previous_checked.replace(  # type: ignore[attr-defined]
            head_traces=tuple(checked_head_traces),
        )
        if self._utility_decay == 0.0:
            previous_checked = previous_checked.replace(
                hidden_unit_utilities=tuple(
                    jnp.zeros_like(utility) for utility in state.hidden_unit_utilities
                ),
            )
        source_state_finite = _floating_tree_is_finite(previous_checked)

        # 1. Handle NaN targets
        active_mask = ~jnp.isnan(targets)  # (n_heads,)
        any_active = jnp.any(active_mask)
        safe_targets = jnp.where(active_mask, targets, 0.0)

        # 2. Normalize observation if needed
        obs = observation
        new_normalizer_state = state.normalizer_state
        normalizer_update_applied = jnp.asarray(True, dtype=jnp.bool_)
        if self._normalizer is not None and state.normalizer_state is not None:
            normalizer = self._normalizer
            normalizer_state = state.normalizer_state

            def update_normalizer(
                _: None,
            ) -> tuple[Array, AnyNormalizerState, Bool[Array, ""]]:
                result = normalizer.normalize_with_diagnostics(
                    normalizer_state, observation
                )
                return result.normalized, result.state, result.update_applied

            def preserve_normalizer(
                _: None,
            ) -> tuple[Array, AnyNormalizerState, Bool[Array, ""]]:
                return (
                    normalizer.normalize_only(normalizer_state, observation),
                    normalizer_state,
                    jnp.asarray(False, dtype=jnp.bool_),
                )

            obs, new_normalizer_state, normalizer_update_applied = jax.lax.cond(
                counter_status.update_available,
                update_normalizer,
                preserve_normalizer,
                operand=None,
            )

        # 3. Forward trunk via VJP
        slope = self._leaky_relu_slope
        ln = self._use_layer_norm

        def trunk_fn(
            weights: tuple[Array, ...], biases: tuple[Array, ...]
        ) -> tuple[Array, tuple[Array, ...]]:
            return self._trunk_forward_with_activations(weights, biases, obs, slope, ln)

        hidden, trunk_vjp_fn, activations = jax.vjp(
            trunk_fn,
            state.trunk_params.weights,
            state.trunk_params.biases,
            has_aux=True,
        )

        # 4. Per-head forward + compute errors + accumulate cotangent
        h_last = hidden.shape[0]
        cotangent = jnp.zeros(h_last, dtype=jnp.float32)
        cotangent_term_mantissas: list[Array] = []
        cotangent_term_exponents: list[Array] = []
        predictions_list: list[Array] = []
        errors_list: list[Array] = []

        for i in range(n_heads):
            pred_i = self._head_forward(
                state.head_params.weights[i],
                state.head_params.biases[i],
                hidden,
            )
            error_i = safe_targets[i] - pred_i
            masked_error_i = jnp.where(active_mask[i], error_i, 0.0)

            predictions_list.append(pred_i)
            errors_list.append(jnp.where(active_mask[i], error_i, jnp.nan))

            # Accumulate cotangent: error_i * d(pred_i)/d(hidden)
            # d(pred_i)/d(hidden) = head_w_i squeezed to (H_last,)
            # NOTE: Error is folded into the cotangent here, so trunk VJP
            # gradients are error-weighted. This is safe because trunk
            # gamma*lamda=0 (validated in __init__), so traces reset each
            # step and the error-gradient coupling doesn't accumulate.
            head_w_i = jnp.squeeze(state.head_params.weights[i])
            cotangent = cotangent + masked_error_i * head_w_i
            error_mantissa, error_exponent = jnp.frexp(masked_error_i)
            head_mantissa, head_exponent = jnp.frexp(head_w_i)
            cotangent_term_mantissas.append(error_mantissa * head_mantissa)
            cotangent_term_exponents.append(error_exponent + head_exponent)

        predictions_arr = jnp.array(predictions_list)
        errors_arr = jnp.array(errors_list)

        # 5. One backward pass through trunk
        trunk_weight_grads, trunk_bias_grads = trunk_vjp_fn(cotangent)
        # These grads are already error-weighted
        # A per-head term (or the sum across heads) can overflow float32
        # while the exact trunk gradients stay representable, because the
        # trunk Jacobian scales the cotangent back down (for example a
        # tiny leaky-ReLU slope on the active branch). Recompute the
        # backward pass from a power-of-two-scaled cotangent -- the VJP is
        # linear, so rescaling its outputs by the same power of two
        # recovers the exact gradients. Selection is per element: a
        # finite direct gradient is always kept, and the rescaled pass
        # only fills elements the direct pass overflowed. A single global
        # switch would lose real gradients at mixed scales, because the
        # scaled cotangent divides a moderate unit's component by
        # 2**max_term_exponent and can underflow it to zero where the
        # direct pass had it finite and correct.
        #
        # Per-element selection is only sound when each trunk gradient
        # element depends on a single cotangent element: a single hidden
        # layer without layer norm, where bias grads are
        # cotangent * activation' and weight grads are that times one
        # input. With more layers or layer norm the VJP mixes cotangent
        # elements, one infinite element poisons every direct gradient,
        # and the scaled pass would silently drop moderate elements it
        # underflowed -- so mixing trunks keep the direct gradients and
        # the candidate finite-state gate rejects the update as before.
        # The recovery also runs only when some direct gradient is
        # non-finite; the common finite case pays no second backward
        # pass. A fill that reaches zero through scaling underflow is
        # treated as unrepresentable (infinite), never applied as a
        # silent zero: a scaled gradient of zero is trusted only when
        # the unit's scaled cotangent is zero with no term underflowed
        # and no wide exponent gap, which means the exact cotangent
        # cancelled to zero.
        if len(self._hidden_sizes) == 1 and not ln:

            def _recover_overflowed_trunk_grads(
                _: None,
            ) -> tuple[tuple[Array, ...], tuple[Array, ...]]:
                max_term_exponent = jnp.max(cotangent_term_exponents[0])
                for term_exponent in cotangent_term_exponents[1:]:
                    max_term_exponent = jnp.maximum(
                        max_term_exponent, jnp.max(term_exponent)
                    )
                cotangent_scaled = jnp.zeros(h_last, dtype=jnp.float32)
                term_underflowed = jnp.zeros(h_last, dtype=jnp.bool_)
                unit_max_exponent = jnp.full(
                    h_last, -2**30, dtype=cotangent_term_exponents[0].dtype
                )
                for term_mantissa, term_exponent in zip(
                    cotangent_term_mantissas, cotangent_term_exponents
                ):
                    scaled_term = jnp.ldexp(
                        term_mantissa, term_exponent - max_term_exponent
                    )
                    cotangent_scaled = cotangent_scaled + scaled_term
                    term_underflowed = term_underflowed | (
                        (term_mantissa != 0.0) & (scaled_term == 0.0)
                    )
                    unit_max_exponent = jnp.maximum(
                        unit_max_exponent,
                        jnp.where(term_mantissa != 0.0, term_exponent, -2**30),
                    )
                # A zero scaled cotangent is an exact cancellation only
                # when no term underflowed on the way and the unit's own
                # exponent is close to the global one; with a wider gap
                # the float32 sum could round a tiny nonzero exact
                # cotangent to zero.
                unit_exact_zero = (cotangent_scaled == 0.0) & ~term_underflowed & (
                    (max_term_exponent - unit_max_exponent <= 120)
                    | (unit_max_exponent == -2**30)
                )
                scaled_weight_grads, scaled_bias_grads = trunk_vjp_fn(
                    cotangent_scaled
                )

                def _fill(direct: Array, scaled: Array, exact_zero: Array) -> Array:
                    recovered = jnp.ldexp(scaled, max_term_exponent)
                    recovered = jnp.where(
                        (scaled == 0.0) & ~exact_zero, jnp.inf, recovered
                    )
                    recovered = jnp.where(
                        (scaled != 0.0) & (recovered == 0.0), jnp.inf, recovered
                    )
                    return jnp.where(jnp.isfinite(direct), direct, recovered)

                # Weight grads are (fan_out, fan_in): the unit axis is
                # the row axis, so the per-unit mask needs a column.
                return (
                    tuple(
                        _fill(direct, scaled, unit_exact_zero[:, None])
                        for direct, scaled in zip(
                            trunk_weight_grads, scaled_weight_grads
                        )
                    ),
                    tuple(
                        _fill(direct, scaled, unit_exact_zero)
                        for direct, scaled in zip(
                            trunk_bias_grads, scaled_bias_grads
                        )
                    ),
                )

            any_nonfinite_grad = jnp.asarray(False, dtype=jnp.bool_)
            for grad in (*trunk_weight_grads, *trunk_bias_grads):
                any_nonfinite_grad = any_nonfinite_grad | jnp.any(
                    ~jnp.isfinite(grad)
                )
            trunk_weight_grads, trunk_bias_grads = jax.lax.cond(
                any_nonfinite_grad,
                _recover_overflowed_trunk_grads,
                lambda _: (trunk_weight_grads, trunk_bias_grads),
                operand=None,
            )

        # Hidden-unit utility diagnostics track the instantaneous contribution
        # ``|activation * downstream_gradient|`` as an EMA.  This is used by
        # higher-level feature lifecycle wrappers and is empty for linear heads.
        utility_decay = jnp.asarray(self._utility_decay, dtype=jnp.float32)
        new_hidden_unit_utilities: list[Array] = []
        for i in range(len(activations)):
            old_utility = (
                state.hidden_unit_utilities[i]
                if len(state.hidden_unit_utilities) > i
                else jnp.zeros_like(activations[i])
            )
            utility_signal = jnp.abs(activations[i] * trunk_bias_grads[i])
            new_hidden_unit_utilities.append(
                _skip_zero_scale(utility_decay, old_utility)
                + (1.0 - utility_decay) * utility_signal
            )

        # 6. Update trunk traces and optimizer
        n_trunk_layers = len(state.trunk_params.weights)
        new_trunk_traces: list[Array] = []
        trunk_steps: list[Array] = []
        new_trunk_opt_states: list[LMSState | AutostepParamState] = []
        optimizer_updates_applied: list[Bool[Array, ""]] = []

        for i in range(n_trunk_layers):
            # Weight trace (index 2*i)
            w_grad_i = trunk_weight_grads[i]
            old_wt = state.trunk_traces[2 * i]
            if replacing:
                # Replacing: use grad where nonzero, else decay old trace
                new_wt = jnp.where(
                    w_grad_i != 0.0, w_grad_i, _skip_zero_scale(gamma_lamda, old_wt)
                )
            else:
                new_wt = _skip_zero_scale(gamma_lamda, old_wt) + w_grad_i
            new_trunk_traces.append(new_wt)
            w_step, new_w_opt, w_update_applied = _update_from_gradient_with_diagnostics(
                self._optimizer,
                state.trunk_optimizer_states[2 * i], new_wt, error=None,
                param=state.trunk_params.weights[i],
            )
            trunk_steps.append(w_step)
            new_trunk_opt_states.append(new_w_opt)
            optimizer_updates_applied.append(w_update_applied)

            # Bias trace (index 2*i + 1)
            b_grad_i = trunk_bias_grads[i]
            old_bt = state.trunk_traces[2 * i + 1]
            if replacing:
                new_bt = jnp.where(
                    b_grad_i != 0.0, b_grad_i, _skip_zero_scale(gamma_lamda, old_bt)
                )
            else:
                new_bt = _skip_zero_scale(gamma_lamda, old_bt) + b_grad_i
            new_trunk_traces.append(new_bt)
            b_step, new_b_opt, b_update_applied = _update_from_gradient_with_diagnostics(
                self._optimizer,
                state.trunk_optimizer_states[2 * i + 1], new_bt, error=None,
                param=state.trunk_params.biases[i],
            )
            trunk_steps.append(b_step)
            new_trunk_opt_states.append(new_b_opt)
            optimizer_updates_applied.append(b_update_applied)

        # Freeze the shared trunk when no head is active. The step carries
        # zero error signal, and inactive heads are frozen in section 7;
        # without this guard a stateful optimizer (e.g. Adam) steps the
        # trunk on stale momentum. Mirrors the inactive-head freeze below.
        new_trunk_traces = [
            jnp.where(any_active, new_trace, old_trace)
            for new_trace, old_trace in zip(new_trunk_traces, state.trunk_traces)
        ]
        new_trunk_opt_states = [
            jax.tree.map(
                lambda new, old: jnp.where(any_active, new, old),
                new_opt,
                old_opt,
            )
            for new_opt, old_opt in zip(new_trunk_opt_states, state.trunk_optimizer_states)
        ]

        # Trunk bounding (pseudo_error=1.0 since error is in gradient)
        trunk_bounding_metric = jnp.array(1.0, dtype=jnp.float32)
        if self._bounder is not None:
            trunk_params_flat: list[Array] = []
            for i in range(n_trunk_layers):
                trunk_params_flat.append(state.trunk_params.weights[i])
                trunk_params_flat.append(state.trunk_params.biases[i])
            # The bounder's metric is a reporting scalar (ObGD's step scale,
            # AGC's clipped-unit fraction); it must never scale the traces.
            bounded_trunk_steps, trunk_bounding_metric = self._bounder.bound(
                tuple(trunk_steps), jnp.array(1.0), tuple(trunk_params_flat)
            )
            trunk_steps = list(bounded_trunk_steps)

        # Apply trunk updates (no error multiply -- error already in gradient)
        new_trunk_weights: list[Array] = []
        new_trunk_biases: list[Array] = []
        for i in range(n_trunk_layers):
            new_trunk_weights.append(
                state.trunk_params.weights[i] + trunk_steps[2 * i]
            )
            new_trunk_biases.append(
                state.trunk_params.biases[i] + trunk_steps[2 * i + 1]
            )

        # Freeze trunk params when no head is active (see above).
        new_trunk_weights = [
            jnp.where(any_active, new_w, old_w)
            for new_w, old_w in zip(new_trunk_weights, state.trunk_params.weights)
        ]
        new_trunk_biases = [
            jnp.where(any_active, new_b, old_b)
            for new_b, old_b in zip(new_trunk_biases, state.trunk_params.biases)
        ]

        new_trunk_params = MLPParams(
            weights=tuple(new_trunk_weights),
            biases=tuple(new_trunk_biases),
        )

        # 7. Per-head updates
        new_head_weights: list[Array] = []
        new_head_biases: list[Array] = []
        new_head_traces_list: list[tuple[Array, Array]] = []
        new_head_opt_states_list: list[tuple[Any, ...]] = []
        per_head_metrics_list: list[Array] = []

        for i in range(n_heads):
            head_w = state.head_params.weights[i]
            head_b = state.head_params.biases[i]
            old_w_trace, old_b_trace = state.head_traces[i]
            old_w_opt, old_b_opt = state.head_optimizer_states[i]

            # Head prediction gradient: d(pred_i)/d(head_w) = hidden
            w_grad = hidden.reshape(1, -1)  # (1, H_last)
            b_grad = jnp.ones(1, dtype=jnp.float32)

            # Update traces (per-head decay if configured)
            head_gl = (
                jnp.array(self._per_head_gl[i], dtype=jnp.float32)
                if self._per_head_gl is not None
                else gamma_lamda
            )
            if replacing:
                new_w_trace = jnp.where(
                    w_grad != 0.0, w_grad, _skip_zero_scale(head_gl, old_w_trace)
                )
                new_b_trace = jnp.where(
                    b_grad != 0.0, b_grad, _skip_zero_scale(head_gl, old_b_trace)
                )
            else:
                new_w_trace = _skip_zero_scale(head_gl, old_w_trace) + w_grad
                new_b_trace = _skip_zero_scale(head_gl, old_b_trace) + b_grad

            # Error for this head (masked to 0 for inactive)
            error_i = jnp.where(
                active_mask[i], safe_targets[i] - predictions_list[i], 0.0
            )

            # Optimizer step (with error for meta-learning)
            head_opt = self._head_optimizer if self._head_optimizer is not None else self._optimizer
            w_step, new_w_opt, w_update_applied = _update_from_gradient_with_diagnostics(
                head_opt, old_w_opt, new_w_trace, error=error_i, param=head_w
            )
            b_step, new_b_opt, b_update_applied = _update_from_gradient_with_diagnostics(
                head_opt, old_b_opt, new_b_trace, error=error_i, param=head_b
            )
            optimizer_updates_applied.extend((w_update_applied, b_update_applied))

            step_error = _gradient_step_error(head_opt, error_i)
            # Head bounding only rescales the applied step; the traces keep
            # their gamma * lambda decay.
            if self._bounder is not None:
                bounded_head_steps, _bound_metric = self._bounder.bound(
                    (w_step, b_step), step_error, (head_w, head_b)
                )
                w_step, b_step = bounded_head_steps

            # Apply: param += error_i * step
            new_w = head_w + step_error * w_step
            new_b = head_b + step_error * b_step

            # Mask: for inactive heads, keep old state
            new_w = jnp.where(active_mask[i], new_w, head_w)
            new_b = jnp.where(active_mask[i], new_b, head_b)
            new_w_trace = jnp.where(active_mask[i], new_w_trace, old_w_trace)
            new_b_trace = jnp.where(active_mask[i], new_b_trace, old_b_trace)

            # Mask optimizer states back to old for inactive heads
            new_w_opt = jax.tree.map(
                lambda new, old: jnp.where(active_mask[i], new, old),
                new_w_opt,
                old_w_opt,
            )
            new_b_opt = jax.tree.map(
                lambda new, old: jnp.where(active_mask[i], new, old),
                new_b_opt,
                old_b_opt,
            )

            new_head_weights.append(new_w)
            new_head_biases.append(new_b)
            new_head_traces_list.append((new_w_trace, new_b_trace))
            new_head_opt_states_list.append((new_w_opt, new_b_opt))

            # Per-head metrics
            se_i = jnp.where(active_mask[i], error_i**2, jnp.nan)
            raw_error_i = jnp.where(active_mask[i], error_i, jnp.nan)
            mean_ss_i = _extract_mean_step_size(new_w_opt)
            mean_ss_i = jnp.where(active_mask[i], mean_ss_i, jnp.nan)
            per_head_metrics_list.append(
                jnp.array([se_i, raw_error_i, mean_ss_i])
            )

        new_head_params = MLPParams(
            weights=tuple(new_head_weights),
            biases=tuple(new_head_biases),
        )

        proposed_state = MultiHeadMLPState(
            trunk_params=new_trunk_params,
            head_params=new_head_params,
            trunk_optimizer_states=tuple(new_trunk_opt_states),
            head_optimizer_states=tuple(new_head_opt_states_list),
            trunk_traces=tuple(new_trunk_traces),
            head_traces=tuple(new_head_traces_list),
            hidden_unit_utilities=tuple(new_hidden_unit_utilities),
            normalizer_state=new_normalizer_state,
            step_count=_saturating_int32_counter_increment(state.step_count),
            step_words=counter_status.proposed_step_words,
            birth_timestamp=state.birth_timestamp,
            uptime_s=state.uptime_s,
        )
        candidate_state_finite = _floating_tree_is_finite(proposed_state)
        update_applied = (
            counter_status.update_available
            & normalizer_update_applied
            & jnp.all(jnp.stack(optimizer_updates_applied))
            & source_state_finite
            & inputs_valid
            & candidate_state_finite
        )
        new_state = jax.lax.cond(
            update_applied,
            lambda: proposed_state,
            lambda: state,
        )

        per_head_metrics = jnp.stack(per_head_metrics_list)  # (n_heads, 3)
        reported_predictions = jnp.where(
            update_applied, predictions_arr, jnp.zeros_like(predictions_arr)
        )
        reported_errors = jnp.where(
            active_mask,
            jnp.where(update_applied, errors_arr, jnp.zeros_like(errors_arr)),
            jnp.nan,
        )
        reported_metrics = jnp.where(
            active_mask[:, None],
            jnp.where(update_applied, per_head_metrics, jnp.zeros_like(per_head_metrics)),
            jnp.nan,
        )

        return MultiHeadMLPUpdateResult(
            state=new_state,
            predictions=reported_predictions,
            errors=reported_errors,
            per_head_metrics=reported_metrics,
            trunk_bounding_metric=jnp.where(
                update_applied, trunk_bounding_metric, jnp.asarray(0.0)
            ),
            pre_step_words=state.step_words,
            post_step_words=new_state.step_words,
            lifetime_counter_valid=(
                counter_status.lifetime_counter_valid
            ),
            lifetime_capacity_available=(
                counter_status.lifetime_capacity_available
            ),
            normalizer_counter_aligned=(
                counter_status.normalizer_counter_aligned
            ),
            normalizer_estimator_capacity_available=(
                counter_status.normalizer_estimator_capacity_available
            ),
            update_applied=update_applied,
        )


def multi_head_metrics_to_dicts(
    result: MultiHeadMLPUpdateResult,
) -> list[dict[str, float] | None]:
    """Convert per-head metrics array to list of dicts for online use.

    Active heads get a dict with keys ``'squared_error'``, ``'error'``,
    ``'mean_step_size'``. Inactive heads get ``None``.

    Args:
        result: Update result from ``MultiHeadMLPLearner.update``

    Returns:
        List of ``n_heads`` entries, one per head
    """
    output: list[dict[str, float] | None] = []
    for i in range(result.per_head_metrics.shape[0]):
        se = float(result.per_head_metrics[i, 0])
        if math.isnan(se):
            output.append(None)
        else:
            output.append(
                {
                    "squared_error": se,
                    "error": float(result.per_head_metrics[i, 1]),
                    "mean_step_size": float(result.per_head_metrics[i, 2]),
                }
            )
    return output


def multi_head_lifetime_counter_nbytes(*, has_normalizer: bool) -> int:
    """Return exact bytes occupied by aligned learner lifetime counters."""

    return MULTI_HEAD_LIFETIME_COUNTER_NBYTES * (2 if has_normalizer else 1)


def measure_multi_head_mlp_state_nbytes(state: MultiHeadMLPState) -> int:
    """Measure persistent JAX-array bytes in one concrete learner state."""

    return sum(
        int(leaf.size) * int(leaf.dtype.itemsize)
        for leaf in jax.tree.leaves(state)
        if isinstance(leaf, Array)
    )


def _host_field_mapping(legacy_state: Any) -> dict[str, Any]:
    """Return a shallow host mapping for an old state dataclass."""

    if isinstance(legacy_state, Mapping):
        return dict(legacy_state)
    if dataclasses.is_dataclass(legacy_state) and not isinstance(legacy_state, type):
        return {
            field.name: getattr(legacy_state, field.name)
            for field in dataclasses.fields(legacy_state)
        }
    raise TypeError("legacy MultiHeadMLP state must be a mapping or dataclass")


def _legacy_normalizer_type(legacy_state: Any) -> str:
    fields = _host_field_mapping(legacy_state)
    names = set(fields)
    if "p" in names:
        return "WelfordNormalizer"
    if "decay" in names:
        return "EMANormalizer"
    if "momentum" in names:
        return "StreamingBatchNormalizer"
    raise ValueError("legacy normalizer field manifest does not identify its type")


def migrate_legacy_multi_head_mlp_state(
    legacy_state: Any,
) -> MultiHeadMLPState:
    """Migrate one exact pre-v2 learner state on the host.

    Negative or saturated int32 counters are rejected because the old clock
    could wrap and cannot authenticate a unique lifetime.  When a normalizer
    is present, its independently migrated sample identity must equal the
    learner identity before either clock is accepted.
    """

    fields = _host_field_mapping(legacy_state)
    current_names = {
        field.name
        for field in dataclasses.fields(MultiHeadMLPState)
    }
    legacy_names = current_names - {"step_words"}
    supplied_names = set(fields)
    if supplied_names != legacy_names:
        missing = sorted(legacy_names - supplied_names)
        extra = sorted(supplied_names - legacy_names)
        raise ValueError(
            "legacy MultiHeadMLP field manifest is not exact; "
            f"missing={missing}, extra={extra}"
        )
    step_array = jnp.asarray(fields["step_count"])
    if step_array.shape != () or step_array.dtype != jnp.dtype(jnp.int32):
        raise TypeError("legacy MultiHeadMLP step_count must be scalar int32")
    step = int(step_array)
    if step < 0:
        raise ValueError("negative legacy MultiHeadMLP step_count indicates wrap")
    if step >= _INT32_MAX:
        raise ValueError("saturated legacy MultiHeadMLP step_count is ambiguous")

    legacy_normalizer = fields["normalizer_state"]
    if legacy_normalizer is not None:
        normalizer_state = migrate_legacy_normalizer_state(
            legacy_normalizer,
            normalizer_type=_legacy_normalizer_type(legacy_normalizer),
        )
        if int(normalizer_state.sample_count) != step:
            raise ValueError(
                "legacy learner and normalizer sample counters are not aligned"
            )
        fields["normalizer_state"] = normalizer_state
    fields["step_words"] = jnp.asarray((0, step), dtype=jnp.uint32)
    return MultiHeadMLPState(**fields)


# =============================================================================
# Learning Loops
# =============================================================================


def run_multi_head_learning_loop(
    learner: MultiHeadMLPLearner,
    state: MultiHeadMLPState,
    observations: Array,
    targets: Array,
) -> MultiHeadLearningResult:
    """Run multi-head learning loop using ``jax.lax.scan``.

    Scans over pre-provided observation and target arrays. This is
    designed for settings where data comes from an external source
    rather than from a ``ScanStream``.

    Args:
        learner: Multi-head MLP learner
        state: Initial learner state
        observations: Input observations, shape ``(num_steps, feature_dim)``
        targets: Per-head targets, shape ``(num_steps, n_heads)``.
            NaN = inactive head for that step.

    Returns:
        ``MultiHeadLearningResult`` with final state and per-head metrics
        of shape ``(num_steps, n_heads, 3)``
    """
    if type(learner) is not MultiHeadMLPLearner:
        raise TypeError("learner must be an actual MultiHeadMLPLearner")
    if type(state) is not MultiHeadMLPState:
        raise TypeError("state must be an actual MultiHeadMLPState")
    actual_obs_type = type(cast(object, observations))
    if not (
        actual_obs_type is np.ndarray
        or isinstance(observations, (jax.Array, jax.core.Tracer))
        or actual_obs_type is jax.ShapeDtypeStruct
        or issubclass(actual_obs_type, jax.core.ShapedArray)
    ):
        raise TypeError("observations must be a trusted array")
    actual_tgt_type = type(cast(object, targets))
    if not (
        actual_tgt_type is np.ndarray
        or isinstance(targets, (jax.Array, jax.core.Tracer))
        or actual_tgt_type is jax.ShapeDtypeStruct
        or issubclass(actual_tgt_type, jax.core.ShapedArray)
    ):
        raise TypeError("targets must be a trusted array")

    if observations.ndim != 2:
        raise ValueError("observations must be 2-dimensional (num_steps, feature_dim)")
    if targets.ndim != 2:
        raise ValueError("targets must be 2-dimensional (num_steps, n_heads)")

    try:
        num_steps = int(observations.shape[0])
        feature_dim = int(observations.shape[1])
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise TypeError("observations must expose trusted shape metadata") from error

    try:
        targets_steps = int(targets.shape[0])
        n_heads = int(targets.shape[1])
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise TypeError("targets must expose trusted shape metadata") from error

    if not 1 <= num_steps <= _INT32_MAX:
        raise ValueError("observations must contain between 1 and signed-int32 steps")
    if not 1 <= feature_dim <= _INT32_MAX:
        raise ValueError("observations feature_dim must be positive and at most signed-int32")
    if targets_steps != num_steps:
        raise ValueError(
            f"targets step count ({targets_steps}) must match observations ({num_steps})"
        )
    if n_heads != learner.n_heads:
        raise ValueError(
            f"targets head count ({n_heads}) must match learner.n_heads ({learner.n_heads})"
        )

    def step_fn(
        carry: MultiHeadMLPState, inputs: tuple[Array, Array]
    ) -> tuple[MultiHeadMLPState, tuple[Array, Array]]:
        l_state = carry
        obs, tgt = inputs
        result = learner.update(l_state, obs, tgt)
        return result.state, (result.per_head_metrics, result.update_applied)

    t0 = time.time()
    final_state, (per_head_metrics, updates_applied) = jax.lax.scan(
        step_fn, state, (observations, targets)
    )
    # Concrete calls must finish device work before recording active uptime.
    # Traced calls (including the batched wrapper) defer execution to callers.
    if not isinstance(per_head_metrics, jax.core.Tracer):
        per_head_metrics.block_until_ready()
    elapsed = time.time() - t0
    # lax.scan narrows the host-only Python-float birth_timestamp to float32
    # (at current epoch values this shifts it by tens of seconds), just as
    # the horde/average-reward array loops restore host clocks. Restore the
    # incoming value and advance uptime from the original host clock.
    final_state = final_state.replace(  # type: ignore[attr-defined]
        birth_timestamp=state.birth_timestamp,
        uptime_s=state.uptime_s + elapsed,
    )

    return MultiHeadLearningResult(
        state=final_state,
        per_head_metrics=per_head_metrics,
        updates_applied=updates_applied,
    )


def run_multi_head_learning_loop_batched(
    learner: MultiHeadMLPLearner,
    observations: Array,
    targets: Array,
    keys: Array,
) -> BatchedMultiHeadResult:
    """Run multi-head learning loop across seeds using ``jax.vmap``.

    Each seed produces an independently initialized state (different
    sparse weight masks). All seeds share the same observations and
    targets.

    Args:
        learner: Multi-head MLP learner
        observations: Shared observations, shape ``(num_steps, feature_dim)``
        targets: Shared targets, shape ``(num_steps, n_heads)``.
            NaN = inactive head.
        keys: JAX random keys, shape ``(n_seeds,)`` or ``(n_seeds, 2)``

    Returns:
        ``BatchedMultiHeadResult`` with batched states and per-head metrics
        of shape ``(n_seeds, num_steps, n_heads, 3)``
    """
    if type(learner) is not MultiHeadMLPLearner:
        raise TypeError("learner must be an actual MultiHeadMLPLearner")
    actual_obs_type = type(cast(object, observations))
    if not (
        actual_obs_type is np.ndarray
        or isinstance(observations, (jax.Array, jax.core.Tracer))
        or actual_obs_type is jax.ShapeDtypeStruct
        or issubclass(actual_obs_type, jax.core.ShapedArray)
    ):
        raise TypeError("observations must be a trusted array")
    actual_tgt_type = type(cast(object, targets))
    if not (
        actual_tgt_type is np.ndarray
        or isinstance(targets, (jax.Array, jax.core.Tracer))
        or actual_tgt_type is jax.ShapeDtypeStruct
        or issubclass(actual_tgt_type, jax.core.ShapedArray)
    ):
        raise TypeError("targets must be a trusted array")
    actual_keys_type = type(cast(object, keys))
    if not (
        actual_keys_type is np.ndarray
        or isinstance(keys, (jax.Array, jax.core.Tracer))
        or actual_keys_type is jax.ShapeDtypeStruct
        or issubclass(actual_keys_type, jax.core.ShapedArray)
    ):
        raise TypeError("keys must be a trusted array")

    if observations.ndim != 2:
        raise ValueError("observations must be 2-dimensional (num_steps, feature_dim)")
    if targets.ndim != 2:
        raise ValueError("targets must be 2-dimensional (num_steps, n_heads)")

    try:
        num_steps = int(observations.shape[0])
        feature_dim = int(observations.shape[1])
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise TypeError("observations must expose trusted shape metadata") from error

    try:
        targets_steps = int(targets.shape[0])
        n_heads = int(targets.shape[1])
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise TypeError("targets must expose trusted shape metadata") from error

    if not 1 <= num_steps <= _INT32_MAX:
        raise ValueError("observations must contain between 1 and signed-int32 steps")
    if not 1 <= feature_dim <= _INT32_MAX:
        raise ValueError("observations feature_dim must be positive and at most signed-int32")
    if targets_steps != num_steps:
        raise ValueError(
            f"targets step count ({targets_steps}) must match observations ({num_steps})"
        )
    if n_heads != learner.n_heads:
        raise ValueError(
            f"targets head count ({n_heads}) must match learner.n_heads ({learner.n_heads})"
        )

    if keys.ndim not in (1, 2):
        raise ValueError("keys must be rank-1 or rank-2 array of keys")
    try:
        n_seeds = int(keys.shape[0])
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise TypeError("keys must expose trusted shape metadata") from error
    if not 1 <= n_seeds <= _INT32_MAX:
        raise ValueError("keys must contain between 1 and signed-int32 seeds")

    def single_run(key: Array) -> tuple[MultiHeadMLPState, Array, Array]:
        init_state = learner.init(feature_dim, key)
        result = run_multi_head_learning_loop(
            learner, init_state, observations, targets
        )
        return result.state, result.per_head_metrics, result.updates_applied

    t0 = time.time()
    batched_states, batched_metrics, updates_applied = jax.vmap(single_run)(keys)
    elapsed = time.time() - t0
    batched_states = batched_states.replace(  # type: ignore[attr-defined]
        uptime_s=batched_states.uptime_s + elapsed
    )

    return BatchedMultiHeadResult(
        states=batched_states,
        per_head_metrics=batched_metrics,
        updates_applied=updates_applied,
    )


__all__ = [
    "MULTI_HEAD_LIFETIME_COUNTER_DELTA_NBYTES",
    "MULTI_HEAD_LIFETIME_COUNTER_NBYTES",
    "MULTI_HEAD_MLP_STATE_SCHEMA",
    "BatchedMultiHeadResult",
    "MultiHeadLearningResult",
    "MultiHeadMLPLearner",
    "MultiHeadMLPState",
    "MultiHeadMLPUpdateResult",
    "measure_multi_head_mlp_state_nbytes",
    "migrate_legacy_multi_head_mlp_state",
    "multi_head_lifetime_counter_nbytes",
    "multi_head_metrics_to_dicts",
    "run_multi_head_learning_loop",
    "run_multi_head_learning_loop_batched",
]
