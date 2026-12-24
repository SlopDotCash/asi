# mypy: disable-error-code="call-arg"
"""Baseline optimizers for continual supervised learning.

Implements baseline optimizers named in the Alberta Plan
(Sutton, Bowling & Pilarski 2022) for Step 1 -- continual supervised
learning with given features:

- AdaGain (Jacobsen et al. 2019)
- Adam (Kingma & Ba 2014)
- RMSprop (Tieleman & Hinton 2012)
- NADALINE -- Normalized Adaptive Linear Element (Sutton 1988b),
  i.e. per-feature normalized LMS

These complement the meta-learning optimizers (LMS, IDBD, Autostep,
ObGD) in :mod:`alberta_framework.core.optimizers` and serve as
reference baselines that any new step-size adaptation method should
beat in the continual setting.

Each optimizer follows the :class:`~alberta_framework.core.optimizers.Optimizer`
protocol: a linear ``update(state, error, observation)`` path returning
:class:`~alberta_framework.core.optimizers.OptimizerUpdate`, and an MLP
path via ``init_for_shape`` / ``update_from_gradient``.

References:
- Jacobsen, A., Schlegel, M., Linke, C., Degris, T., White, A., & White, M.
  (2019). "Meta-Descent for Online, Continual Prediction".
- Kingma, D.P. & Ba, J. (2014). "Adam: A Method for Stochastic
  Optimization" (arXiv: 1412.6980)
- Tieleman, T. & Hinton, G. (2012). "Lecture 6.5 -- rmsprop", COURSERA:
  Neural Networks for Machine Learning
- Sutton, R.S. (1988). "Learning to predict by the methods of temporal
  differences". Machine Learning, 3(1).
- Sutton, R.S., Bowling, M. & Pilarski, P.M. (2022). "The Alberta Plan
  for AI Research" (arXiv: 2208.11173)
"""

import operator
from typing import Any, SupportsIndex, cast

import chex
import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import Float

from alberta_framework.core._float32_scalars import (
    validated_float32_scalar,
    validated_float32_scalar_with_ratio,
)
from alberta_framework.core.optimizers import (
    Optimizer,
    OptimizerUpdate,
    ParamOptimizerUpdate,
)
from alberta_framework.core.update_safety import (
    floating_tree_is_finite,
    neutralize_array,
    neutralize_metrics,
    select_transaction,
)

_INT32_MAX = 2_147_483_647
_ACTUAL_INT_TYPES: tuple[type, ...] = (
    int,
    *(np.dtype(code).type for code in ("b", "B", "h", "H", "i", "I", "l", "L", "q", "Q")),
)


def _require_int32(name: str, value: object, *, minimum: int, maximum: int = _INT32_MAX) -> int:
    actual_type = type(value)
    if not any(actual_type is allowed_type for allowed_type in _ACTUAL_INT_TYPES):
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    canonical = operator.index(cast(SupportsIndex, value))
    if not minimum <= canonical <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return canonical


def _require_derived_int32(name: str, value: int, *, minimum: int = 0) -> int:
    if not minimum <= value <= _INT32_MAX:
        raise ValueError(f"derived {name} must fit signed int32")
    return value


def _require_float32_resource(name: str, *, float32_scalars: int) -> None:
    _require_derived_int32(f"{name} scalar count", float32_scalars)
    if 4 * float32_scalars > _INT32_MAX:
        raise ValueError(f"derived {name} byte count must fit signed int32")


def _require_feature_dim(feature_dim: object) -> int:
    return _require_int32("feature_dim", feature_dim, minimum=1)


def _require_shape_scalars(shape: object) -> int:
    if type(shape) is not tuple:
        raise ValueError("shape must be an actual tuple")
    total = 1
    for index, dim in enumerate(cast(tuple[object, ...], shape)):
        dim = _require_int32(f"shape[{index}]", dim, minimum=1)
        total = _require_derived_int32("shape scalar count", total * dim, minimum=1)
    return total


def _require_matching_shape(name: str, value: object, expected: tuple[int, ...]) -> None:
    """Reject broadcastable aliases before they can change optimizer state shape."""
    try:
        actual = tuple(cast(Any, value).shape)
    except (AttributeError, TypeError) as error:
        raise ValueError(f"{name} must expose an exact shape") from error
    if actual != expected:
        raise ValueError(f"{name} shape must match optimizer state")


def _preflight_optimizer_resources(
    name: str,
    n: int,
    *,
    persistent_vectors: int,
    persistent_scalars: int,
    update_vectors: int,
    update_scalars: int,
) -> None:
    """Reject persistent and simultaneous-update working sets this optimizer owns."""

    _require_derived_int32(f"{name} feature dim", n, minimum=1)
    _require_float32_resource(f"{name} moment bank", float32_scalars=n)
    _require_float32_resource(
        f"{name} persistent state",
        float32_scalars=persistent_vectors * n + persistent_scalars,
    )
    _require_float32_resource(
        f"{name} update working set",
        float32_scalars=update_vectors * n + update_scalars,
    )


def _preflight_adam_resources(n: int) -> None:
    # Linear Adam owns two float32 moment banks plus seven named scalars
    # (bias_m, bias_v, t, step_size, beta1, beta2, eps). t is a float32
    # lifetime counter, not an int32 word.
    _preflight_optimizer_resources(
        "Adam",
        n,
        persistent_vectors=2,
        persistent_scalars=7,
        # Complete named logical envelope: source moments, observation and
        # gradient, proposed moments, bias-corrected moments, weight delta,
        # checked moments, selected result moments, and neutral output.
        # The two diagnostic means each retain one rescaled vector and
        # three scale/reduction scalars on their overflow fallback path.
        update_vectors=16,
        update_scalars=14,
    )


def _preflight_adam_param_resources(n: int) -> None:
    _preflight_optimizer_resources(
        "Adam",
        n,
        persistent_vectors=2,
        persistent_scalars=5,
        # The parameter path can additionally retain the parameter/decay
        # input while producing its neutral selected output.
        update_vectors=15,
        update_scalars=8,
    )


def _preflight_adagain_resources(n: int) -> None:
    # AdaGain owns two float32 banks (step_sizes, gradient_trace) plus four
    # named scalars (bias gain/trace, meta_step_size, forgetting_rate).
    _preflight_optimizer_resources(
        "AdaGain",
        n,
        persistent_vectors=2,
        persistent_scalars=4,
        # Source banks, observation/gradient, correlation/meta buffers,
        # proposed banks and delta, checked trace, selected banks, and the
        # neutral returned delta.
        update_vectors=13,
        update_scalars=8,
    )


def _preflight_rmsprop_resources(n: int) -> None:
    _preflight_optimizer_resources(
        "RMSprop",
        n,
        persistent_vectors=1,
        persistent_scalars=4,
        update_vectors=11,
        update_scalars=10,
    )


def _preflight_nadaline_resources(n: int) -> None:
    _preflight_optimizer_resources(
        "NADALINE",
        n,
        persistent_vectors=1,
        persistent_scalars=3,
        update_vectors=11,
        update_scalars=12,
    )


def _validated_forgetting_rate(value: object) -> float:
    """Return AdaGain's trace interpolation rate, rejecting endpoint collapse.

    Exact ``0``/``1`` are legal (trace never updates / trace is the current
    gradient), but an interior rate must stay interior once narrowed to the
    float32 state scalar: ``1 - 1e-9`` narrows to ``1.0`` and ``1e-50``
    narrows to ``0.0``, silently replacing the configured interpolation with
    an endpoint protocol. The exact host ratio decides, so ``Fraction``
    inputs are judged exactly at the ties-to-even midpoints ``2**-150``
    (under the smallest float32 subnormal) and ``1 - 2**-25`` (under 1.0).
    """
    stored, numerator, denominator = validated_float32_scalar_with_ratio(
        "forgetting_rate", value, lower=0.0, upper=1.0
    )
    if 0 < numerator < denominator and (
        numerator * (1 << 150) <= denominator
        or numerator * (1 << 25) >= denominator * ((1 << 25) - 1)
    ):
        raise ValueError(
            "forgetting_rate must not be an interior rate that narrows to a "
            "float32 endpoint"
        )
    return stored


def _skip_zero_scale(configured_scale: float, scale: Array, value: Array) -> Array:
    """Skip a disabled EMA without changing enabled optimizer graphs."""
    if configured_scale == 0.0:
        # Preserve the persisted-state contract if a caller supplies a
        # nonzero state scale to a zero-configured optimizer.
        return jnp.where(scale == 0.0, jnp.zeros_like(value), scale * value)
    return scale * value


def _weighted_square(configured_scale: float, scale: Array, value: Array) -> Array:
    """Apply the EMA weight before squaring when a finite square overflows."""
    square = value**2
    ordinary = _skip_zero_scale(configured_scale, scale, square)
    scaled = jnp.sqrt(scale) * value
    return jnp.where(jnp.isfinite(square), ordinary, scaled**2)


def _zero_if_disabled(configured_scale: float, scale: Array, value: Array) -> Array:
    """Relax only a statically enabled zero-decay recovery path."""
    if configured_scale == 0.0:
        return jnp.where(scale == 0.0, jnp.zeros_like(value), value)
    return value


def _float32_compute_input(value: Array) -> Array:
    """Pin a caller input to the float32 compute dtype of the optimizer state.

    Under ``JAX_ENABLE_X64=1`` a default-dtype caller array (``jnp.ones(n)``,
    ``jnp.array(1.0)``, NumPy-generated observations) is float64. Mixed with the
    float32 ``init``/``init_for_shape`` state it promotes the candidate moments
    to float64 while the refused ``select_transaction`` branch returns the
    float32 ``state``, so the ``jnp.lax.cond`` raises instead of committing.
    Coercing at the compute entry keeps the x64 graph identical to the default
    float32 graph instead of silently changing the persisted-state dtype.
    """
    return jnp.asarray(value, dtype=jnp.float32)


def _finite_mean(value: Array) -> Array:
    """Preserve the ordinary mean unless only its reduction overflowed."""
    ordinary = jnp.mean(value)
    scale = jnp.max(jnp.abs(value))
    _, exponent = jnp.frexp(scale)
    scaled = jnp.ldexp(value, -exponent)
    scaled_mean = jnp.clip(jnp.mean(scaled), -1.0, 1.0)
    stable = jnp.ldexp(scaled_mean, exponent)
    return jnp.where(jnp.isfinite(ordinary), ordinary, stable)


# =============================================================================
# State dataclasses
# =============================================================================


@chex.dataclass(frozen=True)
class AdamState:
    """State for the linear Adam optimizer.

    Per-weight first and second moment EMAs plus a step counter for
    bias correction. Bias term has its own scalar moments (since the
    bias gradient is just the error and a per-feature moment array
    would be ill-shaped).

    Attributes:
        m: First moment EMA (per weight)
        v: Second moment EMA (per weight)
        bias_m: First moment EMA for the bias
        bias_v: Second moment EMA for the bias
        t: Time step counter for bias correction
        step_size: Base learning rate (alpha)
        beta1: Decay rate for first moment
        beta2: Decay rate for second moment
        eps: Small constant for numerical stability
    """

    m: Float[Array, " feature_dim"]
    v: Float[Array, " feature_dim"]
    bias_m: Float[Array, ""]
    bias_v: Float[Array, ""]
    t: Float[Array, ""]
    step_size: Float[Array, ""]
    beta1: Float[Array, ""]
    beta2: Float[Array, ""]
    eps: Float[Array, ""]


@chex.dataclass(frozen=True)
class AdamParamState:
    """Per-parameter Adam state for arbitrary-shape parameters (MLP path).

    Mirrors :class:`AdamState` but without the bias-specific scalars --
    each parameter (weight matrix or bias vector) gets its own
    :class:`AdamParamState`.

    Attributes:
        m: First moment EMA, same shape as the parameter
        v: Second moment EMA, same shape as the parameter
        t: Time step counter (scalar) for bias correction
        step_size: Base learning rate (alpha)
        beta1: Decay rate for first moment
        beta2: Decay rate for second moment
        eps: Small constant for numerical stability
    """

    m: Array
    v: Array
    t: Float[Array, ""]
    step_size: Float[Array, ""]
    beta1: Float[Array, ""]
    beta2: Float[Array, ""]
    eps: Float[Array, ""]


@chex.dataclass(frozen=True)
class AdaGainState:
    """State for the AdaGain optimizer.

    Attributes:
        step_sizes: Per-feature adaptive step-sizes
        gradient_trace: Exponential trace of recent linear gradients
        bias_step_size: Adaptive step-size for the bias
        bias_gradient_trace: Exponential trace of recent bias gradients
        meta_step_size: Meta learning rate for gain adaptation
        forgetting_rate: Trace interpolation rate
    """

    step_sizes: Float[Array, " feature_dim"]
    gradient_trace: Float[Array, " feature_dim"]
    bias_step_size: Float[Array, ""]
    bias_gradient_trace: Float[Array, ""]
    meta_step_size: Float[Array, ""]
    forgetting_rate: Float[Array, ""]


@chex.dataclass(frozen=True)
class RMSpropState:
    """State for the linear RMSprop optimizer.

    Per-weight EMA of squared gradients plus a scalar EMA for the bias.

    Attributes:
        v: Squared-gradient EMA (per weight)
        bias_v: Squared-gradient EMA for the bias
        step_size: Base learning rate (alpha)
        decay: EMA decay rate (rho)
        eps: Small constant for numerical stability
    """

    v: Float[Array, " feature_dim"]
    bias_v: Float[Array, ""]
    step_size: Float[Array, ""]
    decay: Float[Array, ""]
    eps: Float[Array, ""]


@chex.dataclass(frozen=True)
class RMSpropParamState:
    """Per-parameter RMSprop state for arbitrary-shape parameters.

    Attributes:
        v: Squared-gradient EMA, same shape as the parameter
        step_size: Base learning rate
        decay: EMA decay rate
        eps: Numerical stability constant
    """

    v: Array
    step_size: Float[Array, ""]
    decay: Float[Array, ""]
    eps: Float[Array, ""]


@chex.dataclass(frozen=True)
class NadalineState:
    """State for the NADALINE optimizer.

    NADALINE (Sutton 1988b -- Normalized ADAptive LINear Element) is
    per-feature normalized LMS: each weight is updated with a step that
    divides by an online estimate of its feature's second moment
    ``E[x_i^2]``. The bias uses plain LMS (no normalization since x_b=1).

    Attributes:
        feature_second_moment: EMA of ``x_i^2`` per weight
        step_size: Base learning rate (alpha)
        decay: EMA decay rate for ``E[x_i^2]``
        eps: Floor for the denominator to avoid division by zero
    """

    feature_second_moment: Float[Array, " feature_dim"]
    step_size: Float[Array, ""]
    decay: Float[Array, ""]
    eps: Float[Array, ""]


# =============================================================================
# AdaGain
# =============================================================================


class AdaGain(Optimizer[Any]):
    """AdaGain-style meta-descent optimizer for linear prediction.

    The implementation keeps one gain per feature and adapts it from the
    correlation between the current gradient and an exponential trace of past
    gradients. Positive correlation increases a gain; negative correlation
    decreases it. The update is intentionally narrow because AdaGain is used
    here as a Step 1 public baseline, not as a deep-network optimizer.
    """

    def __init__(
        self,
        initial_step_size: float = 0.05,
        meta_step_size: float = 0.001,
        forgetting_rate: float = 0.1,
    ):
        """Initialize AdaGain.

        Args:
            initial_step_size: Initial per-feature gain
            meta_step_size: Multiplicative meta-update rate
            forgetting_rate: Interpolation rate for the gradient trace

        Raises:
            ValueError: If a scalar is not a finite non-bool real in the
                declared domain (``initial_step_size`` positive;
                ``meta_step_size`` nonnegative; ``forgetting_rate`` in
                ``[0, 1]`` and not an interior rate that narrows to a
                float32 endpoint).
        """
        self._initial_step_size = validated_float32_scalar(
            "initial_step_size", initial_step_size, positive=True
        )
        self._meta_step_size = validated_float32_scalar(
            "meta_step_size", meta_step_size, lower=0.0
        )
        self._forgetting_rate = _validated_forgetting_rate(forgetting_rate)

    def to_config(self) -> dict[str, Any]:
        """Serialize configuration to dict."""
        return {
            "type": "AdaGain",
            "initial_step_size": self._initial_step_size,
            "meta_step_size": self._meta_step_size,
            "forgetting_rate": self._forgetting_rate,
        }

    def init(self, feature_dim: int) -> AdaGainState:
        """Initialize AdaGain state."""
        feature_dim = _require_feature_dim(feature_dim)
        _preflight_adagain_resources(feature_dim)
        return AdaGainState(
            step_sizes=jnp.full(
                feature_dim, self._initial_step_size, dtype=jnp.float32
            ),
            gradient_trace=jnp.zeros(feature_dim, dtype=jnp.float32),
            bias_step_size=jnp.array(self._initial_step_size, dtype=jnp.float32),
            bias_gradient_trace=jnp.array(0.0, dtype=jnp.float32),
            meta_step_size=jnp.array(self._meta_step_size, dtype=jnp.float32),
            forgetting_rate=jnp.array(self._forgetting_rate, dtype=jnp.float32),
        )

    def update(
        self,
        state: AdaGainState,
        error: Array,
        observation: Array,
    ) -> OptimizerUpdate:
        """Compute one AdaGain linear update."""
        error = _float32_compute_input(error)
        observation = _float32_compute_input(observation)
        error_scalar = jnp.squeeze(error)
        gradient = error_scalar * observation
        bias_gradient = error_scalar

        gain_correlation = gradient * state.gradient_trace
        bias_correlation = bias_gradient * state.bias_gradient_trace

        meta_delta = _skip_zero_scale(
            self._meta_step_size, state.meta_step_size, gain_correlation
        )
        bias_meta_delta = _skip_zero_scale(
            self._meta_step_size, state.meta_step_size, bias_correlation
        )
        new_step_sizes = state.step_sizes * jnp.exp(meta_delta)
        new_bias_step_size = state.bias_step_size * jnp.exp(bias_meta_delta)
        new_step_sizes = jnp.clip(new_step_sizes, 1e-8, 1.0)
        new_bias_step_size = jnp.clip(new_bias_step_size, 1e-8, 1.0)

        weight_delta = new_step_sizes * gradient
        # Preserve the established rounding whenever error * observation is
        # representable.  If only that intermediate overflows, apply the gain
        # first so a mathematically finite AdaGain step is not discarded.
        scaled_weight_delta = (new_step_sizes * error_scalar) * observation
        weight_delta = jnp.where(jnp.isfinite(weight_delta), weight_delta, scaled_weight_delta)
        bias_delta = new_bias_step_size * bias_gradient

        trace_mix = state.forgetting_rate
        retained_scale = 1.0 - trace_mix
        new_gradient_trace = _skip_zero_scale(
            1.0 - self._forgetting_rate, retained_scale, state.gradient_trace
        ) + _skip_zero_scale(self._forgetting_rate, trace_mix, gradient)
        new_bias_gradient_trace = _skip_zero_scale(
            1.0 - self._forgetting_rate, retained_scale, state.bias_gradient_trace
        ) + _skip_zero_scale(self._forgetting_rate, trace_mix, bias_gradient)

        candidate_state = AdaGainState(
            step_sizes=new_step_sizes,
            gradient_trace=new_gradient_trace,
            bias_step_size=new_bias_step_size,
            bias_gradient_trace=new_bias_gradient_trace,
            meta_step_size=state.meta_step_size,
            forgetting_rate=state.forgetting_rate,
        )
        candidate_metrics = {
            "mean_step_size": jnp.mean(new_step_sizes),
            "min_step_size": jnp.min(new_step_sizes),
            "max_step_size": jnp.max(new_step_sizes),
        }
        previous_checked = state
        if self._forgetting_rate == 1.0 and self._meta_step_size == 0.0:
            trace_unused = (state.forgetting_rate == 1.0) & (state.meta_step_size == 0.0)
            previous_checked = state.replace(  # type: ignore[attr-defined]
                gradient_trace=jnp.where(
                    trace_unused,
                    jnp.zeros_like(state.gradient_trace),
                    state.gradient_trace,
                ),
                bias_gradient_trace=jnp.where(
                    trace_unused,
                    jnp.zeros_like(state.bias_gradient_trace),
                    state.bias_gradient_trace,
                ),
            )
        update_applied = (
            floating_tree_is_finite(previous_checked)
            & jnp.isfinite(error_scalar)
            & jnp.all(jnp.isfinite(observation))
            & jnp.all(jnp.isfinite(weight_delta))
            & jnp.isfinite(bias_delta)
            & floating_tree_is_finite(candidate_state)
            & floating_tree_is_finite(candidate_metrics)
        )
        new_state = select_transaction(update_applied, candidate_state, state)
        metrics = neutralize_metrics(update_applied, candidate_metrics)
        return OptimizerUpdate(
            weight_delta=neutralize_array(update_applied, weight_delta),
            bias_delta=neutralize_array(update_applied, bias_delta),
            new_state=new_state,
            metrics=metrics,
            update_applied=update_applied,
        )


# =============================================================================
# Adam
# =============================================================================


def _adam_weighted_square(configured_scale: float, scale: Array, value: Array) -> Array:
    """Apply the EMA weight before squaring when a finite square overflows.

    ``scale * value**2`` is the ordinary second-moment increment. A finite
    square keeps that product bitwise. When the square is outside float32,
    the exponent form applies ``scale`` before the square so a representable
    weighted moment stays finite. A result that is still outside float32
    stays non-finite and the caller rejects the update.
    """
    square = value**2
    ordinary = _skip_zero_scale(configured_scale, scale, square)
    value_mantissa, value_exponent = jnp.frexp(value)
    scale_mantissa, scale_exponent = jnp.frexp(scale)
    recovered = jnp.ldexp(
        scale_mantissa * value_mantissa**2,
        scale_exponent + 2 * value_exponent,
    )
    return jnp.where(
        jnp.isfinite(square) | ~jnp.isfinite(recovered),
        ordinary,
        recovered,
    )


def _adam_second_moment_rms(second_moment: Array, correction: Array) -> Array:
    """Return ``sqrt(moment / correction)`` without overflowing the quotient.

    Bias correction divides by ``1 - beta2**t``. On the first step that
    divisor is ``1 - beta2``, so the quotient rebuilds ``g**2`` and can
    overflow after the weighted moment itself was kept finite. A finite
    direct root stays bitwise. A still-unrepresentable root stays non-finite
    so the caller rejects the update.
    """
    direct = jnp.sqrt(second_moment / correction)
    moment_mantissa, moment_exponent = jnp.frexp(second_moment)
    correction_mantissa, correction_exponent = jnp.frexp(correction)
    exponent_delta = moment_exponent - correction_exponent
    half_exponent = jnp.floor_divide(exponent_delta, jnp.int32(2))
    odd_exponent = (exponent_delta & jnp.int32(1)) != 0
    root = jnp.sqrt(moment_mantissa / correction_mantissa)
    root = jnp.where(odd_exponent, root * jnp.sqrt(jnp.float32(2.0)), root)
    recovered = jnp.ldexp(root, half_exponent)
    return jnp.where(
        jnp.isfinite(direct) | ~jnp.isfinite(recovered),
        direct,
        recovered,
    )


class Adam(Optimizer[Any]):
    """Adam optimizer (Kingma & Ba 2014).

    Maintains per-weight first and second moment EMAs of the gradient,
    bias-corrects them at each step, and takes an effective step
    ``alpha * m_hat / (sqrt(v_hat) + eps)``.

    For the linear path (:meth:`update`), the gradient at weight ``i``
    is ``error * x_i`` and the bias gradient is ``error``.

    For the MLP path (:meth:`update_from_gradient`), the gradient is
    pre-computed by the caller (e.g. an eligibility trace or a VJP
    cotangent).  With ``error=None`` the gradient is the loss gradient
    and callers apply ``param -= step``; with ``error`` supplied the
    gradient is the prediction gradient, the returned step is the complete
    additive delta, and callers apply ``param += step``.

    With nonzero ``weight_decay``, the MLP path implements decoupled
    weight decay (AdamW; Loshchilov & Hutter 2019): the returned step
    gains a ``step_size * weight_decay * param`` term, so
    ``param - step`` equals ``(1 - step_size * weight_decay) * param``
    minus the plain Adam step -- exactly the official UPGD repository's
    Adam, which applies ``p.data.add_(p.data, alpha=-wd*lr)`` before its
    Adam step. Decay requires the caller to pass ``param``; the linear
    :meth:`update` path does not support weight decay.

    References:
    - Kingma, D.P. & Ba, J. (2014). "Adam: A Method for Stochastic
      Optimization" (arXiv: 1412.6980)
    - Loshchilov, I. & Hutter, F. (2019). "Decoupled Weight Decay
      Regularization" (arXiv: 1711.05101)

    Attributes:
        step_size: Base learning rate alpha (default 0.001)
        beta1: First moment decay (default 0.9)
        beta2: Second moment decay (default 0.999)
        eps: Numerical stability constant (default 1e-8)
        weight_decay: Decoupled weight-decay coefficient (default 0.0)
    """

    def __init__(
        self,
        step_size: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        """Initialize Adam optimizer.

        Args:
            step_size: Base learning rate alpha
            beta1: Exponential decay rate for the first moment
            beta2: Exponential decay rate for the second moment
            eps: Small constant added to the denominator
            weight_decay: Decoupled weight-decay coefficient (MLP path
                only; requires passing ``param`` when nonzero)

        Raises:
            ValueError: If a scalar is not a finite non-bool real in the
                declared domain (``step_size`` and ``eps`` positive;
                ``beta1`` / ``beta2`` in ``[0, 1)``; ``weight_decay``
                nonnegative).
        """
        self._step_size = validated_float32_scalar("step_size", step_size, positive=True)
        self._beta1 = validated_float32_scalar(
            "beta1", beta1, lower=0.0, upper=1.0, upper_inclusive=False
        )
        self._beta2 = validated_float32_scalar(
            "beta2", beta2, lower=0.0, upper=1.0, upper_inclusive=False
        )
        self._eps = validated_float32_scalar("eps", eps, positive=True)
        self._weight_decay = validated_float32_scalar(
            "weight_decay", weight_decay, lower=0.0
        )

    def to_config(self) -> dict[str, Any]:
        """Serialize configuration to dict."""
        return {
            "type": "Adam",
            "step_size": self._step_size,
            "beta1": self._beta1,
            "beta2": self._beta2,
            "eps": self._eps,
            "weight_decay": self._weight_decay,
        }

    def init(self, feature_dim: int) -> AdamState:
        """Initialize Adam state.

        Args:
            feature_dim: Dimension of weight vector

        Returns:
            Adam state with zero-initialized moments and ``t = 0``
        """
        feature_dim = _require_feature_dim(feature_dim)
        _preflight_adam_resources(feature_dim)
        return AdamState(
            m=jnp.zeros(feature_dim, dtype=jnp.float32),
            v=jnp.zeros(feature_dim, dtype=jnp.float32),
            bias_m=jnp.array(0.0, dtype=jnp.float32),
            bias_v=jnp.array(0.0, dtype=jnp.float32),
            t=jnp.array(0.0, dtype=jnp.float32),
            step_size=jnp.array(self._step_size, dtype=jnp.float32),
            beta1=jnp.array(self._beta1, dtype=jnp.float32),
            beta2=jnp.array(self._beta2, dtype=jnp.float32),
            eps=jnp.array(self._eps, dtype=jnp.float32),
        )

    def init_for_shape(self, shape: tuple[int, ...]) -> AdamParamState:
        """Initialize Adam state for arbitrary-shape parameters.

        Args:
            shape: Shape of the parameter array

        Returns:
            ``AdamParamState`` with arrays matching the given shape
        """
        _preflight_adam_param_resources(_require_shape_scalars(shape))
        return AdamParamState(
            m=jnp.zeros(shape, dtype=jnp.float32),
            v=jnp.zeros(shape, dtype=jnp.float32),
            t=jnp.array(0.0, dtype=jnp.float32),
            step_size=jnp.array(self._step_size, dtype=jnp.float32),
            beta1=jnp.array(self._beta1, dtype=jnp.float32),
            beta2=jnp.array(self._beta2, dtype=jnp.float32),
            eps=jnp.array(self._eps, dtype=jnp.float32),
        )

    def gradient_update_requires_param(self) -> bool:
        """Return whether decoupled weight decay needs the current parameter."""
        return self._weight_decay != 0.0

    def gradient_update_returns_delta(self) -> bool:
        """Error-supplied updates already contain the full additive delta."""
        return True

    def update_from_gradient(
        self,
        state: AdamParamState,
        gradient: Array,
        error: Array | None = None,
        param: Array | None = None,
    ) -> tuple[Array, AdamParamState]:
        """Return the historical unchecked pair for compatibility."""

        result = self.update_from_gradient_checked(state, gradient, error, param)
        return result.step, cast(AdamParamState, result.new_state)

    def update_from_gradient_checked(
        self,
        state: AdamParamState,
        gradient: Array,
        error: Array | None = None,
        param: Array | None = None,
    ) -> ParamOptimizerUpdate:
        """Compute Adam step from a pre-computed gradient (MLP path).

        When ``error`` is ``None``, the gradient is assumed to already
        be the loss gradient; the returned step is the descent step and
        callers apply ``param -= step`` to minimize loss.

        When ``error`` is provided, the gradient is the prediction
        gradient ``dy/dw``: the moment EMAs accumulate the loss gradient
        ``-error * gradient`` (for ``loss = 0.5 * error^2``) exactly as
        the linear :meth:`update` path does, and the returned step
        is the complete additive delta, applied with ``param += step``.
        The capability ``gradient_update_returns_delta`` distinguishes this
        from legacy error-factored steps. Momentum and decoupled decay still
        move parameters at zero error, as in the loss-gradient path.

        Args:
            state: Current per-parameter Adam state
            gradient: Pre-computed gradient (any shape matching state)
            error: Optional prediction error scalar. When provided, the
                effective gradient becomes ``-error * gradient`` (loss
                gradient direction for ``loss = 0.5 * error^2``) and the
                returned step is for ``param += step``
                application.
            param: Current parameter values; required when the optimizer
                was constructed with nonzero ``weight_decay`` so the
                decoupled decay term ``step_size * weight_decay * param``
                can be folded into the returned step.

        Returns:
            ``(step, new_state)`` -- step has the same shape as gradient

        Raises:
            ValueError: If ``weight_decay`` is nonzero and ``param`` is
                not provided.
        """
        state_shape = tuple(state.m.shape)
        if tuple(state.v.shape) != state_shape:
            raise ValueError("Adam moment shapes must match")
        _require_matching_shape("gradient", gradient, state_shape)
        if param is not None:
            _require_matching_shape("param", param, state_shape)
        if self._weight_decay != 0.0 and param is None:
            raise ValueError("nonzero weight_decay requires passing param")

        gradient = _float32_compute_input(gradient)
        if error is not None:
            error = _float32_compute_input(error)
        if param is not None:
            param = _float32_compute_input(param)
        if error is not None:
            g = -jnp.squeeze(error) * gradient
        else:
            g = gradient

        new_t = state.t + 1.0
        new_m = _skip_zero_scale(self._beta1, state.beta1, state.m) + (
            1.0 - state.beta1
        ) * g
        new_v = _skip_zero_scale(self._beta2, state.beta2, state.v) + _adam_weighted_square(
            1.0 - self._beta2, 1.0 - state.beta2, g
        )

        m_hat = new_m / (1.0 - state.beta1**new_t)
        second_rms = _adam_second_moment_rms(new_v, 1.0 - state.beta2**new_t)

        step = state.step_size * m_hat / (second_rms + state.eps)
        if self._weight_decay != 0.0 and param is not None:
            step = step + state.step_size * self._weight_decay * param
        if error is not None:
            # A complete additive delta preserves momentum/AdamW decay at
            # zero error and avoids dividing by a potentially tiny residual.
            step = -step

        candidate_state = AdamParamState(
            m=new_m,
            v=new_v,
            t=new_t,
            step_size=state.step_size,
            beta1=state.beta1,
            beta2=state.beta2,
            eps=state.eps,
        )
        error_is_finite = (
            jnp.asarray(True, dtype=jnp.bool_)
            if error is None
            else jnp.all(jnp.isfinite(error))
        )
        param_is_finite = (
            jnp.asarray(True, dtype=jnp.bool_)
            if param is None
            else jnp.all(jnp.isfinite(param))
        )
        checked_state = state.replace(  # type: ignore[attr-defined]
            m=_zero_if_disabled(self._beta1, state.beta1, state.m),
            v=_zero_if_disabled(self._beta2, state.beta2, state.v),
        )
        update_applied = (
            floating_tree_is_finite(checked_state)
            & jnp.all(jnp.isfinite(gradient))
            & error_is_finite
            & param_is_finite
            & jnp.all(jnp.isfinite(step))
            & floating_tree_is_finite(candidate_state)
        )
        return ParamOptimizerUpdate(
            step=neutralize_array(update_applied, step),
            new_state=select_transaction(update_applied, candidate_state, state),
            update_applied=update_applied,
        )

    def update(
        self,
        state: AdamState,
        error: Array,
        observation: Array,
    ) -> OptimizerUpdate:
        """Compute Adam weight update (linear path).

        The gradient of the squared-error loss
        ``L = 0.5 * (target - prediction)^2`` w.r.t. weight ``w_i`` is
        ``-error * x_i``; the gradient w.r.t. the bias is ``-error``.
        Since Adam descends along the negative gradient, the resulting
        update ``w += step`` ends up adding a positive multiple of
        ``error * x_i``.

        Args:
            state: Current Adam state
            error: Prediction error scalar
            observation: Feature vector

        Returns:
            ``OptimizerUpdate`` with weight and bias deltas and updated state
        """
        error = _float32_compute_input(error)
        observation = _float32_compute_input(observation)
        error_scalar = jnp.squeeze(error)
        # Loss gradient: -error * observation, -error
        g = -error_scalar * observation
        g_b = -error_scalar

        new_t = state.t + 1.0
        new_m = _skip_zero_scale(self._beta1, state.beta1, state.m) + (
            1.0 - state.beta1
        ) * g
        new_v = _skip_zero_scale(self._beta2, state.beta2, state.v) + _adam_weighted_square(
            1.0 - self._beta2, 1.0 - state.beta2, g
        )
        new_bias_m = (
            _skip_zero_scale(self._beta1, state.beta1, state.bias_m)
            + (1.0 - state.beta1) * g_b
        )
        new_bias_v = _skip_zero_scale(
            self._beta2, state.beta2, state.bias_v
        ) + _adam_weighted_square(1.0 - self._beta2, 1.0 - state.beta2, g_b)

        m_hat = new_m / (1.0 - state.beta1**new_t)
        second_rms = _adam_second_moment_rms(new_v, 1.0 - state.beta2**new_t)
        bias_m_hat = new_bias_m / (1.0 - state.beta1**new_t)
        bias_second_rms = _adam_second_moment_rms(new_bias_v, 1.0 - state.beta2**new_t)

        # Descent step is alpha * m_hat / (sqrt(v_hat) + eps); we apply
        # weight_delta = -descent_step so that the resulting update
        # w += weight_delta moves in the direction that reduces loss.
        weight_delta = -state.step_size * m_hat / (second_rms + state.eps)
        bias_delta = -state.step_size * bias_m_hat / (bias_second_rms + state.eps)

        candidate_state = AdamState(
            m=new_m,
            v=new_v,
            bias_m=new_bias_m,
            bias_v=new_bias_v,
            t=new_t,
            step_size=state.step_size,
            beta1=state.beta1,
            beta2=state.beta2,
            eps=state.eps,
        )
        candidate_metrics = {
            "step_size": state.step_size,
            "mean_m": _finite_mean(new_m),
            "mean_v": _finite_mean(new_v),
            "t": new_t,
        }

        checked_state = state.replace(  # type: ignore[attr-defined]
            m=_zero_if_disabled(self._beta1, state.beta1, state.m),
            v=_zero_if_disabled(self._beta2, state.beta2, state.v),
            bias_m=_zero_if_disabled(self._beta1, state.beta1, state.bias_m),
            bias_v=_zero_if_disabled(self._beta2, state.beta2, state.bias_v),
        )
        update_applied = (
            floating_tree_is_finite(checked_state)
            & jnp.isfinite(error_scalar)
            & jnp.all(jnp.isfinite(observation))
            & jnp.all(jnp.isfinite(weight_delta))
            & jnp.isfinite(bias_delta)
            & floating_tree_is_finite(candidate_state)
            & floating_tree_is_finite(candidate_metrics)
        )
        new_state = select_transaction(update_applied, candidate_state, state)
        metrics = neutralize_metrics(update_applied, candidate_metrics)

        return OptimizerUpdate(
            weight_delta=neutralize_array(update_applied, weight_delta),
            bias_delta=neutralize_array(update_applied, bias_delta),
            new_state=new_state,
            metrics=metrics,
            update_applied=update_applied,
        )


# =============================================================================
# RMSprop
# =============================================================================


class RMSprop(Optimizer[Any]):
    """RMSprop optimizer (Tieleman & Hinton 2012).

    Maintains a per-weight EMA of squared gradients and divides each
    step by ``sqrt(v) + eps``, providing per-parameter adaptive scaling
    without bias correction.

    Reference: Tieleman, T. & Hinton, G. (2012). "Lecture 6.5 --
    rmsprop: Divide the gradient by a running average of its recent
    magnitude", COURSERA: Neural Networks for Machine Learning.

    Attributes:
        step_size: Base learning rate alpha (default 0.001)
        decay: Squared-gradient EMA decay rho (default 0.99)
        eps: Numerical stability constant (default 1e-8)
    """

    def __init__(
        self,
        step_size: float = 0.001,
        decay: float = 0.99,
        eps: float = 1e-8,
    ):
        """Initialize RMSprop optimizer.

        Args:
            step_size: Base learning rate alpha
            decay: Decay rate for the squared-gradient EMA
            eps: Small constant added to the denominator

        Raises:
            ValueError: If a scalar is not a finite non-bool real in the
                declared domain (``step_size`` and ``eps`` positive;
                ``decay`` in ``[0, 1]``).
        """
        self._step_size = validated_float32_scalar("step_size", step_size, positive=True)
        self._decay = validated_float32_scalar("decay", decay, lower=0.0, upper=1.0)
        self._eps = validated_float32_scalar("eps", eps, positive=True)

    def to_config(self) -> dict[str, Any]:
        """Serialize configuration to dict."""
        return {
            "type": "RMSprop",
            "step_size": self._step_size,
            "decay": self._decay,
            "eps": self._eps,
        }

    def init(self, feature_dim: int) -> RMSpropState:
        """Initialize RMSprop state.

        Args:
            feature_dim: Dimension of weight vector

        Returns:
            RMSprop state with zero-initialized squared-gradient EMA
        """
        feature_dim = _require_feature_dim(feature_dim)
        _preflight_rmsprop_resources(feature_dim)
        return RMSpropState(
            v=jnp.zeros(feature_dim, dtype=jnp.float32),
            bias_v=jnp.array(0.0, dtype=jnp.float32),
            step_size=jnp.array(self._step_size, dtype=jnp.float32),
            decay=jnp.array(self._decay, dtype=jnp.float32),
            eps=jnp.array(self._eps, dtype=jnp.float32),
        )

    def init_for_shape(self, shape: tuple[int, ...]) -> RMSpropParamState:
        """Initialize RMSprop state for arbitrary-shape parameters.

        Args:
            shape: Shape of the parameter array

        Returns:
            ``RMSpropParamState`` with arrays matching the given shape
        """
        _preflight_optimizer_resources(
            "RMSprop",
            _require_shape_scalars(shape),
            persistent_vectors=1,
            persistent_scalars=3,
            update_vectors=11,
            update_scalars=10,
        )
        return RMSpropParamState(
            v=jnp.zeros(shape, dtype=jnp.float32),
            step_size=jnp.array(self._step_size, dtype=jnp.float32),
            decay=jnp.array(self._decay, dtype=jnp.float32),
            eps=jnp.array(self._eps, dtype=jnp.float32),
        )

    def gradient_update_returns_delta(self) -> bool:
        """Error-supplied updates already contain the full additive delta."""
        return True

    def update_from_gradient(
        self,
        state: RMSpropParamState,
        gradient: Array,
        error: Array | None = None,
    ) -> tuple[Array, RMSpropParamState]:
        """Return the historical unchecked pair for compatibility."""

        result = self.update_from_gradient_checked(state, gradient, error)
        return result.step, cast(RMSpropParamState, result.new_state)

    def update_from_gradient_checked(
        self,
        state: RMSpropParamState,
        gradient: Array,
        error: Array | None = None,
    ) -> ParamOptimizerUpdate:
        """Compute RMSprop step from a pre-computed gradient (MLP path).

        When ``error`` is ``None``, the gradient is used as-is (already a
        loss gradient); the returned step is the descent step and callers
        apply ``param -= step``.

        When ``error`` is supplied, the gradient is the prediction
        gradient ``dy/dw``: the squared-gradient EMA accumulates the loss
        gradient ``-error * gradient`` (for ``loss = 0.5 * error^2``), and
        the returned step is the complete additive delta, applied with
        ``param += step``. No division by the prediction error is needed.

        Args:
            state: Current per-parameter RMSprop state
            gradient: Pre-computed gradient (any shape matching state)
            error: Optional prediction error scalar. When provided, the
                returned step is for ``param += step`` application.

        Returns:
            ``(step, new_state)`` -- step has the same shape as gradient
        """
        _require_matching_shape("gradient", gradient, tuple(state.v.shape))
        gradient = _float32_compute_input(gradient)
        if error is not None:
            error = _float32_compute_input(error)
            g = -jnp.squeeze(error) * gradient
        else:
            g = gradient

        new_v = _skip_zero_scale(self._decay, state.decay, state.v) + _weighted_square(
            1.0 - self._decay, 1.0 - state.decay, g
        )
        step = state.step_size * g / (jnp.sqrt(new_v) + state.eps)
        if error is not None:
            step = -step

        candidate_state = RMSpropParamState(
            v=new_v,
            step_size=state.step_size,
            decay=state.decay,
            eps=state.eps,
        )
        error_is_finite = (
            jnp.asarray(True, dtype=jnp.bool_)
            if error is None
            else jnp.all(jnp.isfinite(error))
        )
        checked_state = state.replace(  # type: ignore[attr-defined]
            v=_zero_if_disabled(self._decay, state.decay, state.v)
        )
        update_applied = (
            floating_tree_is_finite(checked_state)
            & jnp.all(jnp.isfinite(gradient))
            & error_is_finite
            & jnp.all(jnp.isfinite(step))
            & floating_tree_is_finite(candidate_state)
        )
        return ParamOptimizerUpdate(
            step=neutralize_array(update_applied, step),
            new_state=select_transaction(update_applied, candidate_state, state),
            update_applied=update_applied,
        )

    def update(
        self,
        state: RMSpropState,
        error: Array,
        observation: Array,
    ) -> OptimizerUpdate:
        """Compute RMSprop weight update (linear path).

        The squared-error loss gradient w.r.t. weight ``i`` is
        ``-error * x_i`` and w.r.t. the bias is ``-error``. The descent
        step is ``alpha * g / (sqrt(v) + eps)``; the returned weight
        delta is the negative of that descent step so that ``w += delta``
        moves in the loss-reducing direction.

        Args:
            state: Current RMSprop state
            error: Prediction error scalar
            observation: Feature vector

        Returns:
            ``OptimizerUpdate`` with weight and bias deltas and updated state
        """
        error = _float32_compute_input(error)
        observation = _float32_compute_input(observation)
        error_scalar = jnp.squeeze(error)
        g = -error_scalar * observation
        g_b = -error_scalar

        new_v = _skip_zero_scale(self._decay, state.decay, state.v) + _weighted_square(
            1.0 - self._decay, 1.0 - state.decay, g
        )
        new_bias_v = _skip_zero_scale(
            self._decay, state.decay, state.bias_v
        ) + _weighted_square(1.0 - self._decay, 1.0 - state.decay, g_b)

        weight_delta = -state.step_size * g / (jnp.sqrt(new_v) + state.eps)
        bias_delta = -state.step_size * g_b / (jnp.sqrt(new_bias_v) + state.eps)

        candidate_state = RMSpropState(
            v=new_v,
            bias_v=new_bias_v,
            step_size=state.step_size,
            decay=state.decay,
            eps=state.eps,
        )
        candidate_metrics = {
            "step_size": state.step_size,
            "mean_v": _finite_mean(new_v),
        }

        checked_state = state.replace(  # type: ignore[attr-defined]
            v=_zero_if_disabled(self._decay, state.decay, state.v),
            bias_v=_zero_if_disabled(self._decay, state.decay, state.bias_v),
        )
        update_applied = (
            floating_tree_is_finite(checked_state)
            & jnp.isfinite(error_scalar)
            & jnp.all(jnp.isfinite(observation))
            & jnp.all(jnp.isfinite(weight_delta))
            & jnp.isfinite(bias_delta)
            & floating_tree_is_finite(candidate_state)
            & floating_tree_is_finite(candidate_metrics)
        )
        new_state = select_transaction(update_applied, candidate_state, state)
        metrics = neutralize_metrics(update_applied, candidate_metrics)

        return OptimizerUpdate(
            weight_delta=neutralize_array(update_applied, weight_delta),
            bias_delta=neutralize_array(update_applied, bias_delta),
            new_state=new_state,
            metrics=metrics,
            update_applied=update_applied,
        )


# =============================================================================
# NADALINE
# =============================================================================


def _nadaline_weighted_square(configured_scale: float, scale: Array, value: Array) -> Array:
    """Apply the EMA weight before squaring when a finite square overflows.

    ``scale * value**2`` is the ordinary feature-scale increment. A finite
    square keeps that product bitwise. When the square is outside float32,
    the exponent form applies ``scale`` before the square so a representable
    weighted moment stays finite. A result that is still outside float32
    stays non-finite and the caller rejects the update.
    """
    square = value**2
    ordinary = _skip_zero_scale(configured_scale, scale, square)
    value_mantissa, value_exponent = jnp.frexp(value)
    scale_mantissa, scale_exponent = jnp.frexp(scale)
    recovered = jnp.ldexp(
        scale_mantissa * value_mantissa**2,
        scale_exponent + 2 * value_exponent,
    )
    return jnp.where(
        jnp.isfinite(square) | ~jnp.isfinite(recovered),
        ordinary,
        recovered,
    )


class NADALINE(Optimizer[Any]):
    """NADALINE optimizer -- Normalized ADAptive LINear Element (Sutton 1988b).

    Per-feature normalized LMS: each weight ``w_i`` is updated by
    ``alpha * error * x_i / max(eps, EMA(x_i^2))``. This compensates for
    features with very different scales and makes the effective step
    size for each weight roughly invariant to the magnitude of its
    feature. The bias term is updated with plain LMS (no normalization
    since the bias "feature" is constant 1).

    Attributes:
        step_size: Base learning rate alpha (default 0.01)
        decay: EMA decay rate for ``E[x_i^2]`` (default 0.99)
        eps: Floor for the denominator (default 1e-8)
    """

    def __init__(
        self,
        step_size: float = 0.01,
        decay: float = 0.99,
        eps: float = 1e-8,
    ):
        """Initialize NADALINE optimizer.

        Args:
            step_size: Base learning rate alpha
            decay: EMA decay rate for the per-feature second moment
            eps: Floor on the denominator to avoid division by zero

        Raises:
            ValueError: If a scalar is not a finite non-bool real in the
                declared domain (``step_size`` and ``eps`` positive;
                ``decay`` in ``[0, 1]``).
        """
        self._step_size = validated_float32_scalar("step_size", step_size, positive=True)
        self._decay = validated_float32_scalar("decay", decay, lower=0.0, upper=1.0)
        self._eps = validated_float32_scalar("eps", eps, positive=True)

    def to_config(self) -> dict[str, Any]:
        """Serialize configuration to dict."""
        return {
            "type": "NADALINE",
            "step_size": self._step_size,
            "decay": self._decay,
            "eps": self._eps,
        }

    def init(self, feature_dim: int) -> NadalineState:
        """Initialize NADALINE state.

        Args:
            feature_dim: Dimension of weight vector

        Returns:
            NADALINE state with zero-initialized second-moment EMA
        """
        feature_dim = _require_feature_dim(feature_dim)
        _preflight_nadaline_resources(feature_dim)
        return NadalineState(
            feature_second_moment=jnp.zeros(feature_dim, dtype=jnp.float32),
            step_size=jnp.array(self._step_size, dtype=jnp.float32),
            decay=jnp.array(self._decay, dtype=jnp.float32),
            eps=jnp.array(self._eps, dtype=jnp.float32),
        )

    def update(
        self,
        state: NadalineState,
        error: Array,
        observation: Array,
    ) -> OptimizerUpdate:
        """Compute NADALINE weight update.

        Update rule:

        1. ``E[x_i^2] <- decay * E[x_i^2] + (1 - decay) * x_i^2``
        2. ``w_i += alpha * error * x_i / max(eps, E[x_i^2])``
        3. ``b += alpha * error`` (plain LMS for bias)

        Args:
            state: Current NADALINE state
            error: Prediction error scalar
            observation: Feature vector

        Returns:
            ``OptimizerUpdate`` with normalized weight delta and unnormalized
            bias delta.
        """
        error = _float32_compute_input(error)
        observation = _float32_compute_input(observation)
        error_scalar = jnp.squeeze(error)
        new_second_moment = _skip_zero_scale(
            self._decay, state.decay, state.feature_second_moment
        ) + _nadaline_weighted_square(1.0 - self._decay, 1.0 - state.decay, observation)

        denom = jnp.maximum(state.eps, new_second_moment)
        weight_delta = state.step_size * error_scalar * observation / denom

        # Bias uses plain LMS -- no normalization (x_b == 1).
        bias_delta = state.step_size * error_scalar

        candidate_state = NadalineState(
            feature_second_moment=new_second_moment,
            step_size=state.step_size,
            decay=state.decay,
            eps=state.eps,
        )
        candidate_metrics = {
            "step_size": state.step_size,
            "mean_second_moment": _finite_mean(new_second_moment),
            "mean_denom": _finite_mean(denom),
        }

        checked_state = state.replace(  # type: ignore[attr-defined]
            feature_second_moment=_zero_if_disabled(
                self._decay, state.decay, state.feature_second_moment
            ),
        )
        update_applied = (
            floating_tree_is_finite(checked_state)
            & jnp.isfinite(error_scalar)
            & jnp.all(jnp.isfinite(observation))
            & jnp.all(jnp.isfinite(weight_delta))
            & jnp.isfinite(bias_delta)
            & floating_tree_is_finite(candidate_state)
            & floating_tree_is_finite(candidate_metrics)
        )
        new_state = select_transaction(update_applied, candidate_state, state)
        metrics = neutralize_metrics(update_applied, candidate_metrics)

        return OptimizerUpdate(
            weight_delta=neutralize_array(update_applied, weight_delta),
            bias_delta=neutralize_array(update_applied, bias_delta),
            new_state=new_state,
            metrics=metrics,
            update_applied=update_applied,
        )
