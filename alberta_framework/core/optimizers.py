"""Optimizers for continual learning.

Implements LMS (fixed step-size baseline), IDBD (meta-learned step-sizes),
Autostep (tuning-free step-size adaptation), and ObGD (observation-bounded)
for the Alberta Plan.

Also provides the ``Bounder`` ABC for decoupled update bounding (e.g. ObGDBounding).

References:
- Sutton 1992, "Adapting Bias by Gradient Descent: An Incremental
  Version of Delta-Bar-Delta"
- Mahmood et al. 2012, "Tuning-free step-size adaptation"
- Elsayed et al. 2024, "Streaming Deep Reinforcement Learning Finally Works"
"""

import operator
from abc import ABC, abstractmethod
from math import log, prod
from typing import TYPE_CHECKING, Any, SupportsIndex, cast

import chex
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import Bool, Float

from alberta_framework.core._float32_scalars import (
    validated_float32_scalar,
    validated_float32_scalar_with_ratio,
)
from alberta_framework.core.types import (
    AutostepGTDLambdaState,
    AutostepParamState,
    AutostepState,
    AutoTDIDBDState,
    IDBDParamState,
    IDBDState,
    LMSState,
    ObGDState,
    TDIDBDState,
    finite_float32_log,
)
from alberta_framework.core.update_safety import (
    floating_tree_is_finite,
    neutralize_array,
    neutralize_metrics,
    select_transaction,
    zero_if_collapsed_infinity,
)

if TYPE_CHECKING:
    from alberta_framework.core.baseline_optimizers import (
        AdaGainState,
        AdamState,
        NadalineState,
        RMSpropState,
    )


def _require_exact_str(name: object, value: object) -> str:
    if type(name) is not str:
        raise ValueError("name must be an exact string")
    if type(value) is not str:
        raise ValueError(f"{name} must be an exact string")
    return value

def _skip_zero_scale(scale: Array, value: Array) -> Array:
    """Return 0 when ``scale`` is 0 so IEEE ``0 * inf`` does not become NaN."""
    return jnp.where(scale == 0.0, jnp.zeros_like(value), scale * value)


def _finite_three_factor_product(first: Array, second: Array, third: Array) -> Array:
    """Compute ``first * second * third`` without premature overflow/underflow.

    The direct left-to-right product is kept bit-for-bit whenever it is a
    normal finite float32 (or any factor is non-finite, so NaN/inf
    propagation is untouched). A zero factor beside only finite factors
    yields exact zero before any product is formed; a zero beside an
    inf/NaN factor keeps the IEEE result (NaN), so a genuinely invalid
    update is not masked. Only when finite nonzero factors overflow or flush
    to a subnormal in the direct ordering is the product recomputed from
    frexp mantissas with the summed exponent applied in bounded ldexp
    steps, so a representable product is recovered instead of collapsing
    to inf or zero.
    """
    zero_mask = (first == 0.0) | (second == 0.0) | (third == 0.0)
    finite_zero_mask = (
        zero_mask & jnp.isfinite(first) & jnp.isfinite(second) & jnp.isfinite(third)
    )
    safe_first = jnp.where(finite_zero_mask, jnp.zeros_like(first), first)
    safe_second = jnp.where(finite_zero_mask, jnp.zeros_like(second), second)
    safe_third = jnp.where(finite_zero_mask, jnp.zeros_like(third), third)
    direct = (safe_first * safe_second) * safe_third
    min_normal = jnp.asarray(2.0**-126, dtype=jnp.float32)
    needs_rescale = (
        (~finite_zero_mask)
        & jnp.isfinite(safe_first)
        & jnp.isfinite(safe_second)
        & jnp.isfinite(safe_third)
        & ((~jnp.isfinite(direct)) | (jnp.abs(direct) < min_normal))
    )

    def _rescale() -> Array:
        m_a, e_a = jnp.frexp(safe_first)
        m_b, e_b = jnp.frexp(safe_second)
        m_c, e_c = jnp.frexp(safe_third)
        prod_m = (m_a * m_b) * m_c
        total_e = e_a.astype(jnp.int32) + e_b.astype(jnp.int32) + e_c.astype(jnp.int32)
        step1 = jnp.clip(total_e, -126, 127)
        rem1 = total_e - step1
        step2 = jnp.clip(rem1, -126, 127)
        rem2 = rem1 - step2
        scaled = jnp.ldexp(jnp.ldexp(jnp.ldexp(prod_m, step1), step2), rem2)
        return jnp.where(needs_rescale, scaled, direct)

    return jnp.where(
        finite_zero_mask,
        jnp.zeros_like(direct),
        jax.lax.cond(jnp.any(needs_rescale), _rescale, lambda: direct),
    )


def _finite_scaled_square(scale: Array, value: Array) -> Array:
    """Compute ``scale * value**2`` without premature overflow/underflow.

    Same contract as :func:`_finite_three_factor_product`: the direct
    ``scale * (value * value)`` grouping is kept bit-for-bit for normal
    finite results, a zero factor beside a finite partner yields exact
    zero (a zero beside inf/NaN keeps the IEEE NaN), and only a finite
    nonzero pair whose square overflows or flushes is recomputed from
    frexp mantissas.
    """
    zero_mask = (scale == 0.0) | (value == 0.0)
    finite_zero_mask = zero_mask & jnp.isfinite(scale) & jnp.isfinite(value)
    safe_scale = jnp.where(finite_zero_mask, jnp.zeros_like(scale), scale)
    safe_value = jnp.where(finite_zero_mask, jnp.zeros_like(value), value)
    direct = safe_scale * (safe_value * safe_value)
    min_normal = jnp.asarray(2.0**-126, dtype=jnp.float32)
    needs_rescale = (
        (~finite_zero_mask)
        & jnp.isfinite(safe_scale)
        & jnp.isfinite(safe_value)
        & ((~jnp.isfinite(direct)) | (jnp.abs(direct) < min_normal))
    )

    def _rescale() -> Array:
        m_s, e_s = jnp.frexp(safe_scale)
        m_v, e_v = jnp.frexp(safe_value)
        prod_m = (m_s * m_v) * m_v
        total_e = e_s.astype(jnp.int32) + 2 * e_v.astype(jnp.int32)
        step1 = jnp.clip(total_e, -126, 127)
        rem1 = total_e - step1
        step2 = jnp.clip(rem1, -126, 127)
        rem2 = rem1 - step2
        scaled = jnp.ldexp(jnp.ldexp(jnp.ldexp(prod_m, step1), step2), rem2)
        return jnp.where(needs_rescale, scaled, direct)

    return jnp.where(
        finite_zero_mask,
        jnp.zeros_like(direct),
        jax.lax.cond(jnp.any(needs_rescale), _rescale, lambda: direct),
    )


def _finite_scaled_square_over(scale: Array, value: Array, divisor: Array) -> Array:
    """Compute ``scale * value**2 / divisor`` without premature overflow.

    Folding the divisor into the frexp rescale (rather than multiplying a
    recovered square by ``1 / divisor`` afterwards) recovers scales whose
    square alone overflows but whose quotient is representable -- e.g.
    ``scale=1, value=1e30, divisor=1e30`` gives ``1e30``, where the square
    first collapses to inf. Same contract as
    :func:`_finite_scaled_square`: the direct grouping is kept for normal
    finite results, an all-finite zero yields exact zero, and non-finite
    propagation is untouched.
    """
    zero_mask = (scale == 0.0) | (value == 0.0)
    finite_zero_mask = (
        zero_mask
        & jnp.isfinite(scale)
        & jnp.isfinite(value)
        & jnp.isfinite(divisor)
        & (divisor != 0.0)
    )
    safe_scale = jnp.where(finite_zero_mask, jnp.zeros_like(scale), scale)
    safe_value = jnp.where(finite_zero_mask, jnp.zeros_like(value), value)
    direct = (safe_scale * (safe_value * safe_value)) / divisor
    min_normal = jnp.asarray(2.0**-126, dtype=jnp.float32)
    needs_rescale = (
        (~finite_zero_mask)
        & jnp.isfinite(safe_scale)
        & jnp.isfinite(safe_value)
        & jnp.isfinite(divisor)
        & (divisor != 0.0)
        & ((~jnp.isfinite(direct)) | (jnp.abs(direct) < min_normal))
    )

    def _rescale() -> Array:
        m_s, e_s = jnp.frexp(safe_scale)
        m_v, e_v = jnp.frexp(safe_value)
        m_d, e_d = jnp.frexp(divisor)
        prod_m = ((m_s * m_v) * m_v) / m_d
        total_e = (
            e_s.astype(jnp.int32)
            + 2 * e_v.astype(jnp.int32)
            - e_d.astype(jnp.int32)
        )
        step1 = jnp.clip(total_e, -126, 127)
        rem1 = total_e - step1
        step2 = jnp.clip(rem1, -126, 127)
        rem2 = rem1 - step2
        scaled = jnp.ldexp(jnp.ldexp(jnp.ldexp(prod_m, step1), step2), rem2)
        return jnp.where(needs_rescale, scaled, direct)

    return jnp.where(
        finite_zero_mask,
        jnp.zeros_like(direct),
        jax.lax.cond(jnp.any(needs_rescale), _rescale, lambda: direct),
    )


_INT32_MAX = 2**31 - 1
_ACTUAL_INT_TYPES = frozenset({int, *(np.dtype(code).type for code in "bBhHiIlLqQpP")})


def _require_int32(name: str, value: object, *, minimum: int, maximum: int = _INT32_MAX) -> int:
    actual_type = type(value)
    if not any(actual_type is allowed_type for allowed_type in _ACTUAL_INT_TYPES):
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    canonical = operator.index(cast(SupportsIndex, value))
    if not minimum <= canonical <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return canonical


def _require_shape(shape: object) -> tuple[int, ...]:
    if type(shape) is not tuple:
        raise ValueError("shape must be an actual tuple")
    return tuple(_require_int32(f"shape[{i}]", s, minimum=1) for i, s in enumerate(shape))


def _require_float32_state(name: str, scalar_count: int) -> None:
    if scalar_count > _INT32_MAX:
        raise ValueError(f"{name} scalar count must fit signed int32")
    if 4 * scalar_count > _INT32_MAX:
        raise ValueError(f"{name} byte count must fit signed int32")


def _require_float32_update_working_set(name: str, scalar_count: int) -> None:
    """Reject simultaneous update tensors this optimizer cannot name."""

    _require_float32_state(name, scalar_count)


def _shape_size(shape: tuple[int, ...]) -> int:
    return prod(shape, start=1)


def _validated_idbd_step_size(
    name: str,
    value: object,
    *,
    positive: bool = False,
) -> float:
    """Validate an IDBD rate without silently erasing a positive host value."""
    stored, numerator, _ = validated_float32_scalar_with_ratio(
        name,
        value,
        positive=positive,
        lower=None if positive else 0.0,
    )
    narrowed = float(np.float32(stored))
    if numerator != 0 and narrowed == 0.0:
        raise ValueError(f"{name} must remain nonzero once narrowed to float32")
    return stored


def _finite_idbd_log_step_size(value: float) -> Array:
    """Keep the float32 log finite when an accepted step size is subnormal."""
    direct = jnp.log(jnp.asarray(value, dtype=jnp.float32))
    stable = jnp.asarray(log(float(np.float32(value))), dtype=jnp.float32)
    return jnp.where(jnp.isfinite(direct), direct, stable)


# =============================================================================
# Bounder ABC
# =============================================================================


class Bounder(ABC):
    """Base class for update bounding strategies.

    A bounder takes the proposed per-parameter step arrays from an optimizer
    and optionally scales them down to prevent overshooting.
    """

    @abstractmethod
    def to_config(self) -> dict[str, Any]:
        """Serialize bounding configuration to dict."""
        ...

    @abstractmethod
    def bound(
        self,
        steps: tuple[Array, ...],
        error: Array,
        params: tuple[Array, ...],
    ) -> tuple[tuple[Array, ...], Array]:
        """Bound proposed update steps.

        Args:
            steps: Per-parameter step arrays from the optimizer
            error: Prediction error scalar
            params: Current parameter values (needed by some bounders like AGC)

        Returns:
            ``(bounded_steps, metric)`` where metric is a scalar for reporting
            (e.g., scale factor for ObGD, mean clip ratio for AGC)
        """
        ...


def _subnormal_significand(value: Array) -> Array:
    """Return the integer significand of a positive float32 subnormal, or zero."""
    if value.dtype != jnp.float32:
        return jnp.asarray(0, dtype=jnp.uint32)
    # Comparisons and frexp can both flush subnormals to zero. The unsigned
    # bit range below the first normal excludes all negative values.
    bits = jax.lax.bitcast_convert_type(value, jnp.uint32)
    return jnp.where(bits < 0x00800000, bits, jnp.uint32(0))


def _obgd_parameter_parts(value: Array, dtype: np.dtype[Any]) -> tuple[Array, Array]:
    """Split an ObGD parameter before promotion can flush its float32 significand."""
    # A float32 subnormal is exactly its integer significand times 2**-149.
    significand = _subnormal_significand(value)
    subnormal = significand != 0
    promoted = jnp.where(subnormal, significand.astype(dtype), jnp.asarray(value, dtype=dtype))
    mantissa, exponent = jnp.frexp(promoted)
    return mantissa, exponent - jnp.where(subnormal, 149, 0)


def _factored_obgd_scale(
    values: tuple[Array, ...],
    delta_bar: Array,
    kappa: Array,
    alpha: Array,
    *,
    dtype: np.dtype[Any],
) -> tuple[Array, Array, Array]:
    """Return the effective step size in parts, and the diagnostic bound.

    Compute alpha / max(1, alpha * kappa * delta_bar * L1(values)).
    Rescale by a power of two before summing so an overflowing L1 norm
    never enters the quotient. Dividing by the largest value directly
    could flush its reciprocal to zero.
    """
    # frexp can turn a weak float64 scalar into a strong float64 under
    # enable_x64. Resolve promotion as in the direct branch before splitting.
    values = tuple(jnp.asarray(value, dtype=dtype) for value in values)
    delta_bar = jnp.asarray(delta_bar, dtype=dtype)
    peak = jnp.zeros_like(alpha, dtype=dtype)
    for value in values:
        if value.size:
            peak = jnp.maximum(peak, jnp.max(jnp.abs(value)))
    _, peak_exp = jnp.frexp(peak)
    # Keep the largest scaled value below four. Even at float32 max
    # this only needs a normal power of two (2**-126).
    shift = peak_exp - 2
    scaled_total = jnp.zeros_like(peak)
    for value in values:
        scaled_total = scaled_total + jnp.sum(jnp.ldexp(jnp.abs(value), -shift))

    total_mant, total_exp = jnp.frexp(scaled_total)
    kappa_mant, kappa_exp = _obgd_parameter_parts(kappa, dtype)
    delta_mant, delta_exp = jnp.frexp(delta_bar)
    denominator = kappa_mant * delta_mant * total_mant
    exponent = kappa_exp + delta_exp + total_exp + shift
    alpha_mant, alpha_exp = _obgd_parameter_parts(alpha, dtype)
    bound = jnp.ldexp(alpha_mant * denominator, alpha_exp + exponent)

    # An overflowing sum can still give M <= 1 when alpha and kappa are
    # small. In that case the original step size is the upper limit.
    mantissa = jnp.where(bound > 1.0, 1.0 / denominator, alpha_mant)
    scale_exp = jnp.where(bound > 1.0, -exponent, alpha_exp)
    return mantissa, scale_exp, bound


def _apply_factored_scale(step: Array, mantissa: Array, exponent: Array) -> Array:
    """Combine exponents before restoring the step, even if the scale is subnormal."""
    step_mant, step_exp = jnp.frexp(jnp.asarray(step, dtype=mantissa.dtype))
    return jnp.ldexp(step_mant * mantissa, step_exp + exponent)


def _apply_obgd_bound(
    steps: tuple[Array, ...],
    error: Array,
    kappa: float,
) -> tuple[tuple[Array, ...], Array]:
    """Apply the ObGD global bounding formula. Returns (bounded_steps, scale)."""
    error_scalar = jnp.squeeze(error)
    total_step = jnp.array(0.0)
    for s in steps:
        total_step = total_step + jnp.sum(jnp.abs(s))
    delta_bar = jnp.maximum(jnp.abs(error_scalar), 1.0)
    kappa_arr = jnp.asarray(kappa, dtype=total_step.dtype)
    direct_bound = _skip_zero_scale(kappa_arr, delta_bar * total_step)
    rearranged_bound = jnp.where(
        jnp.isfinite(kappa_arr * delta_bar),
        _skip_zero_scale(kappa_arr * delta_bar, total_step),
        _skip_zero_scale(kappa_arr * total_step, delta_bar),
    )
    bound = jnp.where(jnp.isfinite(direct_bound), direct_bound, rearranged_bound)
    scale = 1.0 / jnp.maximum(bound, 1.0)
    collapsed = scale == 0
    recover = (
        ((collapsed & (kappa_arr > 0)) | (_subnormal_significand(kappa_arr) != 0))
        & jnp.isfinite(error_scalar)
        & jnp.isfinite(kappa_arr)
    )
    for step in steps:
        recover = recover & jnp.all(jnp.isfinite(step))

    def factored() -> tuple[tuple[Array, ...], Array]:
        mantissa, exponent, _ = _factored_obgd_scale(
            steps, delta_bar, kappa_arr, jnp.ones_like(scale), dtype=scale.dtype
        )
        bounded = tuple(_apply_factored_scale(step, mantissa, exponent) for step in steps)
        return bounded, jnp.ldexp(mantissa, exponent)

    def direct() -> tuple[tuple[Array, ...], Array]:
        return (
            tuple(zero_if_collapsed_infinity(scale * step, step, collapsed) for step in steps),
            scale,
        )

    bounded_steps, effective_scale = jax.lax.cond(recover, factored, direct)
    return bounded_steps, effective_scale


class ObGDBounding(Bounder):
    """ObGD-style global update bounding (Elsayed et al. 2024).

    Computes a global bounding factor from the L1 norm of all proposed
    steps and the error magnitude, then uniformly scales all steps down
    if the combined update would be too large.

    For LMS with a single scalar step-size ``alpha``:
    ``total_step = alpha * z_sum``, giving
    ``M = alpha * kappa * max(|error|, 1) * z_sum`` -- identical to
    the original Elsayed et al. 2024 formula.

    Attributes:
        kappa: Bounding sensitivity parameter (higher = more conservative)
    """

    def __init__(self, kappa: float = 2.0):
        self._kappa = kappa

    def to_config(self) -> dict[str, Any]:
        """Serialize configuration to dict."""
        return {"type": "ObGDBounding", "kappa": self._kappa}

    def bound(
        self,
        steps: tuple[Array, ...],
        error: Array,
        params: tuple[Array, ...],
    ) -> tuple[tuple[Array, ...], Array]:
        """Bound proposed steps using ObGD formula.

        Args:
            steps: Per-parameter step arrays
            error: Prediction error scalar
            params: Current parameter values (unused by ObGD)

        Returns:
            ``(bounded_steps, scale)`` where scale is the bounding factor
        """
        del params  # ObGD bounds based on step/error magnitude only
        return _apply_obgd_bound(steps, error, self._kappa)


def _unitwise_power_of_two_norm_parts(
    x: Array, axes: tuple[int, ...]
) -> tuple[Array, Array, Array]:
    """Return an L2 norm and its exactly rescaled inputs without reciprocal flush."""
    maximum = jnp.max(jnp.abs(x), axis=axes, keepdims=True)
    _, exponent = jnp.frexp(maximum)
    safe_exponent = jnp.where(jnp.isfinite(maximum) & (maximum > 0.0), exponent, 0)
    scaled = jnp.ldexp(x, -safe_exponent)
    scaled_norm = jnp.sqrt(jnp.sum(scaled * scaled, axis=axes, keepdims=True))
    return jnp.ldexp(scaled_norm, safe_exponent), scaled, scaled_norm


def _unitwise_norm(x: Array) -> Array:
    """Compute unit-wise L2 norm.

    For 2D+ arrays (weight matrices laid out ``(fan_out, fan_in)`` throughout
    this framework, so each row is one output unit's incoming weights): L2
    norm over all axes except the first, with keepdims for broadcasting.
    For 1D arrays (biases): absolute value per element.
    For scalars: absolute value.
    """
    if x.ndim >= 2:
        axes = tuple(range(1, x.ndim))
        direct = jnp.sqrt(jnp.sum(x * x, axis=axes, keepdims=True))
        stable, _, _ = _unitwise_power_of_two_norm_parts(x, axes)
        reduction_only_overflow = ~jnp.isfinite(direct) & jnp.all(
            jnp.isfinite(x), axis=axes, keepdims=True
        )
        return jnp.where(reduction_only_overflow, stable, direct)
    return jnp.abs(x)


def _tuple_root_mean_square(values: tuple[Array, ...], epsilon: float) -> Array:
    """Return one RMS across parameter arrays without finite reduction overflow."""
    sum_squares = jnp.asarray(0.0, dtype=jnp.float32)
    count = 0
    scale = jnp.asarray(0.0, dtype=jnp.float32)
    all_finite = jnp.asarray(True)
    for value in values:
        sum_squares = sum_squares + jnp.sum(value * value)
        count += value.size
        scale = jnp.maximum(scale, jnp.max(jnp.abs(value)))
        all_finite = all_finite & jnp.all(jnp.isfinite(value))
    denominator = jnp.maximum(jnp.asarray(count, dtype=jnp.float32), 1.0)
    direct = jnp.sqrt(sum_squares / denominator + epsilon)
    _, exponent = jnp.frexp(scale)
    safe_exponent = jnp.where(jnp.isfinite(scale) & (scale > 0.0), exponent, 0)
    normalized_sum_squares = jnp.asarray(0.0, dtype=jnp.float32)
    for value in values:
        normalized = jnp.ldexp(value, -safe_exponent)
        normalized_sum_squares = normalized_sum_squares + jnp.sum(
            normalized * normalized
        )
    scaled_epsilon = jnp.ldexp(
        jnp.asarray(epsilon, dtype=jnp.float32), -2 * safe_exponent
    )
    stable = jnp.ldexp(
        jnp.sqrt(normalized_sum_squares / denominator + scaled_epsilon),
        safe_exponent,
    )
    reduction_only_overflow = ~jnp.isfinite(direct) & all_finite
    return jnp.where(reduction_only_overflow, stable, direct)


def _rescaled_sum_parts(terms: Array, extra_term: Array) -> tuple[Array, Array]:
    """Return ``(scaled_sum, shift)`` with ``sum(terms) + extra_term`` recovered.

    ``scaled_sum`` is the sum after every term is scaled by ``2**-shift``;
    the true sum is ``ldexp(scaled_sum, shift)``. Terms are assumed finite.
    The shift leaves headroom for the reduction, so the scaled sum stays
    finite even when the direct sum overflows through cancellation.
    """
    peak = jnp.maximum(jnp.max(jnp.abs(terms)), jnp.abs(extra_term))
    _, exponent = jnp.frexp(jnp.where(peak > 0.0, peak, jnp.ones_like(peak)))
    headroom = max(terms.shape[0], 0).bit_length() + 2
    shift = exponent.astype(jnp.int32) + headroom
    scaled_sum = jnp.sum(jnp.ldexp(terms, -shift)) + jnp.ldexp(extra_term, -shift)
    return scaled_sum, shift


def _effective_step_log_normalization(
    log_step_sizes: Array,
    feature_diff: Array,
    eligibility_traces: Array,
    bias_log_step_size: Array,
    bias_feature_diff: Array,
    bias_eligibility_trace: Array,
) -> Array:
    """Return ``log(max(M, 1))`` for the AutoTDIDBD effective step size ``M``.

    ``M = -sum(alpha_i * fd_i * e_i) - alpha_bias * fd_bias * e_bias``.
    The direct sum is kept bit-for-bit whenever it is finite. When finite
    terms cancel through an overflowing partial sum (or a term itself
    overflows), ``M`` is recovered in scaled space and its logarithm is
    formed as ``shift * ln2 + log(-scaled_sum)`` so a genuinely huge
    ``M`` still yields a finite normalization instead of collapsing every
    log step size to the clip floor.
    """
    terms = _finite_three_factor_product(
        jnp.exp(log_step_sizes), feature_diff, eligibility_traces
    )
    bias_term = _finite_three_factor_product(
        jnp.exp(bias_log_step_size), bias_feature_diff, bias_eligibility_trace
    )
    direct = -jnp.sum(terms) - bias_term
    direct_log = jnp.log(jnp.maximum(direct, 1.0))
    can_recover = (
        ~jnp.isfinite(direct)
        & jnp.all(jnp.isfinite(log_step_sizes))
        & jnp.all(jnp.isfinite(feature_diff))
        & jnp.all(jnp.isfinite(eligibility_traces))
        & jnp.isfinite(bias_log_step_size)
        & jnp.isfinite(bias_feature_diff)
        & jnp.isfinite(bias_eligibility_trace)
    )

    def _recover() -> Array:
        # Factor exp(max log step size) out of every term so no exponential
        # overflows: M = exp(peak_log) * S with S the scaled signed sum.
        peak_log = jnp.maximum(jnp.max(log_step_sizes), bias_log_step_size)
        scaled_terms = _finite_three_factor_product(
            jnp.exp(log_step_sizes - peak_log), feature_diff, eligibility_traces
        )
        scaled_bias_term = _finite_three_factor_product(
            jnp.exp(bias_log_step_size - peak_log),
            bias_feature_diff,
            bias_eligibility_trace,
        )
        scaled_sum, shift = _rescaled_sum_parts(scaled_terms, scaled_bias_term)
        ln2 = jnp.asarray(0.6931471805599453, dtype=jnp.float32)
        log_m = peak_log + shift.astype(jnp.float32) * ln2 + jnp.log(-scaled_sum)
        return jnp.where(scaled_sum < 0.0, jnp.maximum(log_m, 0.0), 0.0)

    return cast(Array, jax.lax.cond(can_recover, _recover, lambda: direct_log))


class AdaptiveObGDBounding(Bounder):
    """ObGD bounding with RMS per-parameter normalization.

    Extends :class:`ObGDBounding` with a second adaptive stage: after the
    global ObGD scale is applied, each per-parameter step is divided by the
    root-mean-square of all bounded steps (floored at 1).  This keeps the
    per-parameter relative magnitudes in check: parameters whose bounded
    updates are large compared to others are scaled down further without
    requiring any cross-step running average.

    The bounding factor returned is the ObGD global scale; the RMS stage is
    implicit in the returned steps.

    Attributes:
        kappa: ObGD sensitivity (higher = more conservative). Default 2.0.
        eps: Floor for the RMS denominator to avoid division by zero.

    Reference:
        Elsayed, M., Lan, Q., Lyle, C., & Mahmood, A.R. (2024).
        "Streaming Deep Reinforcement Learning Finally Works." Appendix B.
    """

    def __init__(self, kappa: float = 2.0, eps: float = 1e-8):
        self._kappa = kappa
        self._eps = eps

    def to_config(self) -> dict[str, Any]:
        """Serialize configuration to dict."""
        return {"type": "AdaptiveObGDBounding", "kappa": self._kappa, "eps": self._eps}

    def bound(
        self,
        steps: tuple[Array, ...],
        error: Array,
        params: tuple[Array, ...],
    ) -> tuple[tuple[Array, ...], Array]:
        """Apply ObGD global bound then per-weight RMS normalisation.

        Args:
            steps: Per-parameter step arrays
            error: Prediction error scalar
            params: Current parameter values (unused)

        Returns:
            ``(bounded_steps, obgd_scale)`` where ``obgd_scale`` is the global
            ObGD bounding factor before the RMS stage
        """
        del params
        bounded, scale = _apply_obgd_bound(steps, error, self._kappa)

        # Per-weight RMS normalization across all bounded steps.
        rms = _tuple_root_mean_square(bounded, self._eps)
        rms_scale = jnp.maximum(rms, 1.0)
        adaptive = tuple(s / rms_scale for s in bounded)
        return adaptive, scale


class AGCBounding(Bounder):
    """Adaptive Gradient Clipping (Brock et al. 2021).

    Clips per-output-unit based on the ratio of gradient norm to weight norm.
    Units where ``||grad|| / max(||weight||, eps) > clip_factor`` get scaled
    down to respect the constraint.

    Unlike ObGDBounding which applies a single global scale factor, AGC
    applies fine-grained, per-unit clipping that adapts to each layer's
    weight magnitude.

    The metric returned is the fraction of units that were clipped (0.0 = no
    clipping, 1.0 = all units clipped).

    Reference: Brock, A., De, S., Smith, S.L., & Simonyan, K. (2021).
    "High-Performance Large-Scale Image Recognition Without Normalization"
    (arXiv: 2102.06171)

    Attributes:
        clip_factor: Maximum allowed gradient-to-weight ratio (lambda). Default 0.01.
        eps: Floor for weight norm to avoid division by zero. Default 1e-3.
    """

    def __init__(self, clip_factor: float = 0.01, eps: float = 1e-3):
        self._clip_factor = validated_float32_scalar(
            "clip_factor", clip_factor, lower=0.0
        )
        self._eps = validated_float32_scalar("eps", eps, lower=0.0)

    def to_config(self) -> dict[str, Any]:
        """Serialize configuration to dict."""
        return {"type": "AGCBounding", "clip_factor": self._clip_factor, "eps": self._eps}

    def bound(
        self,
        steps: tuple[Array, ...],
        error: Array,
        params: tuple[Array, ...],
    ) -> tuple[tuple[Array, ...], Array]:
        """Bound proposed steps using per-unit adaptive gradient clipping.

        For each parameter/step pair, computes unit-wise norms and clips
        units where ``|error| * ||step|| > clip_factor * max(||param||, eps)``.

        Args:
            steps: Per-parameter step arrays from the optimizer
            error: Prediction error scalar
            params: Current parameter values (used for weight norms)

        Returns:
            ``(clipped_steps, frac_clipped)`` where frac_clipped is the
            fraction of units that were clipped
        """
        error_abs = jnp.abs(jnp.squeeze(error))
        clipped = []
        total_units = 0
        clipped_units = jnp.array(0.0)

        for step, param in zip(steps, params):
            p_norm = _unitwise_norm(param)
            s_norm = _unitwise_norm(step)
            g_norm = error_abs * s_norm
            max_norm = jnp.maximum(p_norm, self._eps) * self._clip_factor
            scale = max_norm / jnp.maximum(g_norm, 1e-6)
            needs_clip = g_norm > max_norm
            clipped_step = jnp.where(needs_clip, step * scale, step)
            if step.ndim >= 2:
                axes = tuple(range(1, step.ndim))
                direct_s_norm = jnp.sqrt(
                    jnp.sum(step * step, axis=axes, keepdims=True)
                )
                _, scaled_step, scaled_step_norm = _unitwise_power_of_two_norm_parts(
                    step, axes
                )
                reduction_only_overflow = ~jnp.isfinite(direct_s_norm) & jnp.all(
                    jnp.isfinite(step), axis=axes, keepdims=True
                )
                stable_denominator = jnp.maximum(
                    error_abs * scaled_step_norm, 1e-6
                )
                stable_clipped_step = scaled_step * (
                    max_norm / stable_denominator
                )
                clipped_step = jnp.where(
                    needs_clip & reduction_only_overflow,
                    stable_clipped_step,
                    clipped_step,
                )
            collapsed = needs_clip & (scale == 0)
            clipped.append(zero_if_collapsed_infinity(clipped_step, step, collapsed))

            total_units += needs_clip.size
            clipped_units = clipped_units + jnp.sum(needs_clip.astype(jnp.float32))

        frac_clipped = clipped_units / jnp.maximum(total_units, 1)
        return tuple(clipped), frac_clipped


# =============================================================================
# Supervised Learning Optimizers
# =============================================================================


@chex.dataclass(frozen=True)
class OptimizerUpdate:
    """Result of an optimizer update step.

    Attributes:
        weight_delta: Change to apply to weights
        bias_delta: Change to apply to bias
        new_state: Updated optimizer state
        metrics: Dictionary of metrics for logging (values are JAX arrays for scan compatibility)
    """

    weight_delta: Float[Array, " feature_dim"]
    bias_delta: Float[Array, ""]
    new_state: (
        "LMSState | IDBDState | AutostepState | AutostepGTDLambdaState | ObGDState | IDBDParamState"
        " | AdaGainState | AdamState | RMSpropState | NadalineState"
    )
    metrics: dict[str, Array]
    update_applied: Bool[Array, ""]


@chex.dataclass(frozen=True)
class ParamOptimizerUpdate:
    """Checked result for an arbitrary-shape parameter update.

    ``update_from_gradient`` retains its historical two-tuple API.  Callers
    that own a larger state transaction use ``update_from_gradient_checked``
    so a rejected parameter update cannot be mistaken for a legitimate zero
    step.
    """

    step: Array
    new_state: Any
    update_applied: Bool[Array, ""]


class Optimizer[
    StateT: (
        LMSState,
        IDBDState,
        AutostepState,
        AutostepGTDLambdaState,
        ObGDState,
        AutostepParamState,
        IDBDParamState,
    )
](ABC):
    """Base class for optimizers."""

    @abstractmethod
    def to_config(self) -> dict[str, Any]:
        """Serialize optimizer configuration to dict."""
        ...

    @abstractmethod
    def init(self, feature_dim: int) -> StateT:
        """Initialize optimizer state.

        Args:
            feature_dim: Dimension of weight vector

        Returns:
            Initial optimizer state
        """
        ...

    @abstractmethod
    def update(
        self,
        state: StateT,
        error: Array,
        observation: Array,
    ) -> OptimizerUpdate:
        """Compute weight updates given prediction error.

        Args:
            state: Current optimizer state
            error: Prediction error (target - prediction)
            observation: Current observation/feature vector

        Returns:
            OptimizerUpdate with deltas and new state
        """
        ...

    def supported_for_mlp(self) -> bool:
        """Whether this optimizer supports the per-parameter MLP path.

        MLP, multi-head, and head-optimizer construction sites should call
        this before accepting an optimizer, so an unsupported choice fails at
        construction time instead of raising ``NotImplementedError`` deep
        inside a jitted update.  The capability is detected structurally: an
        optimizer supports the MLP path exactly when it overrides both
        :meth:`init_for_shape` and :meth:`update_from_gradient`.

        Returns:
            True when both shape-generic hooks are overridden by the
            subclass (currently LMS, IDBD, and Autostep).
        """
        cls = type(self)
        return (
            cls.init_for_shape is not Optimizer.init_for_shape
            and cls.update_from_gradient is not Optimizer.update_from_gradient
        )

    def init_for_shape(self, shape: tuple[int, ...]) -> Any:
        """Initialize optimizer state for parameters of arbitrary shape.

        Used by MLP learners where parameters are matrices/vectors of
        varying shapes. Not all optimizers support this; check
        :meth:`supported_for_mlp` at construction time.

        The return type varies by subclass (e.g. ``LMSState`` for LMS,
        ``AutostepParamState`` for Autostep) so the base signature uses
        ``Any``.

        Args:
            shape: Shape of the parameter array

        Returns:
            Initial optimizer state with arrays matching the given shape

        Raises:
            NotImplementedError: If the optimizer does not support this
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support init_for_shape. "
            "Only LMS, IDBD, and Autostep currently implement this."
        )

    def gradient_update_returns_delta(self) -> bool:
        """Whether an error-supplied gradient update is a complete additive delta.

        Legacy optimizers return a step to multiply by the prediction error.
        Loss-gradient optimizers override this to preserve momentum and decay
        even when that error is zero. With error=None all optimizers retain
        the descent-step convention, applied by subtracting the returned step.
        """
        return False

    def gradient_update_requires_param(self) -> bool:
        """Whether the shape-generic update needs the current parameter.

        Most optimizers derive their update solely from the gradient, error,
        and optimizer state. Parameter-dependent methods such as decoupled
        weight decay override this capability so generic learners can provide
        the parameter without changing the legacy optimizer call contract.
        """
        return False

    def update_from_gradient(
        self, state: Any, gradient: Array, error: Array | None = None
    ) -> tuple[Array, Any]:
        """Compute step delta from pre-computed gradient.

        By default the returned step excludes the error, so callers apply
        ``param += error * step``. Optimizers whose
        :meth:`gradient_update_returns_delta` is true instead return the
        complete additive delta when error is supplied. With error=None,
        the gradient already contains the loss signal and callers subtract
        the returned descent step.

        The state type varies by subclass (e.g. ``LMSState`` for LMS,
        ``AutostepParamState`` for Autostep) so the base signature uses
        ``Any``.

        Args:
            state: Current optimizer state
            gradient: Pre-computed gradient (e.g. eligibility trace)
            error: Optional prediction error scalar. Optimizers with
                meta-learning (e.g. Autostep) use this for meta-gradient
                computation. LMS ignores it.

        Returns:
            ``(step, new_state)`` where step has the same shape as gradient

        Raises:
            NotImplementedError: If the optimizer does not support this
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support update_from_gradient. "
            "Only LMS, IDBD, and Autostep currently implement this."
        )

    def update_from_gradient_checked(
        self, state: Any, gradient: Array, error: Array | None = None
    ) -> ParamOptimizerUpdate:
        """Return a checked parameter update without changing the legacy API.

        This fallback makes externally defined optimizers transaction-aware.
        Built-in adaptive optimizers override it so finite candidate overflow
        can be reported explicitly after their internal guard runs.
        """

        step, new_state = self.update_from_gradient(state, gradient, error=error)
        error_is_finite = (
            jnp.asarray(True, dtype=jnp.bool_) if error is None else jnp.all(jnp.isfinite(error))
        )
        update_applied = (
            floating_tree_is_finite(state)
            & jnp.all(jnp.isfinite(gradient))
            & error_is_finite
            & jnp.all(jnp.isfinite(step))
            & floating_tree_is_finite(new_state)
        )
        return ParamOptimizerUpdate(
            step=neutralize_array(update_applied, step),
            new_state=select_transaction(update_applied, new_state, state),
            update_applied=update_applied,
        )


class LMS(Optimizer[LMSState]):
    """Least Mean Square optimizer with fixed step-size.

    The simplest gradient-based optimizer: ``w_{t+1} = w_t + alpha * delta * x_t``

    This serves as a baseline. The challenge is that the optimal step-size
    depends on the problem and changes as the task becomes non-stationary.

    Attributes:
        step_size: Fixed learning rate alpha
    """

    def __init__(self, step_size: float = 0.01):
        """Initialize LMS optimizer.

        Args:
            step_size: Fixed learning rate

        Raises:
            ValueError: If ``step_size`` is not a finite non-bool nonnegative real.
        """
        self._step_size = validated_float32_scalar(
            "step_size", step_size, lower=0.0
        )

    def to_config(self) -> dict[str, Any]:
        """Serialize configuration to dict."""
        return {"type": "LMS", "step_size": self._step_size}

    def init(self, feature_dim: int) -> LMSState:
        """Initialize LMS state.

        Args:
            feature_dim: Dimension of weight vector (unused for LMS)

        Returns:
            LMS state containing the step-size
        """
        _require_int32("feature_dim", feature_dim, minimum=1)
        return LMSState(step_size=jnp.array(self._step_size, dtype=jnp.float32))

    def init_for_shape(self, shape: tuple[int, ...]) -> LMSState:
        """Initialize LMS state for arbitrary-shape parameters.

        LMS state is shape-independent (single scalar), so this returns
        the same state regardless of shape.
        """
        _require_shape(shape)
        return LMSState(step_size=jnp.array(self._step_size, dtype=jnp.float32))

    def update_from_gradient(
        self, state: LMSState, gradient: Array, error: Array | None = None
    ) -> tuple[Array, LMSState]:
        """Compute step from gradient: ``step = alpha * gradient``.

        Args:
            state: Current LMS state
            gradient: Pre-computed gradient (any shape)
            error: Unused by LMS (accepted for interface compatibility)

        Returns:
            ``(step, state)`` -- state is unchanged for LMS
        """
        result = self.update_from_gradient_checked(state, gradient, error)
        return result.step, cast(LMSState, result.new_state)

    def update_from_gradient_checked(
        self, state: LMSState, gradient: Array, error: Array | None = None
    ) -> ParamOptimizerUpdate:
        """Compute an LMS parameter step with an explicit transaction signal."""

        step = state.step_size * gradient
        error_is_finite = (
            jnp.asarray(True, dtype=jnp.bool_) if error is None else jnp.all(jnp.isfinite(error))
        )
        update_applied = (
            floating_tree_is_finite(state)
            & jnp.all(jnp.isfinite(gradient))
            & error_is_finite
            & jnp.all(jnp.isfinite(step))
        )
        return ParamOptimizerUpdate(
            step=neutralize_array(update_applied, step),
            new_state=state,
            update_applied=update_applied,
        )

    def update(
        self,
        state: LMSState,
        error: Array,
        observation: Array,
    ) -> OptimizerUpdate:
        """Compute LMS weight update.

        Update rule: ``delta_w = alpha * error * x``

        Args:
            state: Current LMS state
            error: Prediction error (scalar)
            observation: Feature vector

        Returns:
            OptimizerUpdate with weight and bias deltas
        """
        alpha = state.step_size
        error_scalar = jnp.squeeze(error)

        # Weight update: alpha * error * x
        weight_delta = _finite_three_factor_product(alpha, error_scalar, observation)

        # Bias update: alpha * error
        bias_delta = alpha * error_scalar
        candidate_metrics = {"step_size": alpha}

        update_applied = (
            floating_tree_is_finite(state)
            & jnp.isfinite(error_scalar)
            & jnp.all(jnp.isfinite(observation))
            & jnp.all(jnp.isfinite(weight_delta))
            & jnp.isfinite(bias_delta)
            & floating_tree_is_finite(candidate_metrics)
        )
        metrics = neutralize_metrics(update_applied, candidate_metrics)

        return OptimizerUpdate(
            weight_delta=neutralize_array(update_applied, weight_delta),
            bias_delta=neutralize_array(update_applied, bias_delta),
            new_state=state,  # LMS state doesn't change
            metrics=metrics,
            update_applied=update_applied,
        )


class IDBD(Optimizer[IDBDState]):
    """Incremental Delta-Bar-Delta optimizer.

    IDBD maintains per-weight adaptive step-sizes that are meta-learned
    based on gradient correlation. When successive gradients agree in sign,
    the step-size for that weight increases. When they disagree, it decreases.

    This implements Sutton's 1992 algorithm for adapting step-sizes online
    without requiring manual tuning.

    Reference: Sutton, R.S. (1992). "Adapting Bias by Gradient Descent:
    An Incremental Version of Delta-Bar-Delta"

    Attributes:
        initial_step_size: Initial per-weight step-size
        meta_step_size: Meta learning rate beta for adapting step-sizes
    """

    def __init__(
        self,
        initial_step_size: float = 0.01,
        meta_step_size: float = 0.01,
        h_decay_mode: object = "prediction_grads",
    ):
        """Initialize IDBD optimizer.

        Args:
            initial_step_size: Initial value for per-weight step-sizes
            meta_step_size: Meta learning rate beta for adapting step-sizes
            h_decay_mode: Mode for computing the h-decay term in MLP path.
                ``"prediction_grads"``: h_decay = z^2 (squared prediction
                gradients). This is the principled generalization — for
                linear models, z = x so z^2 = x^2, recovering Sutton 1992.
                ``"loss_grads"``: h_decay = (error * z)^2 (Fisher
                approximation of the Hessian diagonal).
                Only affects the MLP path (``update_from_gradient``);
                the linear ``update()`` method always uses x^2.

        Raises:
            ValueError: If ``h_decay_mode`` is not one of the valid modes,
                or if a step-size is not a finite non-bool real in the
                declared domain (``initial_step_size`` positive;
                ``meta_step_size`` nonnegative).
        """
        host_mode = _require_exact_str("h_decay_mode", h_decay_mode)
        if host_mode not in ("prediction_grads", "loss_grads"):
            raise ValueError(
                f"Invalid h_decay_mode: '{host_mode}'. "
                "Must be 'prediction_grads' or 'loss_grads'."
            )
        self._initial_step_size = _validated_idbd_step_size(
            "initial_step_size", initial_step_size, positive=True
        )
        self._meta_step_size = _validated_idbd_step_size("meta_step_size", meta_step_size)
        self._h_decay_mode = host_mode

    def to_config(self) -> dict[str, Any]:
        """Serialize configuration to dict."""
        config: dict[str, Any] = {
            "type": "IDBD",
            "initial_step_size": self._initial_step_size,
            "meta_step_size": self._meta_step_size,
        }
        if self._h_decay_mode != "prediction_grads":
            config["h_decay_mode"] = self._h_decay_mode
        return config

    def init(self, feature_dim: int) -> IDBDState:
        """Initialize IDBD state.

        Args:
            feature_dim: Dimension of weight vector

        Returns:
            IDBD state with per-weight step-sizes and traces
        """
        feature_dim = _require_int32("feature_dim", feature_dim, minimum=1)
        _require_float32_state("IDBD state", 2 * feature_dim + 3)
        # Complete named logical envelope for both linear and parameter
        # paths, including checked source banks, selected result banks, and
        # the neutral returned step/delta.
        _require_float32_update_working_set(
            "IDBD update working set", 18 * feature_dim + 8
        )
        log_step_size = _finite_idbd_log_step_size(self._initial_step_size)
        return IDBDState(
            log_step_sizes=jnp.full(feature_dim, log_step_size, dtype=jnp.float32),
            traces=jnp.zeros(feature_dim, dtype=jnp.float32),
            meta_step_size=jnp.array(self._meta_step_size, dtype=jnp.float32),
            bias_step_size=jnp.array(self._initial_step_size, dtype=jnp.float32),
            bias_trace=jnp.array(0.0, dtype=jnp.float32),
        )

    def init_for_shape(self, shape: tuple[int, ...]) -> IDBDParamState:
        """Initialize IDBD state for arbitrary-shape parameters.

        Args:
            shape: Shape of the parameter array

        Returns:
            IDBDParamState with arrays matching the given shape
        """
        shape = _require_shape(shape)
        n = _shape_size(shape)
        _require_float32_state("IDBD parameter state", 2 * n + 1)
        _require_float32_update_working_set("IDBD update working set", 18 * n + 8)
        log_step_size = _finite_idbd_log_step_size(self._initial_step_size)
        return IDBDParamState(
            log_step_sizes=jnp.full(shape, log_step_size, dtype=jnp.float32),
            traces=jnp.zeros(shape, dtype=jnp.float32),
            meta_step_size=jnp.array(self._meta_step_size, dtype=jnp.float32),
        )

    def update_from_gradient(
        self,
        state: IDBDParamState,
        gradient: Array,
        error: Array | None = None,
    ) -> tuple[Array, IDBDParamState]:
        """Return the historical unchecked pair for compatibility."""

        result = self.update_from_gradient_checked(state, gradient, error)
        return result.step, cast(IDBDParamState, result.new_state)

    def update_from_gradient_checked(
        self,
        state: IDBDParamState,
        gradient: Array,
        error: Array | None = None,
    ) -> ParamOptimizerUpdate:
        """Compute IDBD update from pre-computed gradient (MLP path).

        Implements Meyer's adaptation of IDBD to nonlinear models. The key
        insight: replace ``x^2`` in the h-decay term with ``(dy/dw)^2``
        (squared prediction gradients), which generalizes IDBD to arbitrary
        architectures.

        This follows Meyer's implementation, which differs from the linear
        IDBD (Sutton 1992) in two ways to better handle deep networks:

        1. The meta-update uses ``z * h`` (prediction gradient times trace)
           without the current error, rather than ``error * z * h``.
        2. The h-trace accumulates loss gradients (``-error * z``) rather
           than error-scaled prediction gradients (``error * z``).

        These changes address problems with IDBD in deep networks where
        the step-size being factored into both h and beta updates causes
        compounding effects.

        Reference: Meyer, https://github.com/ejmejm/phd_research

        Operation order (meta-update first, then new alpha for trace):

        1. Compute h_decay based on mode: ``z^2`` or ``(error * z)^2``
        2. Meta-update with OLD traces: ``log_alpha += beta * g * h``
           where ``g = -error * z`` (loss gradient direction; ``z``
           itself when ``error`` is None)
        3. Clip log step-sizes to ``[-10.0, 2.0]``
        4. New step-sizes: ``alpha = exp(log_alpha)``
        5. Step: ``alpha * z`` (error applied externally by caller)
        6. Trace update: ``h = h * max(0, 1 - alpha * h_decay) + alpha * g``
           where ``g = -error * z`` (loss gradient direction)

        When ``error`` is None (trunk path in multi-head), the gradient
        is already in loss gradient direction (accumulated cotangents),
        so the trace uses ``alpha * z`` directly.

        Args:
            state: Current IDBD param state
            gradient: Pre-computed prediction gradient / eligibility trace
                (same shape as state arrays)
            error: Optional prediction error scalar. When provided,
                used for the meta-update and h-trace loss-gradient
                direction, and for h_decay in loss_grads mode.

        Returns:
            ``(step, new_state)`` where step has the same shape as gradient
        """
        beta = state.meta_step_size
        z = gradient

        # 1. Compute h_decay based on mode
        if self._h_decay_mode == "loss_grads" and error is not None:
            h_decay = (jnp.squeeze(error) * z) ** 2
        else:
            # prediction_grads mode, or loss_grads without error
            h_decay = z**2

        # 2. Meta-update with OLD traces (Meyer: loss grad * h; the loss
        # gradient is -error * z here, z itself on the error=None trunk path).
        # Skip 0 * inf when meta-learning is disabled.
        if error is not None:
            meta_gradient = _finite_three_factor_product(
                -jnp.squeeze(error), z, state.traces
            )
        else:
            meta_gradient = z * state.traces
        meta_delta = _skip_zero_scale(beta, meta_gradient)

        # 3. Clip log step-sizes; a non-finite meta-gradient (inf z against a
        # zero trace) skips adaptation instead of poisoning the step-size.
        new_log_step_sizes = jnp.where(
            jnp.isfinite(meta_delta),
            jnp.clip(state.log_step_sizes + meta_delta, -10.0, 2.0),
            state.log_step_sizes,
        )

        # 4. New step-sizes
        new_alphas = jnp.exp(new_log_step_sizes)

        # 5. Step: alpha * z (error applied externally)
        step = new_alphas * z

        # 6. Trace update: h = h * decay + alpha * loss_grads
        # Meyer uses loss_grads = -error * z when error is available;
        # when error is None (trunk path), z is already loss gradient direction.
        decay_term_direct = new_alphas * h_decay
        if self._h_decay_mode == "loss_grads" and error is not None:
            decay_term_recovered = _finite_three_factor_product(
                _finite_three_factor_product(new_alphas, jnp.squeeze(error), z),
                jnp.squeeze(error),
                z,
            )
        else:
            decay_term_recovered = _finite_scaled_square(new_alphas, z)
        decay_term = jnp.where(
            jnp.isfinite(decay_term_direct), decay_term_direct, decay_term_recovered
        )
        decay = jnp.maximum(0.0, 1.0 - decay_term)
        decayed_traces = _skip_zero_scale(decay, state.traces)
        if error is not None:
            new_traces = decayed_traces - _finite_three_factor_product(
                new_alphas, jnp.squeeze(error), z
            )
        else:
            new_traces = decayed_traces + step

        new_state = IDBDParamState(
            log_step_sizes=new_log_step_sizes,
            traces=new_traces,
            meta_step_size=beta,
        )
        error_is_finite = (
            jnp.asarray(True, dtype=jnp.bool_) if error is None else jnp.all(jnp.isfinite(error))
        )
        unused_traces = (beta == 0.0) & (decay == 0.0)
        previous_checked = state.replace(  # type: ignore[attr-defined]
            traces=jnp.where(unused_traces, jnp.zeros_like(state.traces), state.traces),
        )
        update_applied = (
            floating_tree_is_finite(previous_checked)
            & jnp.all(jnp.isfinite(gradient))
            & error_is_finite
            & jnp.all(jnp.isfinite(meta_delta))
            & jnp.all(jnp.isfinite(step))
            & floating_tree_is_finite(new_state)
        )

        return ParamOptimizerUpdate(
            step=neutralize_array(update_applied, step),
            new_state=select_transaction(update_applied, new_state, state),
            update_applied=update_applied,
        )

    def update(
        self,
        state: IDBDState,
        error: Array,
        observation: Array,
    ) -> OptimizerUpdate:
        """Compute IDBD weight update with adaptive step-sizes.

        Following Sutton 1992, Figure 2, the operation ordering is:

        1. Meta-update: ``log_alpha_i += beta * error * x_i * h_i`` (using OLD traces)
        2. Compute NEW step-sizes: ``alpha_i = exp(log_alpha_i)``
        3. Update weights: ``w_i += alpha_i * error * x_i`` (using NEW alpha)
        4. Update traces: ``h_i = h_i * max(0, 1 - alpha_i * x_i^2) + alpha_i * error * x_i``
           (using NEW alpha)

        The trace h_i tracks the correlation between current and past gradients.
        When gradients consistently point the same direction, h_i grows,
        leading to larger step-sizes.

        Args:
            state: Current IDBD state
            error: Prediction error (scalar)
            observation: Feature vector

        Returns:
            OptimizerUpdate with weight deltas and updated state
        """
        error_scalar = jnp.squeeze(error)
        beta = state.meta_step_size

        # 1. Meta-update: adapt step-sizes using OLD traces. The product is
        # textually unchanged so ordinary finite trajectories stay
        # bit-identical; the guard below is the only behavioral change.
        gradient_correlation = _finite_three_factor_product(
            error_scalar, observation, state.traces
        )
        meta_delta = _skip_zero_scale(beta, gradient_correlation)

        # Clip log step-sizes to prevent numerical issues. clip(NaN) is NaN,
        # so a non-finite correlation (e.g. an inf error against a zero trace)
        # must skip adaptation for that weight instead of poisoning it for
        # every later finite update.
        new_log_step_sizes = jnp.where(
            jnp.isfinite(meta_delta),
            jnp.clip(state.log_step_sizes + meta_delta, -10.0, 2.0),
            state.log_step_sizes,
        )

        # 2. Compute NEW step-sizes
        new_alphas = jnp.exp(new_log_step_sizes)

        # 3. Weight updates using NEW alpha: alpha_i * error * x_i
        weight_delta = _finite_three_factor_product(new_alphas, error_scalar, observation)

        # 4. Update traces using NEW alpha: h_i = h_i * decay + alpha_i * error * x_i
        # decay = max(0, 1 - alpha_i * x_i^2)
        decay = jnp.maximum(0.0, 1.0 - _finite_scaled_square(new_alphas, observation))
        new_traces = _skip_zero_scale(decay, state.traces) + weight_delta

        # Bias updates (same ordering: meta-update first, then new alpha).
        # Same guard: a non-finite correlation keeps the previous step-size.
        bias_gradient_correlation = error_scalar * state.bias_trace
        bias_meta_delta = _skip_zero_scale(beta, bias_gradient_correlation)
        new_bias_step_size = jnp.where(
            jnp.isfinite(bias_meta_delta),
            jnp.clip(state.bias_step_size * jnp.exp(bias_meta_delta), 1e-6, 1.0),
            state.bias_step_size,
        )

        bias_delta = new_bias_step_size * error_scalar

        bias_decay = jnp.maximum(0.0, 1.0 - new_bias_step_size)
        new_bias_trace = (
            _skip_zero_scale(bias_decay, state.bias_trace) + new_bias_step_size * error_scalar
        )

        candidate_state = IDBDState(
            log_step_sizes=new_log_step_sizes,
            traces=new_traces,
            meta_step_size=beta,
            bias_step_size=new_bias_step_size,
            bias_trace=new_bias_trace,
        )
        candidate_metrics = {
            "mean_step_size": jnp.mean(new_alphas),
            "min_step_size": jnp.min(new_alphas),
            "max_step_size": jnp.max(new_alphas),
        }

        unused_traces = (beta == 0.0) & (decay == 0.0)
        unused_bias_trace = (beta == 0.0) & (bias_decay == 0.0)
        previous_checked = state.replace(  # type: ignore[attr-defined]
            traces=jnp.where(unused_traces, jnp.zeros_like(state.traces), state.traces),
            bias_trace=jnp.where(
                unused_bias_trace, jnp.zeros_like(state.bias_trace), state.bias_trace
            ),
        )
        update_applied = (
            floating_tree_is_finite(previous_checked)
            & jnp.isfinite(error_scalar)
            & jnp.all(jnp.isfinite(observation))
            & jnp.all(jnp.isfinite(meta_delta))
            & jnp.isfinite(bias_meta_delta)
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


class Autostep(Optimizer[AutostepState]):
    """Autostep optimizer with tuning-free step-size adaptation.

    Implements the exact algorithm from Mahmood et al. 2012, Table 1.

    The algorithm maintains per-weight step-sizes that adapt based on
    meta-gradient correlation. The key innovations are:
    - Self-regulated normalizers (v_i) that track meta-gradient magnitude
      ``|delta * x_i * h_i|`` for stable meta-updates
    - Overshoot prevention via effective step-size normalization
      ``M = max(sum(alpha_i * x_i^2), 1)``

    Per-sample update (Table 1):

    1. ``v_i = max(|delta*x_i*h_i|, v_i + (1/tau)*alpha_i*x_i^2*(|delta*x_i*h_i| - v_i))``
    2. ``alpha_i *= exp(mu * delta*x_i*h_i / v_i)`` where ``v_i > 0``
    3. ``M = max(sum(alpha_i * x_i^2), 1)``; ``alpha_i /= M``
    4. ``w_i += alpha_i * delta * x_i`` (weight update with NEW alpha)
    5. ``h_i = h_i * (1 - alpha_i * x_i^2) + alpha_i * delta * x_i`` (trace update)

    Reference: Mahmood, A.R., Sutton, R.S., Degris, T., & Pilarski, P.M. (2012).
    "Tuning-free step-size adaptation"

    Attributes:
        initial_step_size: Initial per-weight step-size
        meta_step_size: Meta learning rate mu for adapting step-sizes
        tau: Time constant for normalizer adaptation (default: 10000)
    """

    def __init__(
        self,
        initial_step_size: float = 0.01,
        meta_step_size: float = 0.01,
        tau: float = 10000.0,
    ):
        """Initialize Autostep optimizer.

        Args:
            initial_step_size: Initial value for per-weight step-sizes
            meta_step_size: Meta learning rate for adapting step-sizes
            tau: Time constant for normalizer adaptation (default: 10000).
                Higher values mean slower normalizer decay.

        Raises:
            ValueError: If ``initial_step_size`` is not a finite non-bool
                positive real, or ``meta_step_size`` is not a finite non-bool
                nonnegative real, or ``tau`` is not a finite non-bool positive
                real.
        """
        self._initial_step_size = validated_float32_scalar(
            "initial_step_size", initial_step_size, positive=True
        )
        self._meta_step_size = validated_float32_scalar(
            "meta_step_size", meta_step_size, lower=0.0
        )
        self._tau = validated_float32_scalar("tau", tau, positive=True)

    def to_config(self) -> dict[str, Any]:
        """Serialize configuration to dict."""
        return {
            "type": "Autostep",
            "initial_step_size": self._initial_step_size,
            "meta_step_size": self._meta_step_size,
            "tau": self._tau,
        }

    def init(self, feature_dim: int) -> AutostepState:
        """Initialize Autostep state.

        Normalizers (v_i) and traces (h_i) are initialized to 0 per the paper.

        Args:
            feature_dim: Dimension of weight vector

        Returns:
            Autostep state with per-weight step-sizes, traces, and normalizers
        """
        feature_dim = _require_int32("feature_dim", feature_dim, minimum=1)
        _require_float32_state("Autostep state", 3 * feature_dim + 5)
        # Table-1's parameter path retains the source banks plus its squared
        # feature, meta, normalizer, normalized-step, trace, checked-source,
        # selected-result, and neutral-output buffers.
        _require_float32_update_working_set(
            "Autostep update working set", 30 * feature_dim + 8
        )
        return AutostepState(
            step_sizes=jnp.full(feature_dim, self._initial_step_size, dtype=jnp.float32),
            traces=jnp.zeros(feature_dim, dtype=jnp.float32),
            normalizers=jnp.zeros(feature_dim, dtype=jnp.float32),
            meta_step_size=jnp.array(self._meta_step_size, dtype=jnp.float32),
            tau=jnp.array(self._tau, dtype=jnp.float32),
            bias_step_size=jnp.array(self._initial_step_size, dtype=jnp.float32),
            bias_trace=jnp.array(0.0, dtype=jnp.float32),
            bias_normalizer=jnp.array(0.0, dtype=jnp.float32),
        )

    def init_for_shape(self, shape: tuple[int, ...]) -> AutostepParamState:
        """Initialize Autostep state for arbitrary-shape parameters.

        Args:
            shape: Shape of the parameter array

        Returns:
            AutostepParamState with arrays matching the given shape
        """
        shape = _require_shape(shape)
        n = _shape_size(shape)
        _require_float32_state("Autostep parameter state", 3 * n + 2)
        _require_float32_update_working_set("Autostep update working set", 30 * n + 8)
        return AutostepParamState(
            step_sizes=jnp.full(shape, self._initial_step_size, dtype=jnp.float32),
            traces=jnp.zeros(shape, dtype=jnp.float32),
            normalizers=jnp.zeros(shape, dtype=jnp.float32),
            meta_step_size=jnp.array(self._meta_step_size, dtype=jnp.float32),
            tau=jnp.array(self._tau, dtype=jnp.float32),
        )

    def update_from_gradient(
        self,
        state: AutostepParamState,
        gradient: Array,
        error: Array | None = None,
    ) -> tuple[Array, AutostepParamState]:
        """Return the historical unchecked pair for compatibility."""

        result = self.update_from_gradient_checked(state, gradient, error)
        return result.step, cast(AutostepParamState, result.new_state)

    def update_from_gradient_checked(
        self,
        state: AutostepParamState,
        gradient: Array,
        error: Array | None = None,
    ) -> ParamOptimizerUpdate:
        """Compute Autostep update from pre-computed gradient (MLP path).

        Implements the Table 1 algorithm generalized for arbitrary-shape
        parameters, where ``gradient`` plays the role of the eligibility
        trace ``z`` (prediction gradient).

        When ``error`` is provided, the full paper algorithm is used:
        meta-gradient is ``error * z * h``. When ``error`` is None,
        falls back to error-free approximation (``z * h``).

        The returned step does NOT include the error -- the caller applies
        ``param += error * step`` after optional bounding.

        Args:
            state: Current Autostep param state
            gradient: Pre-computed gradient / eligibility trace (same shape as state arrays)
            error: Optional prediction error scalar. When provided, enables
                the full paper algorithm with error-scaled meta-gradients.

        Returns:
            ``(step, new_state)`` where step has the same shape as gradient
        """
        mu = state.meta_step_size
        tau = state.tau

        z = gradient  # eligibility trace
        z_sq = z**2

        # Compute meta-gradient: δ*z*h (or z*h if error is None)
        if error is not None:
            error_scalar = jnp.squeeze(error)
            meta_gradient = _finite_three_factor_product(error_scalar, z, state.traces)
        else:
            meta_gradient = z * state.traces

        abs_meta_gradient = jnp.abs(meta_gradient)

        # Eq. 4: v_i = max(|meta_grad|, v_i + (1/τ)*α_i*z_i²*(|meta_grad| - v_i)).
        # max(NaN) is NaN, so a non-finite meta-gradient (inf*0 or overflow)
        # must keep the previous normalizer instead of poisoning v.
        v_scale_direct = (1.0 / tau) * state.step_sizes * z_sq
        v_scale = jnp.where(
            jnp.isfinite(v_scale_direct),
            v_scale_direct,
            _finite_scaled_square_over(state.step_sizes, z, tau),
        )
        v_update = state.normalizers + v_scale * (
            abs_meta_gradient - state.normalizers
        )
        normalizer_candidate = jnp.maximum(abs_meta_gradient, v_update)
        valid_meta_update = jnp.logical_and(
            jnp.isfinite(meta_gradient), jnp.isfinite(normalizer_candidate)
        )
        new_normalizers = jnp.where(
            valid_meta_update,
            normalizer_candidate,
            state.normalizers,
        )

        # Eq. 5: α_i *= exp(μ * meta_grad / v_i) where v_i > 0. The v>0 gate
        # is not a finiteness guard: inf/inf = NaN and clip(NaN) is NaN.
        safe_v = jnp.maximum(new_normalizers, 1e-38)
        new_step_sizes = jnp.where(
            jnp.logical_and(valid_meta_update, new_normalizers > 0),
            state.step_sizes * jnp.exp(mu * meta_gradient / safe_v),
            state.step_sizes,
        )

        # Clip step-sizes for numerical safety
        new_step_sizes = jnp.clip(new_step_sizes, 1e-8, 1.0)

        # Eq. 6-7: M = max(Σ α_i*z_i², 1); α_i /= M. Normalization is the
        # last operation on α so the overshoot bound Σ α_i*z_i² <= 1 holds
        # at update time (Algorithm 5 lines 8-10).
        effective_terms = _finite_scaled_square(new_step_sizes, z)
        effective_step = jnp.sum(effective_terms)
        m_factor = jnp.maximum(effective_step, 1.0)
        direct_step_sizes = new_step_sizes / m_factor
        # Terms are nonnegative, so a non-finite direct sum means the true
        # M exceeds float32: recover the division in scaled space instead
        # of zeroing every step size through division by inf.
        m_can_recover = (
            ~jnp.isfinite(effective_step)
            & jnp.all(jnp.isfinite(new_step_sizes))
            & jnp.all(jnp.isfinite(z))
        )

        def _recover_m() -> Array:
            m_s, e_s = jnp.frexp(new_step_sizes)
            m_z, e_z = jnp.frexp(z)
            term_mantissas = (m_s * m_z) * m_z
            term_exponents = e_s.astype(jnp.int32) + 2 * e_z.astype(jnp.int32)
            peak_exponent = jnp.max(term_exponents)
            headroom = max(new_step_sizes.shape[0], 0).bit_length() + 2
            shift = peak_exponent + headroom
            scaled_sum = jnp.sum(jnp.ldexp(term_mantissas, term_exponents - shift))
            return jnp.ldexp(new_step_sizes, -shift) / scaled_sum

        new_step_sizes = jax.lax.cond(
            m_can_recover, _recover_m, lambda: direct_step_sizes
        )

        # Compute step: α_i * z_i (error applied externally)
        step = new_step_sizes * z

        # Trace update: h_i = h_i*(1 - α_i*z_i²) + α_i*δ*z_i
        trace_decay = 1.0 - _finite_scaled_square(new_step_sizes, z)
        decayed_traces = _skip_zero_scale(trace_decay, state.traces)
        if error is not None:
            trace_candidate = decayed_traces + _finite_three_factor_product(
                new_step_sizes, error_scalar, z
            )
        else:
            trace_candidate = decayed_traces + step
        new_traces = jnp.where(jnp.isfinite(trace_candidate), trace_candidate, state.traces)

        candidate_state = AutostepParamState(
            step_sizes=new_step_sizes,
            traces=new_traces,
            normalizers=new_normalizers,
            meta_step_size=mu,
            tau=tau,
        )
        error_is_finite = (
            jnp.asarray(True, dtype=jnp.bool_) if error is None else jnp.all(jnp.isfinite(error))
        )
        unused_traces = (mu == 0.0) & (trace_decay == 0.0)
        previous_checked = state.replace(  # type: ignore[attr-defined]
            traces=jnp.where(unused_traces, jnp.zeros_like(state.traces), state.traces),
        )
        meta_ok = jnp.logical_or(mu == 0.0, jnp.all(valid_meta_update))
        update_applied = (
            floating_tree_is_finite(previous_checked)
            & jnp.all(jnp.isfinite(gradient))
            & error_is_finite
            & meta_ok
            & jnp.all(jnp.isfinite(trace_candidate))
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
        state: AutostepState,
        error: Array,
        observation: Array,
    ) -> OptimizerUpdate:
        """Compute Autostep weight update following Mahmood et al. 2012, Table 1.

        The algorithm per sample:

        1. Eq. 4: ``v_i = max(|δ*x_i*h_i|, v_i + (1/τ)*α_i*x_i²*(|δ*x_i*h_i| - v_i))``
        2. Eq. 5: ``α_i *= exp(μ * δ*x_i*h_i / v_i)`` where ``v_i > 0``
        3. Eq. 6-7: ``M = max(Σ α_i*x_i² + α_bias, 1)``; ``α_i /= M``, ``α_bias /= M``
        4. Weight update: ``w_i += α_i * δ * x_i`` (with NEW alpha)
        5. Trace update: ``h_i = h_i*(1 - α_i*x_i²) + α_i*δ*x_i``

        Args:
            state: Current Autostep state
            error: Prediction error (scalar)
            observation: Feature vector

        Returns:
            OptimizerUpdate with weight deltas and updated state
        """
        return self._update_with_bias_feature(state, error, observation)

    def _update_with_bias_feature(
        self,
        state: AutostepState,
        error: Array,
        observation: Array,
        bias_feature: Array | None = None,
    ) -> OptimizerUpdate:
        """Table-1 update with an optional traced bias coordinate.

        Ordinary Autostep retains its implicit unit bias feature and arithmetic.
        The supervised-limit GTD wrapper supplies the bias eligibility, just as
        it supplies weight eligibilities as observations. This is not a full
        off-policy GTD update.
        """
        error_scalar = jnp.squeeze(error)
        mu = state.meta_step_size
        tau = state.tau

        x = observation
        x_sq = x**2

        # --- Weights ---
        # Meta-gradient: δ*x_i*h_i
        meta_gradient = _finite_three_factor_product(error_scalar, x, state.traces)
        abs_meta_gradient = jnp.abs(meta_gradient)

        # Eq. 4: v_i update (self-regulated EMA). A non-finite
        # meta-gradient must keep the previous normalizer instead of
        # poisoning v through max(NaN).
        v_scale_direct = (1.0 / tau) * state.step_sizes * x_sq
        v_scale = jnp.where(
            jnp.isfinite(v_scale_direct),
            v_scale_direct,
            _finite_scaled_square_over(state.step_sizes, x, tau),
        )
        v_update = state.normalizers + v_scale * (
            abs_meta_gradient - state.normalizers
        )
        normalizer_candidate = jnp.maximum(abs_meta_gradient, v_update)
        valid_meta_update = jnp.logical_and(
            jnp.isfinite(meta_gradient), jnp.isfinite(normalizer_candidate)
        )
        new_normalizers = jnp.where(
            valid_meta_update,
            normalizer_candidate,
            state.normalizers,
        )

        # Eq. 5: α_i *= exp(μ * meta_grad / v_i) where v_i > 0. The v>0 gate
        # alone lets inf/inf produce a NaN step-size.
        safe_v = jnp.maximum(new_normalizers, 1e-38)
        new_step_sizes = jnp.where(
            jnp.logical_and(valid_meta_update, new_normalizers > 0),
            state.step_sizes * jnp.exp(mu * meta_gradient / safe_v),
            state.step_sizes,
        )

        # --- Bias ---
        # The bias is a feature coordinate too: δ*x_bias*h_bias.
        bias_meta_gradient = (
            error_scalar * state.bias_trace
            if bias_feature is None
            else _finite_three_factor_product(error_scalar, bias_feature, state.bias_trace)
        )
        abs_bias_meta_gradient = jnp.abs(bias_meta_gradient)

        # Eq. 4 for bias. Apply the same non-finite correlation guard.
        bias_v_scale = (1.0 / tau) * state.bias_step_size
        if bias_feature is not None:
            bias_v_scale_direct = bias_v_scale * bias_feature**2
            bias_v_scale = jnp.where(
                jnp.isfinite(bias_v_scale_direct),
                bias_v_scale_direct,
                _finite_scaled_square_over(state.bias_step_size, bias_feature, tau),
            )
        bias_v_update = state.bias_normalizer + bias_v_scale * (
            abs_bias_meta_gradient - state.bias_normalizer
        )
        bias_normalizer_candidate = jnp.maximum(abs_bias_meta_gradient, bias_v_update)
        valid_bias_meta_update = jnp.logical_and(
            jnp.isfinite(bias_meta_gradient),
            jnp.isfinite(bias_normalizer_candidate),
        )
        new_bias_normalizer = jnp.where(
            valid_bias_meta_update,
            bias_normalizer_candidate,
            state.bias_normalizer,
        )

        # Eq. 5 for bias. Keep inf/inf out of the exponential update.
        safe_bias_v = jnp.maximum(new_bias_normalizer, 1e-38)
        new_bias_step_size = jnp.where(
            jnp.logical_and(valid_bias_meta_update, new_bias_normalizer > 0),
            state.bias_step_size * jnp.exp(mu * bias_meta_gradient / safe_bias_v),
            state.bias_step_size,
        )

        # Clip step-sizes for numerical safety
        new_step_sizes = jnp.clip(new_step_sizes, 1e-8, 1.0)
        new_bias_step_size = jnp.clip(new_bias_step_size, 1e-8, 1.0)

        # Eq. 6-7: Overshoot prevention (joint over weights + bias)
        # M = max(Σ α_i*x_i² + α_bias*x_bias², 1). Normalization is the last
        # operation on α so the overshoot bound holds at update time
        # (Algorithm 5 lines 8-10).
        effective_terms = _finite_scaled_square(new_step_sizes, x)
        bias_effective_step = new_bias_step_size
        if bias_feature is not None:
            bias_effective_step = _finite_scaled_square(new_bias_step_size, bias_feature)
        effective_step = jnp.sum(effective_terms) + bias_effective_step
        m_factor = jnp.maximum(effective_step, 1.0)
        direct_step_sizes = new_step_sizes / m_factor
        direct_bias_step_size = new_bias_step_size / m_factor
        # Terms are nonnegative, so a non-finite direct sum means the true
        # M exceeds float32: recover the division in scaled space instead
        # of zeroing every step size through division by inf.
        m_can_recover = (
            ~jnp.isfinite(effective_step)
            & jnp.all(jnp.isfinite(new_step_sizes))
            & jnp.all(jnp.isfinite(x))
            & jnp.isfinite(new_bias_step_size)
            & (jnp.asarray(True) if bias_feature is None else jnp.isfinite(bias_feature))
        )

        def _recover_m() -> tuple[Array, Array]:
            m_s, e_s = jnp.frexp(new_step_sizes)
            m_x, e_x = jnp.frexp(x)
            term_mantissas = (m_s * m_x) * m_x
            term_exponents = e_s.astype(jnp.int32) + 2 * e_x.astype(jnp.int32)
            m_b, e_b = jnp.frexp(new_bias_step_size)
            if bias_feature is None:
                bias_mantissa = m_b
                bias_exponent = e_b.astype(jnp.int32)
            else:
                m_f, e_f = jnp.frexp(bias_feature)
                bias_mantissa = (m_b * m_f) * m_f
                bias_exponent = e_b.astype(jnp.int32) + 2 * e_f.astype(jnp.int32)
            peak_exponent = jnp.maximum(jnp.max(term_exponents), bias_exponent)
            headroom = max(new_step_sizes.shape[0], 0).bit_length() + 2
            shift = peak_exponent + headroom
            scaled_sum = jnp.sum(
                jnp.ldexp(term_mantissas, term_exponents - shift)
            ) + jnp.ldexp(bias_mantissa, bias_exponent - shift)
            recovered_steps = jnp.ldexp(new_step_sizes, -shift) / scaled_sum
            recovered_bias = jnp.ldexp(new_bias_step_size, -shift) / scaled_sum
            return recovered_steps, recovered_bias

        new_step_sizes, new_bias_step_size = jax.lax.cond(
            m_can_recover,
            _recover_m,
            lambda: (direct_step_sizes, direct_bias_step_size),
        )

        # Weight update with NEW alpha: α_i * δ * x_i
        weight_delta = _finite_three_factor_product(new_step_sizes, error_scalar, x)

        # Bias update: α_bias * δ * x_bias, with the same NEW alpha.
        bias_delta = new_bias_step_size * error_scalar
        if bias_feature is not None:
            bias_delta = bias_delta * bias_feature

        # Trace update: h_i = h_i*(1 - α_i*x_i²) + α_i*δ*x_i
        trace_decay = 1.0 - _finite_scaled_square(new_step_sizes, x)
        trace_candidate = _skip_zero_scale(trace_decay, state.traces) + weight_delta
        new_traces = jnp.where(jnp.isfinite(trace_candidate), trace_candidate, state.traces)

        # Bias h uses the squared feature in its decay, as for every weight.
        bias_trace_step = new_bias_step_size
        if bias_feature is not None:
            bias_trace_step = _finite_scaled_square(new_bias_step_size, bias_feature)
        bias_trace_decay = 1.0 - bias_trace_step
        bias_trace_candidate = _skip_zero_scale(bias_trace_decay, state.bias_trace) + bias_delta
        new_bias_trace = jnp.where(
            jnp.isfinite(bias_trace_candidate),
            bias_trace_candidate,
            state.bias_trace,
        )

        candidate_state = AutostepState(
            step_sizes=new_step_sizes,
            traces=new_traces,
            normalizers=new_normalizers,
            meta_step_size=mu,
            tau=tau,
            bias_step_size=new_bias_step_size,
            bias_trace=new_bias_trace,
            bias_normalizer=new_bias_normalizer,
        )
        candidate_metrics = {
            "mean_step_size": jnp.mean(new_step_sizes),
            "min_step_size": jnp.min(new_step_sizes),
            "max_step_size": jnp.max(new_step_sizes),
            "mean_normalizer": jnp.mean(new_normalizers),
        }

        unused_traces = (mu == 0.0) & (trace_decay == 0.0)
        unused_bias_trace = (mu == 0.0) & (bias_trace_decay == 0.0)
        previous_checked = state.replace(  # type: ignore[attr-defined]
            traces=jnp.where(unused_traces, jnp.zeros_like(state.traces), state.traces),
            bias_trace=jnp.where(
                unused_bias_trace, jnp.zeros_like(state.bias_trace), state.bias_trace
            ),
        )
        meta_ok = jnp.logical_or(mu == 0.0, jnp.all(valid_meta_update))
        bias_meta_ok = jnp.logical_or(mu == 0.0, valid_bias_meta_update)
        update_applied = (
            floating_tree_is_finite(previous_checked)
            & jnp.isfinite(error_scalar)
            & jnp.all(jnp.isfinite(observation))
            & (jnp.asarray(True) if bias_feature is None else jnp.isfinite(bias_feature))
            & meta_ok
            & bias_meta_ok
            & jnp.all(jnp.isfinite(trace_candidate))
            & jnp.isfinite(bias_trace_candidate)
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


class AutostepGTDLambda(Optimizer[AutostepGTDLambdaState]):
    """Autostep-for-GTD(lambda) supervised-limit optimizer.

    Kearney et al. (2019) apply Autostep-style normalized meta-descent in a
    GTD(lambda) setting. Step 1 uses the supervised limit, where ``rho=1`` and
    ``gamma=0``; this wrapper keeps an eligibility-trace state so the public
    name is explicit while reusing the vetted Autostep linear update.
    """

    def __init__(
        self,
        initial_step_size: float = 0.01,
        meta_step_size: float = 0.01,
        tau: float = 10000.0,
        trace_decay: float = 0.0,
    ):
        """Initialize Autostep-for-GTD(lambda).

        Args:
            initial_step_size: Initial per-weight step-size
            meta_step_size: Meta learning rate for adapting step-sizes
            tau: Time constant for Autostep normalizer adaptation
            trace_decay: Eligibility trace decay; ``0`` recovers supervised
                Autostep exactly.
        """
        self._base = Autostep(
            initial_step_size=initial_step_size,
            meta_step_size=meta_step_size,
            tau=tau,
        )
        self._initial_step_size = initial_step_size
        self._meta_step_size = meta_step_size
        self._tau = tau
        self._trace_decay = trace_decay

    def to_config(self) -> dict[str, Any]:
        """Serialize configuration to dict."""
        return {
            "type": "AutostepGTDLambda",
            "initial_step_size": self._initial_step_size,
            "meta_step_size": self._meta_step_size,
            "tau": self._tau,
            "trace_decay": self._trace_decay,
        }

    def init(self, feature_dim: int) -> AutostepGTDLambdaState:
        """Initialize optimizer state."""
        feature_dim = _require_int32("feature_dim", feature_dim, minimum=1)
        _require_float32_state("AutostepGTDLambda state", 4 * feature_dim + 7)
        _require_float32_update_working_set(
            "AutostepGTDLambda update working set", 40 * feature_dim + 8
        )
        base_state = self._base.init(feature_dim)
        return AutostepGTDLambdaState(
            step_sizes=base_state.step_sizes,
            traces=base_state.traces,
            normalizers=base_state.normalizers,
            eligibility_traces=jnp.zeros(feature_dim, dtype=jnp.float32),
            meta_step_size=base_state.meta_step_size,
            tau=base_state.tau,
            trace_decay=jnp.array(self._trace_decay, dtype=jnp.float32),
            bias_step_size=base_state.bias_step_size,
            bias_trace=base_state.bias_trace,
            bias_normalizer=base_state.bias_normalizer,
            bias_eligibility_trace=jnp.array(0.0, dtype=jnp.float32),
        )

    def update(
        self,
        state: AutostepGTDLambdaState,
        error: Array,
        observation: Array,
    ) -> OptimizerUpdate:
        """Compute one supervised-limit Autostep-for-GTD(lambda) update."""
        eligibility = _skip_zero_scale(state.trace_decay, state.eligibility_traces) + observation
        bias_eligibility = _skip_zero_scale(state.trace_decay, state.bias_eligibility_trace) + 1.0
        base_state = AutostepState(
            step_sizes=state.step_sizes,
            traces=state.traces,
            normalizers=state.normalizers,
            meta_step_size=state.meta_step_size,
            tau=state.tau,
            bias_step_size=state.bias_step_size,
            bias_trace=state.bias_trace,
            bias_normalizer=state.bias_normalizer,
        )
        base_update = self._base._update_with_bias_feature(
            base_state, error, eligibility, bias_eligibility
        )
        new_base_state = cast(AutostepState, base_update.new_state)
        candidate_state = AutostepGTDLambdaState(
            step_sizes=new_base_state.step_sizes,
            traces=new_base_state.traces,
            normalizers=new_base_state.normalizers,
            eligibility_traces=eligibility,
            meta_step_size=new_base_state.meta_step_size,
            tau=new_base_state.tau,
            trace_decay=state.trace_decay,
            bias_step_size=new_base_state.bias_step_size,
            bias_trace=new_base_state.bias_trace,
            bias_normalizer=new_base_state.bias_normalizer,
            bias_eligibility_trace=bias_eligibility,
        )
        previous_checked = state
        if self._trace_decay == 0.0:
            previous_checked = state.replace(  # type: ignore[attr-defined]
                eligibility_traces=jnp.zeros_like(state.eligibility_traces),
                bias_eligibility_trace=jnp.zeros_like(state.bias_eligibility_trace),
            )
        update_applied = (
            base_update.update_applied
            & floating_tree_is_finite(previous_checked)
            & jnp.all(jnp.isfinite(observation))
            & floating_tree_is_finite(candidate_state)
        )
        new_state = select_transaction(update_applied, candidate_state, state)
        return OptimizerUpdate(
            weight_delta=neutralize_array(update_applied, base_update.weight_delta),
            bias_delta=neutralize_array(update_applied, base_update.bias_delta),
            new_state=new_state,
            metrics=neutralize_metrics(update_applied, base_update.metrics),
            update_applied=update_applied,
        )


class ObGD(Optimizer[ObGDState]):
    """Observation-bounded Gradient Descent optimizer.

    ObGD prevents overshooting by dynamically bounding the effective step-size
    based on the magnitude of the prediction error and eligibility traces.
    When the combined update magnitude would be too large, the step-size is
    scaled down to prevent the prediction from overshooting the target.

    This is the deep-network generalization of Autostep's overshooting
    prevention, designed for streaming reinforcement learning.

    For supervised learning (gamma=0, lamda=0), traces equal the current
    observation each step, making ObGD equivalent to LMS with dynamic
    step-size bounding.

    The ObGD algorithm:

    1. Update traces: ``z = gamma * lamda * z + observation``
    2. Compute bound: ``M = alpha * kappa * max(|error|, 1) * (||z_w||_1 + |z_b|)``
    3. Effective step: ``alpha_eff = min(alpha, alpha / M)`` (i.e. ``alpha / max(M, 1)``)
    4. Weight delta: ``delta_w = alpha_eff * error * z_w``
    5. Bias delta: ``delta_b = alpha_eff * error * z_b``

    Reference: Elsayed et al. 2024, "Streaming Deep Reinforcement Learning
    Finally Works"

    Attributes:
        step_size: Base learning rate alpha
        kappa: Bounding sensitivity parameter (higher = more conservative)
        gamma: Discount factor for trace decay (0 for supervised learning)
        lamda: Eligibility trace decay parameter (0 for supervised learning)
    """

    def __init__(
        self,
        step_size: float = 1.0,
        kappa: float = 2.0,
        gamma: float = 0.0,
        lamda: float = 0.0,
    ):
        """Initialize ObGD optimizer.

        Args:
            step_size: Base learning rate (default: 1.0)
            kappa: Bounding sensitivity parameter (default: 2.0)
            gamma: Discount factor for trace decay (default: 0.0 for supervised)
            lamda: Eligibility trace decay parameter (default: 0.0 for supervised)

        Raises:
            ValueError: If ``step_size`` is not a finite non-bool positive real,
                ``kappa`` is not a finite non-bool nonnegative real, or
                ``gamma`` / ``lamda`` are not finite non-bool reals in ``[0, 1]``.
        """
        self._step_size = validated_float32_scalar("step_size", step_size, positive=True)
        self._kappa = validated_float32_scalar("kappa", kappa, lower=0.0)
        self._gamma = validated_float32_scalar("gamma", gamma, lower=0.0, upper=1.0)
        self._lamda = validated_float32_scalar("lamda", lamda, lower=0.0, upper=1.0)

    def to_config(self) -> dict[str, Any]:
        """Serialize configuration to dict."""
        return {
            "type": "ObGD",
            "step_size": self._step_size,
            "kappa": self._kappa,
            "gamma": self._gamma,
            "lamda": self._lamda,
        }

    def init(self, feature_dim: int) -> ObGDState:
        """Initialize ObGD state.

        Args:
            feature_dim: Dimension of weight vector

        Returns:
            ObGD state with eligibility traces
        """
        feature_dim = _require_int32("feature_dim", feature_dim, minimum=1)
        _require_float32_state("ObGD state", feature_dim + 5)
        _require_float32_update_working_set("ObGD update working set", 12 * feature_dim + 8)
        return ObGDState(
            step_size=jnp.array(self._step_size, dtype=jnp.float32),
            kappa=jnp.array(self._kappa, dtype=jnp.float32),
            traces=jnp.zeros(feature_dim, dtype=jnp.float32),
            bias_trace=jnp.array(0.0, dtype=jnp.float32),
            gamma=jnp.array(self._gamma, dtype=jnp.float32),
            lamda=jnp.array(self._lamda, dtype=jnp.float32),
        )

    def update(
        self,
        state: ObGDState,
        error: Array,
        observation: Array,
    ) -> OptimizerUpdate:
        """Compute ObGD weight update with overshooting prevention.

        The bounding mechanism scales down the step-size when the combined
        effect of error magnitude, trace norm, and step-size would cause
        the prediction to overshoot the target.

        Args:
            state: Current ObGD state
            error: Prediction error (target - prediction)
            observation: Current observation/feature vector

        Returns:
            OptimizerUpdate with bounded weight deltas and updated state
        """
        error_scalar = jnp.squeeze(error)
        alpha = state.step_size
        kappa = state.kappa

        # Update eligibility traces: z = gamma * lamda * z + observation.
        # Skip 0 * inf before adding the current observation.
        decay_scale = jnp.where(
            (state.gamma == 0.0) | (state.lamda == 0.0),
            jnp.zeros_like(state.gamma),
            state.gamma * state.lamda,
        )
        new_traces = _skip_zero_scale(decay_scale, state.traces) + observation
        new_bias_trace = _skip_zero_scale(decay_scale, state.bias_trace) + 1.0

        # Compute z_sum (L1 norm of all traces)
        z_sum = jnp.sum(jnp.abs(new_traces)) + jnp.abs(new_bias_trace)

        # Compute bounding factor: M = alpha * kappa * max(|error|, 1) * z_sum
        delta_bar = jnp.maximum(jnp.abs(error_scalar), 1.0)
        direct_dot = _skip_zero_scale(kappa, delta_bar * z_sum * alpha)
        rearranged_dot = jnp.where(
            jnp.isfinite(delta_bar * alpha),
            _skip_zero_scale(kappa, (delta_bar * alpha) * z_sum),
            _skip_zero_scale(kappa, delta_bar * (z_sum * alpha)),
        )
        dot_product = jnp.where(jnp.isfinite(direct_dot), direct_dot, rearranged_dot)

        # Effective step-size: alpha / max(M, 1)
        alpha_eff = alpha / jnp.maximum(dot_product, 1.0)

        # Preserve the committed no-op when both the bound and a raw
        # error-times-trace product overflow. Other NaNs remain visible.
        collapsed = alpha_eff == 0
        raw_weight_step = error_scalar * new_traces
        raw_bias_step = error_scalar * new_bias_trace
        direct_weight_delta = zero_if_collapsed_infinity(
            alpha_eff * raw_weight_step,
            raw_weight_step,
            collapsed,
        )
        rearranged_weight_delta = jnp.where(
            jnp.isfinite(alpha_eff * error_scalar),
            zero_if_collapsed_infinity(
                (alpha_eff * error_scalar) * new_traces,
                new_traces,
                collapsed,
            ),
            zero_if_collapsed_infinity(
                error_scalar * (alpha_eff * new_traces),
                error_scalar,
                collapsed,
            ),
        )
        weight_delta = jnp.where(
            jnp.isfinite(direct_weight_delta),
            direct_weight_delta,
            rearranged_weight_delta,
        )
        direct_bias_delta = zero_if_collapsed_infinity(
            alpha_eff * raw_bias_step,
            raw_bias_step,
            collapsed,
        )
        rearranged_bias_delta = jnp.where(
            jnp.isfinite(alpha_eff * error_scalar),
            zero_if_collapsed_infinity(
                (alpha_eff * error_scalar) * new_bias_trace,
                new_bias_trace,
                collapsed,
            ),
            zero_if_collapsed_infinity(
                error_scalar * (alpha_eff * new_bias_trace),
                error_scalar,
                collapsed,
            ),
        )
        bias_delta = jnp.where(
            jnp.isfinite(direct_bias_delta),
            direct_bias_delta,
            rearranged_bias_delta,
        )

        # A subnormal parameter can flush to zero before the bound overflows.
        # Keep the direct policy whenever a raw error-times-trace step is nonfinite.
        small_alpha = _subnormal_significand(alpha) != 0
        small_kappa = _subnormal_significand(kappa) != 0
        recover = (
            (jnp.isposinf(dot_product) | small_alpha | small_kappa)
            & jnp.isfinite(alpha)
            & ((alpha > 0) | small_alpha)
            & jnp.isfinite(kappa)
            & (kappa >= 0)
            & jnp.isfinite(error_scalar)
            & jnp.all(jnp.isfinite(raw_weight_step))
            & jnp.isfinite(raw_bias_step)
        )

        def factored() -> tuple[Array, Array, Array, Array]:
            mantissa, exponent, bound = _factored_obgd_scale(
                (new_traces, new_bias_trace), delta_bar, kappa, alpha, dtype=alpha_eff.dtype
            )
            effective = jnp.ldexp(mantissa, exponent)
            if alpha.dtype == alpha_eff.dtype:
                # Reconstructing an unchanged subnormal step size can flush it to zero.
                effective = jnp.where(bound > 1.0, effective, alpha)
            return (
                _apply_factored_scale(raw_weight_step, mantissa, exponent),
                _apply_factored_scale(raw_bias_step, mantissa, exponent),
                effective,
                bound,
            )

        direct = (weight_delta, bias_delta, alpha_eff, dot_product)
        weight_delta, bias_delta, alpha_eff, dot_product = jax.lax.cond(
            recover, factored, lambda: direct
        )

        candidate_state = ObGDState(
            step_size=alpha,
            kappa=kappa,
            traces=new_traces,
            bias_trace=new_bias_trace,
            gamma=state.gamma,
            lamda=state.lamda,
        )
        inputs_finite = (
            jnp.isfinite(error_scalar)
            & jnp.all(jnp.isfinite(new_traces))
            & jnp.isfinite(new_bias_trace)
        )
        candidate_metrics = {
            "step_size": alpha,
            "effective_step_size": alpha_eff,
            "bounding_factor": jnp.where(
                inputs_finite & jnp.isposinf(dot_product),
                jnp.asarray(np.finfo(np.float32).max, dtype=jnp.float32),
                dot_product,
            ),
        }

        previous_checked = state
        if self._gamma == 0.0 or self._lamda == 0.0:
            previous_checked = state.replace(  # type: ignore[attr-defined]
                traces=jnp.zeros_like(state.traces),
                bias_trace=jnp.zeros_like(state.bias_trace),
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
# TD Optimizers (for Step 3+ of Alberta Plan)
# =============================================================================


@chex.dataclass(frozen=True)
class TDOptimizerUpdate:
    """Result of a TD optimizer update step.

    Attributes:
        weight_delta: Change to apply to weights
        bias_delta: Change to apply to bias
        new_state: Updated optimizer state
        metrics: Dictionary of metrics for logging
    """

    weight_delta: Float[Array, " feature_dim"]
    bias_delta: Float[Array, ""]
    new_state: TDIDBDState | AutoTDIDBDState
    metrics: dict[str, Array]
    update_applied: Bool[Array, ""]


class TDOptimizer[StateT: (TDIDBDState, AutoTDIDBDState)](ABC):
    """Base class for TD optimizers.

    TD optimizers handle temporal-difference learning with eligibility traces.
    They take TD error and both current and next observations as input.
    """

    @abstractmethod
    def init(self, feature_dim: int) -> StateT:
        """Initialize optimizer state.

        Args:
            feature_dim: Dimension of weight vector

        Returns:
            Initial optimizer state
        """
        ...

    @abstractmethod
    def update(
        self,
        state: StateT,
        td_error: Array,
        observation: Array,
        next_observation: Array,
        gamma: Array,
    ) -> TDOptimizerUpdate:
        """Compute weight updates given TD error.

        Args:
            state: Current optimizer state
            td_error: TD error delta = R + gamma*V(s') - V(s)
            observation: Current observation phi(s)
            next_observation: Next observation phi(s')
            gamma: Discount factor gamma (0 at terminal)

        Returns:
            TDOptimizerUpdate with deltas and new state
        """
        ...


class TDIDBD(TDOptimizer[TDIDBDState]):
    """TD-IDBD optimizer for temporal-difference learning.

    Extends IDBD to TD learning with eligibility traces. Maintains per-weight
    adaptive step-sizes that are meta-learned based on gradient correlation
    in the TD setting.

    Two variants are supported:
    - Semi-gradient (default): Uses only phi(s) in meta-update, more stable
    - Ordinary gradient: Uses both phi(s) and phi(s'), more accurate but sensitive

    Reference: Kearney et al. 2019, "Learning Feature Relevance Through Step Size
    Adaptation in Temporal-Difference Learning"

    Attributes:
        initial_step_size: Initial per-weight step-size
        meta_step_size: Meta learning rate theta
        trace_decay: Eligibility trace decay lambda
        use_semi_gradient: If True, use semi-gradient variant (default)
    """

    def __init__(
        self,
        initial_step_size: float = 0.01,
        meta_step_size: float = 0.01,
        trace_decay: float = 0.0,
        use_semi_gradient: bool = True,
    ):
        """Initialize TD-IDBD optimizer.

        Args:
            initial_step_size: Initial value for per-weight step-sizes
            meta_step_size: Meta learning rate theta for adapting step-sizes
            trace_decay: Eligibility trace decay lambda (0 = TD(0))
            use_semi_gradient: If True, use semi-gradient variant (recommended)
        """
        self._initial_step_size = initial_step_size
        self._meta_step_size = meta_step_size
        self._trace_decay = trace_decay
        self._use_semi_gradient = use_semi_gradient

    def init(self, feature_dim: int) -> TDIDBDState:
        """Initialize TD-IDBD state.

        Args:
            feature_dim: Dimension of weight vector

        Returns:
            TD-IDBD state with per-weight step-sizes, traces, and h traces
        """
        feature_dim = _require_int32("feature_dim", feature_dim, minimum=1)
        _require_float32_state("TDIDBD state", 3 * feature_dim + 6)
        _require_float32_update_working_set(
            "TDIDBD update working set", 22 * feature_dim + 8
        )
        log_step_size = finite_float32_log(self._initial_step_size)
        return TDIDBDState(
            log_step_sizes=jnp.full(feature_dim, log_step_size, dtype=jnp.float32),
            eligibility_traces=jnp.zeros(feature_dim, dtype=jnp.float32),
            h_traces=jnp.zeros(feature_dim, dtype=jnp.float32),
            meta_step_size=jnp.array(self._meta_step_size, dtype=jnp.float32),
            trace_decay=jnp.array(self._trace_decay, dtype=jnp.float32),
            bias_log_step_size=jnp.array(log_step_size, dtype=jnp.float32),
            bias_eligibility_trace=jnp.array(0.0, dtype=jnp.float32),
            bias_h_trace=jnp.array(0.0, dtype=jnp.float32),
            previous_gamma=jnp.array(1.0, dtype=jnp.float32),
        )

    def update(
        self,
        state: TDIDBDState,
        td_error: Array,
        observation: Array,
        next_observation: Array,
        gamma: Array,
    ) -> TDOptimizerUpdate:
        """Compute TD-IDBD weight update with adaptive step-sizes.

        Implements Algorithm 3 (semi-gradient) or Algorithm 4 (ordinary gradient)
        from Kearney et al. 2019.

        Args:
            state: Current TD-IDBD state
            td_error: TD error delta = R + gamma*V(s') - V(s)
            observation: Current observation phi(s)
            next_observation: Next observation phi(s')
            gamma: Discount factor gamma (0 at terminal)

        Returns:
            TDOptimizerUpdate with weight deltas and updated state
        """
        delta = jnp.squeeze(td_error)
        theta = state.meta_step_size
        lam = state.trace_decay
        gamma_scalar = jnp.squeeze(gamma)

        if self._use_semi_gradient:
            gradient_correlation = _finite_three_factor_product(
                delta, observation, state.h_traces
            )
            meta_delta = theta * gradient_correlation
        else:
            feature_diff = _skip_zero_scale(gamma_scalar, next_observation) - observation
            gradient_correlation = _finite_three_factor_product(
                delta, feature_diff, state.h_traces
            )
            meta_delta = -theta * gradient_correlation

        new_log_step_sizes = jnp.where(
            jnp.isfinite(meta_delta),
            jnp.clip(state.log_step_sizes + meta_delta, -10.0, 2.0),
            state.log_step_sizes,
        )
        new_alphas = jnp.exp(new_log_step_sizes)

        # The trace decays by the PRIOR call's discount (state.previous_gamma =
        # gamma_t, the discount into S_t); only the TD-error bootstrap and the
        # ordinary-gradient feature difference use this call's gamma_{t+1}.
        decay_scale = jnp.where(
            (state.previous_gamma == 0.0) | (lam == 0.0),
            jnp.zeros_like(state.previous_gamma),
            state.previous_gamma * lam,
        )
        new_eligibility_traces = (
            _skip_zero_scale(decay_scale, state.eligibility_traces) + observation
        )
        weight_delta = _finite_three_factor_product(new_alphas, delta, new_eligibility_traces)

        if self._use_semi_gradient:
            h_decay = jnp.maximum(
                0.0,
                1.0
                - _finite_three_factor_product(new_alphas, observation, new_eligibility_traces),
            )
            new_h_traces = state.h_traces * h_decay + weight_delta
        else:
            feature_diff = _skip_zero_scale(gamma_scalar, next_observation) - observation
            h_decay = jnp.maximum(
                0.0,
                1.0
                + _finite_three_factor_product(new_alphas, new_eligibility_traces, feature_diff),
            )
            new_h_traces = state.h_traces * h_decay + weight_delta

        # Bias updates
        if self._use_semi_gradient:
            bias_gradient_correlation = delta * state.bias_h_trace
            bias_meta_delta = theta * bias_gradient_correlation
        else:
            bias_feature_diff = gamma_scalar - 1.0
            bias_gradient_correlation = _finite_three_factor_product(
                delta, bias_feature_diff, state.bias_h_trace
            )
            bias_meta_delta = -theta * bias_gradient_correlation

        new_bias_log_step_size = jnp.where(
            jnp.isfinite(bias_meta_delta),
            jnp.clip(state.bias_log_step_size + bias_meta_delta, -10.0, 2.0),
            state.bias_log_step_size,
        )
        new_bias_alpha = jnp.exp(new_bias_log_step_size)

        new_bias_eligibility_trace = (
            _skip_zero_scale(decay_scale, state.bias_eligibility_trace) + 1.0
        )
        bias_delta = _finite_three_factor_product(
            new_bias_alpha, delta, new_bias_eligibility_trace
        )

        if self._use_semi_gradient:
            bias_h_decay = jnp.maximum(0.0, 1.0 - new_bias_alpha * new_bias_eligibility_trace)
            new_bias_h_trace = state.bias_h_trace * bias_h_decay + bias_delta
        else:
            bias_feature_diff = gamma_scalar - 1.0
            bias_h_decay = jnp.maximum(
                0.0,
                1.0
                + _finite_three_factor_product(
                    new_bias_alpha, new_bias_eligibility_trace, bias_feature_diff
                ),
            )
            new_bias_h_trace = state.bias_h_trace * bias_h_decay + bias_delta

        candidate_state = TDIDBDState(
            log_step_sizes=new_log_step_sizes,
            eligibility_traces=new_eligibility_traces,
            h_traces=new_h_traces,
            meta_step_size=theta,
            trace_decay=lam,
            bias_log_step_size=new_bias_log_step_size,
            bias_eligibility_trace=new_bias_eligibility_trace,
            bias_h_trace=new_bias_h_trace,
            previous_gamma=gamma_scalar.astype(jnp.float32),
        )
        candidate_metrics = {
            "mean_step_size": jnp.mean(new_alphas),
            "min_step_size": jnp.min(new_alphas),
            "max_step_size": jnp.max(new_alphas),
            "mean_eligibility_trace": jnp.mean(jnp.abs(new_eligibility_traces)),
        }

        inputs_valid = (
            jnp.isfinite(delta)
            & jnp.all(jnp.isfinite(observation))
            & (jnp.all(jnp.isfinite(next_observation)) | (gamma_scalar == 0.0))
            & jnp.isfinite(gamma_scalar)
        )
        # Leftover traces that this update discards (decay 0) must not veto it.
        previous_checked = state.replace(  # type: ignore[attr-defined]
            eligibility_traces=jnp.where(
                decay_scale == 0.0,
                jnp.zeros_like(state.eligibility_traces),
                state.eligibility_traces,
            ),
            bias_eligibility_trace=jnp.where(
                decay_scale == 0.0,
                jnp.zeros_like(state.bias_eligibility_trace),
                state.bias_eligibility_trace,
            ),
        )
        update_applied = (
            floating_tree_is_finite(previous_checked)
            & inputs_valid
            & jnp.all(jnp.isfinite(meta_delta))
            & jnp.isfinite(bias_meta_delta)
            & jnp.all(jnp.isfinite(weight_delta))
            & jnp.isfinite(bias_delta)
            & floating_tree_is_finite(candidate_state)
            & floating_tree_is_finite(candidate_metrics)
        )
        new_state = select_transaction(update_applied, candidate_state, state)
        metrics = neutralize_metrics(update_applied, candidate_metrics)

        return TDOptimizerUpdate(
            weight_delta=neutralize_array(update_applied, weight_delta),
            bias_delta=neutralize_array(update_applied, bias_delta),
            new_state=new_state,
            metrics=metrics,
            update_applied=update_applied,
        )


class AutoTDIDBD(TDOptimizer[AutoTDIDBDState]):
    """AutoStep-style normalized TD-IDBD optimizer.

    Adds AutoStep-style normalization to TDIDBD for improved stability and
    reduced sensitivity to the meta step-size theta.

    Reference: Kearney et al. 2019, Algorithm 6 "AutoStep Style Normalized TIDBD(lambda)"

    The bias is the weight of a constant feature 1, so the effective step-size
    normalizer M of line 10 is computed over the weights and the bias together.

    Attributes:
        initial_step_size: Initial per-weight step-size
        meta_step_size: Meta learning rate theta
        trace_decay: Eligibility trace decay lambda
        normalizer_decay: Decay parameter tau for normalizers
    """

    def __init__(
        self,
        initial_step_size: float = 0.01,
        meta_step_size: float = 0.01,
        trace_decay: float = 0.0,
        normalizer_decay: float = 10000.0,
    ):
        """Initialize AutoTDIDBD optimizer.

        Args:
            initial_step_size: Initial value for per-weight step-sizes
            meta_step_size: Meta learning rate theta for adapting step-sizes
            trace_decay: Eligibility trace decay lambda (0 = TD(0))
            normalizer_decay: Decay parameter tau for normalizers (default: 10000)
        """
        self._initial_step_size = initial_step_size
        self._meta_step_size = meta_step_size
        self._trace_decay = trace_decay
        self._normalizer_decay = normalizer_decay

    def init(self, feature_dim: int) -> AutoTDIDBDState:
        """Initialize AutoTDIDBD state.

        Args:
            feature_dim: Dimension of weight vector

        Returns:
            AutoTDIDBD state with per-weight step-sizes, traces, h traces, and normalizers
        """
        feature_dim = _require_int32("feature_dim", feature_dim, minimum=1)
        _require_float32_state("AutoTDIDBD state", 4 * feature_dim + 8)
        _require_float32_update_working_set(
            "AutoTDIDBD update working set", 32 * feature_dim + 8
        )
        log_step_size = finite_float32_log(self._initial_step_size)
        return AutoTDIDBDState(
            log_step_sizes=jnp.full(feature_dim, log_step_size, dtype=jnp.float32),
            eligibility_traces=jnp.zeros(feature_dim, dtype=jnp.float32),
            h_traces=jnp.zeros(feature_dim, dtype=jnp.float32),
            normalizers=jnp.ones(feature_dim, dtype=jnp.float32),
            meta_step_size=jnp.array(self._meta_step_size, dtype=jnp.float32),
            trace_decay=jnp.array(self._trace_decay, dtype=jnp.float32),
            normalizer_decay=jnp.array(self._normalizer_decay, dtype=jnp.float32),
            bias_log_step_size=jnp.array(log_step_size, dtype=jnp.float32),
            bias_eligibility_trace=jnp.array(0.0, dtype=jnp.float32),
            bias_h_trace=jnp.array(0.0, dtype=jnp.float32),
            bias_normalizer=jnp.array(1.0, dtype=jnp.float32),
            previous_gamma=jnp.array(1.0, dtype=jnp.float32),
        )

    def update(
        self,
        state: AutoTDIDBDState,
        td_error: Array,
        observation: Array,
        next_observation: Array,
        gamma: Array,
    ) -> TDOptimizerUpdate:
        """Compute AutoTDIDBD weight update with normalized adaptive step-sizes.

        Implements Algorithm 6 from Kearney et al. 2019.

        Args:
            state: Current AutoTDIDBD state
            td_error: TD error delta = R + gamma*V(s') - V(s)
            observation: Current observation phi(s)
            next_observation: Next observation phi(s')
            gamma: Discount factor gamma (0 at terminal)

        Returns:
            TDOptimizerUpdate with weight deltas and updated state
        """
        delta = jnp.squeeze(td_error)
        theta = state.meta_step_size
        lam = state.trace_decay
        tau = state.normalizer_decay
        gamma_scalar = jnp.squeeze(gamma)

        feature_diff = _skip_zero_scale(gamma_scalar, next_observation) - observation
        alphas = jnp.exp(state.log_step_sizes)

        # Update normalizers
        abs_weight_update = jnp.abs(
            _finite_three_factor_product(delta, feature_diff, state.h_traces)
        )
        normalizer_decay_direct = (
            (1.0 / tau)
            * alphas
            * feature_diff
            * state.eligibility_traces
            * (
                jnp.abs(_finite_three_factor_product(delta, observation, state.h_traces))
                - state.normalizers
            )
        )
        normalizer_decay_term = jnp.where(
            jnp.isfinite(normalizer_decay_direct),
            normalizer_decay_direct,
            _finite_three_factor_product(
                _finite_three_factor_product(alphas, feature_diff, state.eligibility_traces),
                1.0 / tau,
                jnp.abs(_finite_three_factor_product(delta, observation, state.h_traces))
                - state.normalizers,
            ),
        )
        new_normalizers = jnp.maximum(abs_weight_update, state.normalizers - normalizer_decay_term)
        new_normalizers = jnp.maximum(new_normalizers, 1e-8)

        # Normalized meta-update
        normalized_gradient = (
            _finite_three_factor_product(delta, feature_diff, state.h_traces)
            / new_normalizers
        )
        new_log_step_sizes = state.log_step_sizes - theta * normalized_gradient

        # Bias normalizer and meta-update: the bias is the weight of a
        # constant feature 1, so its feature difference is gamma - 1.
        bias_alpha = jnp.exp(state.bias_log_step_size)
        bias_feature_diff = gamma_scalar - 1.0

        abs_bias_weight_update = jnp.abs(
            _finite_three_factor_product(delta, bias_feature_diff, state.bias_h_trace)
        )
        bias_normalizer_decay_direct = (
            (1.0 / tau)
            * bias_alpha
            * bias_feature_diff
            * state.bias_eligibility_trace
            * (jnp.abs(delta * state.bias_h_trace) - state.bias_normalizer)
        )
        bias_normalizer_decay_term = jnp.where(
            jnp.isfinite(bias_normalizer_decay_direct),
            bias_normalizer_decay_direct,
            _finite_three_factor_product(
                _finite_three_factor_product(
                    bias_alpha, bias_feature_diff, state.bias_eligibility_trace
                ),
                1.0 / tau,
                jnp.abs(delta * state.bias_h_trace) - state.bias_normalizer,
            ),
        )
        new_bias_normalizer = jnp.maximum(
            abs_bias_weight_update, state.bias_normalizer - bias_normalizer_decay_term
        )
        new_bias_normalizer = jnp.maximum(new_bias_normalizer, 1e-8)

        normalized_bias_gradient = (
            _finite_three_factor_product(delta, bias_feature_diff, state.bias_h_trace)
            / new_bias_normalizer
        )
        new_bias_log_step_size = state.bias_log_step_size - theta * normalized_bias_gradient

        # Effective step-size normalization (Algorithm 6 line 10): one M over
        # the weights and the bias, so together they cannot overshoot.
        log_normalization = _effective_step_log_normalization(
            new_log_step_sizes,
            feature_diff,
            state.eligibility_traces,
            new_bias_log_step_size,
            bias_feature_diff,
            state.bias_eligibility_trace,
        )
        new_log_step_sizes = new_log_step_sizes - log_normalization
        new_bias_log_step_size = new_bias_log_step_size - log_normalization

        new_log_step_sizes = jnp.clip(new_log_step_sizes, -10.0, 2.0)
        new_alphas = jnp.exp(new_log_step_sizes)

        # The trace decays by the PRIOR call's discount (state.previous_gamma =
        # gamma_t, the discount into S_t); only the TD-error bootstrap and the
        # ordinary-gradient feature difference use this call's gamma_{t+1}.
        decay_scale = jnp.where(
            (state.previous_gamma == 0.0) | (lam == 0.0),
            jnp.zeros_like(state.previous_gamma),
            state.previous_gamma * lam,
        )
        new_eligibility_traces = (
            _skip_zero_scale(decay_scale, state.eligibility_traces) + observation
        )
        weight_delta = _finite_three_factor_product(new_alphas, delta, new_eligibility_traces)

        # Update h traces
        h_decay = jnp.maximum(
            0.0,
            1.0 + _finite_three_factor_product(new_alphas, feature_diff, new_eligibility_traces),
        )
        new_h_traces = state.h_traces * h_decay + weight_delta

        # Bias updates
        new_bias_log_step_size = jnp.clip(new_bias_log_step_size, -10.0, 2.0)
        new_bias_alpha = jnp.exp(new_bias_log_step_size)

        new_bias_eligibility_trace = (
            _skip_zero_scale(decay_scale, state.bias_eligibility_trace) + 1.0
        )
        bias_delta = _finite_three_factor_product(
            new_bias_alpha, delta, new_bias_eligibility_trace
        )

        bias_h_decay = jnp.maximum(
            0.0,
            1.0
            + _finite_three_factor_product(
                new_bias_alpha, bias_feature_diff, new_bias_eligibility_trace
            ),
        )
        new_bias_h_trace = state.bias_h_trace * bias_h_decay + bias_delta

        candidate_state = AutoTDIDBDState(
            log_step_sizes=new_log_step_sizes,
            eligibility_traces=new_eligibility_traces,
            h_traces=new_h_traces,
            normalizers=new_normalizers,
            meta_step_size=theta,
            trace_decay=lam,
            normalizer_decay=tau,
            bias_log_step_size=new_bias_log_step_size,
            bias_eligibility_trace=new_bias_eligibility_trace,
            bias_h_trace=new_bias_h_trace,
            bias_normalizer=new_bias_normalizer,
            previous_gamma=gamma_scalar.astype(jnp.float32),
        )
        candidate_metrics = {
            "mean_step_size": jnp.mean(new_alphas),
            "min_step_size": jnp.min(new_alphas),
            "max_step_size": jnp.max(new_alphas),
            "mean_eligibility_trace": jnp.mean(jnp.abs(new_eligibility_traces)),
            "mean_normalizer": jnp.mean(new_normalizers),
        }

        inputs_valid = (
            jnp.isfinite(delta)
            & jnp.all(jnp.isfinite(observation))
            & (jnp.all(jnp.isfinite(next_observation)) | (gamma_scalar == 0.0))
            & jnp.isfinite(gamma_scalar)
        )
        # Leftover traces that this update discards (decay 0) must not veto it.
        previous_checked = state.replace(  # type: ignore[attr-defined]
            eligibility_traces=jnp.where(
                decay_scale == 0.0,
                jnp.zeros_like(state.eligibility_traces),
                state.eligibility_traces,
            ),
            bias_eligibility_trace=jnp.where(
                decay_scale == 0.0,
                jnp.zeros_like(state.bias_eligibility_trace),
                state.bias_eligibility_trace,
            ),
        )
        update_applied = (
            floating_tree_is_finite(previous_checked)
            & inputs_valid
            & jnp.all(jnp.isfinite(weight_delta))
            & jnp.isfinite(bias_delta)
            & floating_tree_is_finite(candidate_state)
            & floating_tree_is_finite(candidate_metrics)
        )
        new_state = select_transaction(update_applied, candidate_state, state)
        metrics = neutralize_metrics(update_applied, candidate_metrics)

        return TDOptimizerUpdate(
            weight_delta=neutralize_array(update_applied, weight_delta),
            bias_delta=neutralize_array(update_applied, bias_delta),
            new_state=new_state,
            metrics=metrics,
            update_applied=update_applied,
        )


# =============================================================================
# Config serialization dispatchers
# =============================================================================

_OPTIMIZER_REGISTRY: dict[str, type] = {
    "LMS": LMS,
    "IDBD": IDBD,
    "Autostep": Autostep,
    "AutostepGTDLambda": AutostepGTDLambda,
    "ObGD": ObGD,
}

_OPTIONAL_OPTIMIZER_CONFIG_FIELDS: dict[str, frozenset[str]] = {
    # The default mode predates this serialized field, so canonical current
    # configs include it only when the non-default mode is selected.
    "IDBD": frozenset({"h_decay_mode"}),
}

_BOUNDER_REGISTRY: dict[str, type] = {
    "ObGDBounding": ObGDBounding,
    "AdaptiveObGDBounding": AdaptiveObGDBounding,
    "AGCBounding": AGCBounding,
}


def _ensure_registry_extras() -> None:
    """Register optimizers defined outside this module.

    ``baseline_optimizers`` imports from this module, so registering its
    classes at import time would create a circular import. All
    externally-defined optimizers (including ``SwiftTD``) are therefore
    added lazily on the first ``optimizer_from_config`` call.
    """
    if "SwiftTD" in _OPTIMIZER_REGISTRY:
        return
    from alberta_framework.core.baseline_optimizers import (
        NADALINE,
        AdaGain,
        Adam,
        RMSprop,
    )
    from alberta_framework.core.swift_td import SwiftTD

    _OPTIMIZER_REGISTRY.update(
        {
            "AdaGain": AdaGain,
            "Adam": Adam,
            "RMSprop": RMSprop,
            "NADALINE": NADALINE,
            "SwiftTD": SwiftTD,
        }
    )


def optimizer_from_config(config: dict[str, Any]) -> Optimizer[Any]:
    """Reconstruct an optimizer from a config dict.

    Args:
        config: Dict with ``"type"`` key and constructor kwargs

    Returns:
        Reconstructed optimizer instance

    Raises:
        ValueError: If the optimizer type is unknown
    """
    _ensure_registry_extras()
    config = dict(config)
    if any(type(key) is not str for key in config):
        raise ValueError("optimizer config must use exact string keys")
    if "type" not in config:
        raise ValueError("optimizer config fields do not match the schema")
    type_name = config.pop("type")
    host_type = _require_exact_str("type_name", type_name)
    cls = _OPTIMIZER_REGISTRY.get(host_type)
    if cls is None:
        raise ValueError(f"Unknown optimizer type: '{host_type}'")
    required_fields = set(cls().to_config())
    allowed_fields = required_fields | _OPTIONAL_OPTIMIZER_CONFIG_FIELDS.get(
        host_type, frozenset()
    )
    observed_fields = {"type", *config}
    if host_type == "Adam" and observed_fields == required_fields - {"weight_decay"}:
        # Adam configs written before weight decay was added have one explicit
        # compatibility route. No other constructor defaults are a serialized
        # config migration policy.
        config["weight_decay"] = 0.0
        observed_fields.add("weight_decay")
    if not required_fields <= observed_fields <= allowed_fields:
        raise ValueError("optimizer config fields do not match the schema")
    result: Optimizer[Any] = cls(**config)
    return result


def bounder_from_config(config: dict[str, Any]) -> Bounder:
    """Reconstruct a bounder from a config dict.

    Args:
        config: Dict with ``"type"`` key and constructor kwargs

    Returns:
        Reconstructed bounder instance

    Raises:
        ValueError: If the bounder type is unknown
    """
    if type(config) is not dict:
        raise ValueError("bounder config must be an exact dict")
    config = dict(config)
    if any(type(key) is not str for key in config) or "type" not in config:
        raise ValueError("bounder config fields do not match the schema")
    type_name = config.pop("type")
    host_type = _require_exact_str("type_name", type_name)
    cls = _BOUNDER_REGISTRY.get(host_type)
    if cls is None:
        raise ValueError(f"Unknown bounder type: '{host_type}'")
    expected_fields = set(cls().to_config())
    if {"type", *config} != expected_fields:
        raise ValueError("bounder config fields do not match the schema")
    result: Bounder = cls(**config)
    return result
