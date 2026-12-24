"""Off-policy TD learners with importance sampling.

Implements per-decision importance sampling with optional ratio clipping for
off-policy linear value-function learning.

Theoretical background:
    TD with linear function approximation is **not** guaranteed to
    converge under off-policy distributions (Baird 1995, Counterexample
    to TD with FA). Several remedies exist:

    1. Per-decision importance sampling (Precup, Sutton, Singh 2000):
       include each rho_t = pi(a_t|s_t) / b(a_t|s_t) once in the
       eligibility-trace recursion so that on average we are simulating the
       on-policy distribution. Variance can be very large.
    2. Importance-ratio clipping: use ``min(c, rho_t)`` to bound individual
       updates at the cost of bias. This is not the multi-step Retrace
       operator of Munos et al. (2016).
    3. Gradient-TD (TDC, GQ-lambda) (Sutton, Maei, et al. 2009-2010):
       gradient descent on the projected Bellman error.
    4. Emphatic TD (Sutton, Mahmood, White 2016): emphasis traces F_t
       restore on-policy convergence proofs without a secondary weight
       vector.

    This module implements (1), (2), TDC-style Gradient-TD from (3) via
    :class:`GradientTDLinearLearner` (which maintains the required secondary
    weight vector), and ETD(lambda) from (4).

The learner has a simple interface::

    learner = OffPolicyTDLinearLearner(step_size=0.05, retrace_clip=1.0)
    state = learner.init(feature_dim)
    for t in range(T):
        rho_t = pi(a_t | s_t) / b(a_t | s_t)
        result = learner.update(state, obs_t, reward, next_obs, gamma, rho_t)
        state = result.state

Setting ``rho_t = 1.0`` reduces this to standard semi-gradient TD(0).

Use cases (Step 3 DoD-5):
    - Counterfactual prediction: "what would value be under target policy?"
    - Auxiliary Horde demons learning about hand-specified target policies.
    - Baird counterexample / divergence-prevention demonstrations.

Reference:
    Precup, D., Sutton, R.S., & Singh, S. (2000). Eligibility traces for
    off-policy policy evaluation. *ICML*.
    Munos, R., Stepleton, T., Harutyunyan, A., & Bellemare, M. (2016).
    Safe and efficient off-policy reinforcement learning. *NeurIPS*.
"""

from __future__ import annotations

import functools
import math
import operator
import time
from collections.abc import Mapping
from fractions import Fraction
from typing import Any, SupportsIndex, cast

import chex
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import Bool, Float, Int

from alberta_framework.core._float32_scalars import validated_float32_scalar
from alberta_framework.core.types import Observation
from alberta_framework.core.update_safety import (
    floating_tree_is_finite as _floating_tree_is_finite,
)

_INT32_MAX = 2**31 - 1
# Public last-fit is the 600-step off-policy positive control. Leftover INT32
# still admits T=10_000_000 (feature_dim=2) into jax.lax.scan.
_MAX_LEARNING_LOOP_STEPS = 10_000
_ACTUAL_INT_TYPES = frozenset({int, *(np.dtype(code).type for code in "bBhHiIlLqQpP")})
_ACTUAL_FLOAT_TYPES = frozenset(
    {float, Fraction, np.float16, np.float32, np.float64, np.longdouble}
)
_TRUSTED_REAL_TYPES = _ACTUAL_INT_TYPES | _ACTUAL_FLOAT_TYPES
_INFINITY_TYPES = _ACTUAL_FLOAT_TYPES - {Fraction}


def _require_feature_dim(
    value: object,
    *,
    vectors: int,
    fixed_scalars: int,
    update_vectors: int,
    update_scalars: int = 16,
    augmented: bool = False,
) -> int:
    maximum = _INT32_MAX - 1 if augmented else _INT32_MAX
    actual_type = type(value)
    if not any(actual_type is allowed_type for allowed_type in _ACTUAL_INT_TYPES):
        raise ValueError(f"feature_dim must be an integer in [1, {maximum}]")
    feature_dim = operator.index(cast(SupportsIndex, value))
    if not 1 <= feature_dim <= maximum:
        raise ValueError(f"feature_dim must be an integer in [1, {maximum}]")
    width = feature_dim + 1 if augmented else feature_dim
    scalar_count = vectors * width + fixed_scalars
    if 4 * scalar_count > _INT32_MAX:
        raise ValueError("derived state_nbytes must fit in signed int32")
    update_scalar_count = update_vectors * width + update_scalars
    if 4 * update_scalar_count > _INT32_MAX:
        raise ValueError("derived update working set byte count must fit in signed int32")
    return feature_dim


def _positive_float32_or_infinity(name: str, value: object) -> float:
    """Preserve the documented infinity sentinel but reject finite overflow."""
    actual_type = type(value)
    if not any(actual_type is allowed_type for allowed_type in _TRUSTED_REAL_TYPES):
        raise ValueError(f"{name} must be positive or infinity")
    try:
        numeric_value = cast(Any, value)
        if any(actual_type is allowed_type for allowed_type in _INFINITY_TYPES) and bool(
            np.isinf(numeric_value)
        ):
            if bool(np.signbit(numeric_value)):
                raise ValueError(f"{name} must be positive or infinity")
            return math.inf
    except Exception as error:
        raise ValueError(f"{name} must be positive or infinity") from error
    return validated_float32_scalar(name, value, positive=True)


def _validated_config_float(name: str, value: object, **bounds: Any) -> float:
    actual_type = type(value)
    if not any(actual_type is allowed_type for allowed_type in _TRUSTED_REAL_TYPES):
        raise ValueError(f"{name} must be a finite real scalar")
    return validated_float32_scalar(name, value, **bounds)


def _skip_zero_scale(scale: Array, value: Array) -> Array:
    """Return 0 when ``scale`` is 0 so a 0*inf product cannot form."""
    return jnp.where(scale == 0.0, jnp.zeros_like(value), scale * value)


def _zero_if_unused(scale: Array, value: Array) -> Array:
    """Sanitize leftover inf only in the finite-state check when unused."""
    return jnp.where(scale == 0.0, jnp.zeros_like(value), value)


def _finite_cancelling_dot(left: Array, right: Array) -> Array:
    """Dot product that recovers finite results when intermediate products cancel.

    Finite weights and features can still overflow float32 in the pairwise
    products (``2e30 * 2e30``) even when their exact sum is representable:
    opposite-sign infinities then collapse the direct dot to NaN, so a
    transition whose prediction, TD error, and weight step are all finite
    is rejected as if it were poisoned. A single power-of-two rescale is
    not enough to recover the sum at large exponent spreads: with weights
    ``[2**120, 2**120, 1]`` and features ``[2**120, -2**120, 3]`` the
    residual product scales to ``3 * 2**-182``, underflows float32 to 0,
    and the rescaled dot returns a wrong finite ``0.0`` instead of ``3.0``.
    The recovery path therefore decomposes every product into mantissa and
    exponent, sums mantissas inside 24-exponent windows (wide enough that
    terms in a window cannot round each other away beyond float32
    epsilon), and recombines the windows with a renormalizing accumulator
    so residuals survive exact cancellation of the large terms across the
    full float32 exponent spread. The direct dot is returned unchanged
    whenever it is already finite, so ordinary predictions stay bitwise
    identical.
    """
    direct = jnp.dot(left, right)
    all_finite = jnp.all(jnp.isfinite(left)) & jnp.all(jnp.isfinite(right))
    safe_left = jnp.where(all_finite, left, jnp.zeros_like(left))
    safe_right = jnp.where(all_finite, right, jnp.zeros_like(right))
    mant_l, exp_l = jnp.frexp(safe_left)
    mant_r, exp_r = jnp.frexp(safe_right)
    term_mantissa = mant_l * mant_r
    nonzero = (safe_left != 0.0) & (safe_right != 0.0)
    term_exp = jnp.where(nonzero, exp_l + exp_r, jnp.int32(-1000000))
    max_exp = jnp.max(term_exp)
    partials: list[Array] = []
    for bucket in range(24):
        base = max_exp - jnp.int32(24 * bucket)
        in_bucket = nonzero & (term_exp <= base) & (term_exp > base - jnp.int32(24))
        partials.append(
            jnp.sum(
                jnp.where(
                    in_bucket,
                    jnp.ldexp(term_mantissa, term_exp - base),
                    jnp.float32(0.0),
                )
            )
        )
    acc = jnp.float32(0.0)
    acc_base = max_exp
    for bucket in range(24):
        base = max_exp - jnp.int32(24 * bucket)
        take_partial = acc == 0.0
        acc = jnp.where(
            take_partial,
            partials[bucket],
            acc + jnp.ldexp(partials[bucket], base - acc_base),
        )
        acc_base = jnp.where(take_partial, base, acc_base)
        for _ in range(7):
            renormalize = (acc != 0.0) & (jnp.abs(acc) < jnp.float32(2.0**-24))
            acc = jnp.where(renormalize, jnp.ldexp(acc, jnp.int32(24)), acc)
            acc_base = jnp.where(renormalize, acc_base - jnp.int32(24), acc_base)
    recovered = jnp.ldexp(acc, acc_base)
    return jnp.where((~jnp.isfinite(direct)) & all_finite, recovered, direct)


def _array_metadata(name: str, value: object, shape: tuple[int, ...]) -> Array:
    """Require exact float32 host metadata before a value reaches JAX."""
    actual_type = type(value)
    if not (
        actual_type is np.ndarray
        or issubclass(actual_type, jax.Array)
        or issubclass(actual_type, jax.core.Tracer)
        or actual_type is jax.ShapeDtypeStruct
    ):
        raise ValueError(f"{name} must expose trusted array metadata")
    trusted_value = cast(Any, value)
    actual_shape = tuple(trusted_value.shape)
    actual_dtype = np.dtype(trusted_value.dtype)
    if actual_shape != shape or actual_dtype != np.dtype(np.float32):
        raise ValueError(f"{name} must have shape {shape} and dtype float32")
    return cast(Array, value)


def _scalar_operand(name: str, value: object) -> Array:
    actual_type = type(value)
    if any(actual_type is allowed_type for allowed_type in _TRUSTED_REAL_TYPES):
        canonical = validated_float32_scalar(name, value)
        return jnp.asarray(canonical, dtype=jnp.float32)
    return _array_metadata(name, value, ())


def _importance_ratio_operand(value: object) -> Array:
    """Validate a non-negative importance ratio before float32 narrowing."""
    actual_type = type(value)
    if any(actual_type is allowed_type for allowed_type in _TRUSTED_REAL_TYPES):
        canonical = validated_float32_scalar("rho", value, lower=0.0)
        return jnp.asarray(canonical, dtype=jnp.float32)
    return _array_metadata("rho", value, ())


def _interest_operand(value: object) -> Array:
    """Validate non-negative ETD interest before float32 narrowing."""
    actual_type = type(value)
    if any(actual_type is allowed_type for allowed_type in _TRUSTED_REAL_TYPES):
        canonical = validated_float32_scalar("interest", value, lower=0.0)
        return jnp.asarray(canonical, dtype=jnp.float32)
    return _array_metadata("interest", value, ())


def _discount_operand(value: object) -> Array:
    """Validate a discount in its exact host and consumed float32 domains."""
    actual_type = type(value)
    if any(actual_type is allowed_type for allowed_type in _TRUSTED_REAL_TYPES):
        canonical = validated_float32_scalar("gamma", value, lower=0.0, upper=1.0)
        return jnp.asarray(canonical, dtype=jnp.float32)
    return _array_metadata("gamma", value, ())


def _stable_rms(values: Array) -> Array:
    scale = jnp.max(jnp.abs(values), initial=0.0)
    absolute = jnp.abs(values)
    normalized = jnp.where(
        absolute == scale,
        jnp.sign(values),
        jnp.where(scale > 0.0, values / scale, 0.0),
    )
    return scale * jnp.sqrt(jnp.mean(jnp.square(normalized)))


def _require_scan_resources(num_steps: int, feature_dim: int) -> None:
    # Five inputs plus five outputs (four scalar vectors and six-column metrics),
    # with observation-width inputs and the complete three-vector carry/work set.
    logical_scalars = num_steps * (2 * feature_dim + 15) + 12 * feature_dim + 32
    if logical_scalars > _INT32_MAX or 4 * logical_scalars > _INT32_MAX:
        raise ValueError("learning-loop aggregate resources exceed signed-int32 bounds")


def _serialized_payload(
    config: object, *, type_name: str, fields: frozenset[str]
) -> dict[str, Any]:
    if not issubclass(type(config), Mapping):
        raise ValueError("config must be an actual mapping")
    try:
        payload = dict(cast(Mapping[str, Any], config))
    except Exception as error:
        raise ValueError("config must be a readable mapping") from error
    if any(type(key) is not str for key in payload) or set(payload) != fields | {"type"}:
        raise ValueError("config fields do not match the serialized schema")
    marker = payload.pop("type")
    if type(marker) is not str or marker != type_name:
        raise ValueError("config type differs")
    if any(type(value) is not int and type(value) is not float for value in payload.values()):
        raise ValueError("serialized scalar fields must be exact JSON numbers")
    return payload


# =============================================================================
# State / result types
# =============================================================================


@chex.dataclass(frozen=True)
class OffPolicyTDState:
    """State for the off-policy linear TD learner.

    Attributes:
        weights: Weight vector for linear value approximation
        bias: Bias term
        eligibility_traces: Per-feature importance-sampling trace ``z_t``
        bias_eligibility_trace: Bias importance-sampling trace
        previous_gamma: Discount from the prior update call, carried so the
            trace decays by ``gamma_t`` (the discount of the transition into
            ``S_t``) while the TD error bootstraps with ``gamma_{t+1}``
            (Sutton & Barto 2nd ed., eqs. 12.23/12.25). Seeded to 1.0,
            which is inert against the zero initial traces.
        step_count: Number of updates applied
        birth_timestamp: Wall-clock seconds at init
        uptime_s: Cumulative wall-clock seconds spent in update calls
    """

    weights: Float[Array, " feature_dim"]
    bias: Float[Array, ""]
    eligibility_traces: Float[Array, " feature_dim"]
    bias_eligibility_trace: Float[Array, ""]
    previous_gamma: Float[Array, ""] = None  # type: ignore[assignment]
    step_count: Int[Array, ""] = None  # type: ignore[assignment]
    birth_timestamp: float = 0.0
    uptime_s: float = 0.0


@chex.dataclass(frozen=True)
class OffPolicyTDUpdateResult:
    """Result of an off-policy TD update.

    Attributes:
        state: Updated learner state
        prediction: V(s) computed before the update
        td_error: TD error delta = R + gamma * V(s') - V(s)
        rho_clipped: Importance-sampling ratio after clipping (so it can
            be logged for variance diagnostics)
        metrics: Array of shape (5,) with columns
            [squared_td_error, td_error, rho_clipped, mean_alpha, mean_trace]
    """

    state: OffPolicyTDState
    prediction: Float[Array, " 1"]
    td_error: Float[Array, ""]
    rho_clipped: Float[Array, ""]
    metrics: Float[Array, " 5"]
    update_applied: Bool[Array, ""]


@chex.dataclass(frozen=True)
class ETDState:
    """State for the emphatic TD(lambda) linear learner.

    Attributes:
        weights: Weight vector for linear value approximation
        bias: Bias term
        eligibility_traces: Emphatic eligibility trace
        bias_eligibility_trace: Emphatic eligibility trace for the bias
        follow_on_trace: Scalar follow-on trace ``F_t``
        emphasis: Scalar emphasis ``M_t`` from the latest update
        previous_rho: Importance ratio from the prior update call, carried
            forward so the *next* call can advance ``F_t`` on ``rho_{t-1}``
            (Sutton, Mahmood & White 2016, eq. 20) rather than on the ratio
            of the transition it is currently processing.
        previous_gamma: Discount from the prior update call, carried forward
            so the *next* call advances ``F_t`` and decays the eligibility
            trace on ``gamma_t`` -- the discount into the state being
            processed (Sutton, Mahmood & White 2016, eqs. 20/22) -- rather
            than on the current call's bootstrap discount into the next
            state. A zero here (previous transition terminated) wipes the
            stale traces at the start of a new episode.
        step_count: Number of updates applied
        birth_timestamp: Wall-clock seconds at init
        uptime_s: Cumulative wall-clock seconds spent in update calls
    """

    weights: Float[Array, " feature_dim"]
    bias: Float[Array, ""]
    eligibility_traces: Float[Array, " feature_dim"]
    bias_eligibility_trace: Float[Array, ""]
    follow_on_trace: Float[Array, ""]
    emphasis: Float[Array, ""]
    previous_rho: Float[Array, ""] = None  # type: ignore[assignment]
    previous_gamma: Float[Array, ""] = None  # type: ignore[assignment]
    step_count: Int[Array, ""] = None  # type: ignore[assignment]
    birth_timestamp: float = 0.0
    uptime_s: float = 0.0


@chex.dataclass(frozen=True)
class ETDUpdateResult:
    """Result of an emphatic TD(lambda) update.

    Attributes:
        state: Updated learner state
        prediction: V(s) computed before the update
        td_error: TD error delta = R + gamma * V(s') - V(s)
        follow_on_trace: Updated follow-on trace ``F_t``
        emphasis: Updated scalar emphasis ``M_t``
        metrics: Array of shape (7,) with columns
            [squared_td_error, td_error, rho, mean_alpha, mean_trace,
            follow_on_trace, emphasis]
    """

    state: ETDState
    prediction: Float[Array, " 1"]
    td_error: Float[Array, ""]
    follow_on_trace: Float[Array, ""]
    emphasis: Float[Array, ""]
    metrics: Float[Array, " 7"]
    update_applied: Bool[Array, ""]


@chex.dataclass(frozen=True)
class GradientTDState:
    """State for linear off-policy Gradient-TD/TDC prediction.

    The bias is represented by an appended constant feature, so all vectors have
    shape ``feature_dim + 1``.
    """

    weights: Float[Array, " augmented_feature_dim"]
    secondary_weights: Float[Array, " augmented_feature_dim"]
    eligibility_traces: Float[Array, " augmented_feature_dim"]
    previous_gamma: Float[Array, ""] = None  # type: ignore[assignment]
    step_count: Int[Array, ""] = None  # type: ignore[assignment]
    birth_timestamp: float = 0.0
    uptime_s: float = 0.0


@chex.dataclass(frozen=True)
class GradientTDUpdateResult:
    """Result of one linear Gradient-TD/TDC update."""

    state: GradientTDState
    prediction: Float[Array, " 1"]
    td_error: Float[Array, ""]
    rho_clipped: Float[Array, ""]
    metrics: Float[Array, " 6"]
    update_applied: Bool[Array, ""]


@chex.dataclass(frozen=True)
class GradientTDArrayResult:
    """Result from scanning Gradient-TD/TDC over transition arrays."""

    state: GradientTDState
    predictions: Float[Array, " num_steps"]
    td_errors: Float[Array, " num_steps"]
    rho_clipped: Float[Array, " num_steps"]
    metrics: Float[Array, "num_steps 6"]
    updates_applied: Bool[Array, " num_steps"]


def _off_policy_state_contract(state: object) -> tuple[OffPolicyTDState, int]:
    if type(state) is not OffPolicyTDState:
        raise ValueError("state must be an OffPolicyTDState")
    checked = state
    try:
        feature_dim = tuple(checked.weights.shape)[0]
    except Exception as error:
        raise ValueError("state.weights must expose array metadata") from error
    _array_metadata("state.weights", checked.weights, (feature_dim,))
    _array_metadata("state.bias", checked.bias, ())
    _array_metadata("state.eligibility_traces", checked.eligibility_traces, (feature_dim,))
    _array_metadata("state.bias_eligibility_trace", checked.bias_eligibility_trace, ())
    _array_metadata("state.previous_gamma", checked.previous_gamma, ())
    try:
        step_shape = tuple(checked.step_count.shape)
        step_dtype = np.dtype(checked.step_count.dtype)
    except Exception as error:
        raise ValueError("state.step_count must expose array metadata") from error
    if step_shape != () or step_dtype != np.dtype(np.int32):
        raise ValueError("state.step_count must be a scalar int32")
    return checked, feature_dim


def _etd_state_contract(state: object) -> tuple[ETDState, int]:
    if type(state) is not ETDState:
        raise ValueError("state must be an ETDState")
    checked = state
    try:
        feature_dim = tuple(checked.weights.shape)[0]
    except Exception as error:
        raise ValueError("state.weights must expose array metadata") from error
    _array_metadata("state.weights", checked.weights, (feature_dim,))
    _array_metadata("state.bias", checked.bias, ())
    _array_metadata("state.eligibility_traces", checked.eligibility_traces, (feature_dim,))
    for name in ("bias_eligibility_trace", "follow_on_trace", "emphasis", "previous_rho"):
        _array_metadata(f"state.{name}", getattr(checked, name), ())
    _array_metadata("state.previous_gamma", checked.previous_gamma, ())
    try:
        step_shape = tuple(checked.step_count.shape)
        step_dtype = np.dtype(checked.step_count.dtype)
    except Exception as error:
        raise ValueError("state.step_count must expose array metadata") from error
    if step_shape != () or step_dtype != np.dtype(np.int32):
        raise ValueError("state.step_count must be a scalar int32")
    return checked, feature_dim


def _gradient_state_contract(state: object) -> tuple[GradientTDState, int]:
    if type(state) is not GradientTDState:
        raise ValueError("state must be a GradientTDState")
    checked = state
    try:
        augmented_dim = tuple(checked.weights.shape)[0]
    except Exception as error:
        raise ValueError("state.weights must expose array metadata") from error
    if augmented_dim < 2:
        raise ValueError("state augmented feature dimension must be at least two")
    for name in ("weights", "secondary_weights", "eligibility_traces"):
        _array_metadata(f"state.{name}", getattr(checked, name), (augmented_dim,))
    _array_metadata("state.previous_gamma", checked.previous_gamma, ())
    try:
        step_shape = tuple(checked.step_count.shape)
        step_dtype = np.dtype(checked.step_count.dtype)
    except Exception as error:
        raise ValueError("state.step_count must expose array metadata") from error
    if step_shape != () or step_dtype != np.dtype(np.int32):
        raise ValueError("state.step_count must be a scalar int32")
    return checked, augmented_dim - 1


# =============================================================================
# Learner
# =============================================================================


class OffPolicyTDLinearLearner:
    """Off-policy linear TD(lambda) with clipped per-decision IS.

    The update rule is::

        rho_t = pi(a_t|s_t) / b(a_t|s_t)               (provided externally)
        rho_clipped = min(c, rho_t)                     (ratio clipping)
        delta_t = R_{t+1} + gamma_t * V(s_{t+1}) - V(s_t)
        z_t = rho_clipped * (gamma_t * lambda_t * z_{t-1} + phi_t)
        w_{t+1} = w_t + alpha * delta_t * z_t

    Setting the historically named ``retrace_clip`` to infinity recovers
    naive per-decision IS. Setting ``rho_t = 1`` recovers on-policy
    semi-gradient TD(lambda). This update is not the Retrace operator and
    does not inherit its convergence guarantees.

    Attributes:
        step_size: Learning rate alpha
        trace_decay: Eligibility trace decay lambda
        retrace_clip: Maximum allowed importance ratio (Inf to disable)
    """

    def __init__(
        self,
        step_size: float = 0.05,
        trace_decay: float = 0.0,
        retrace_clip: float = 1.0,
    ):
        """Initialize the off-policy TD learner.

        Args:
            step_size: Learning rate alpha (scalar)
            trace_decay: Eligibility trace decay lambda in [0, 1]
            retrace_clip: Maximum allowed importance ratio. The name is kept
                for configuration compatibility; pass ``float("inf")`` to
                disable clipping.
        """
        self._step_size = _validated_config_float("step_size", step_size, positive=True)
        self._trace_decay = _validated_config_float(
            "trace_decay", trace_decay, lower=0.0, upper=1.0
        )
        self._retrace_clip = _positive_float32_or_infinity("retrace_clip", retrace_clip)

    @property
    def step_size(self) -> float:
        """Learning rate alpha."""
        return self._step_size

    @property
    def trace_decay(self) -> float:
        """Trace decay lambda."""
        return self._trace_decay

    @property
    def retrace_clip(self) -> float:
        """Maximum per-decision importance ratio (compatibility name)."""
        return self._retrace_clip

    def init(self, feature_dim: int) -> OffPolicyTDState:
        """Initialize learner state with zero weights and zero traces."""
        feature_dim = _require_feature_dim(
            feature_dim, vectors=2, fixed_scalars=4, update_vectors=9
        )
        return OffPolicyTDState(  # type: ignore[call-arg]
            weights=jnp.zeros(feature_dim, dtype=jnp.float32),
            bias=jnp.array(0.0, dtype=jnp.float32),
            eligibility_traces=jnp.zeros(feature_dim, dtype=jnp.float32),
            bias_eligibility_trace=jnp.array(0.0, dtype=jnp.float32),
            previous_gamma=jnp.array(1.0, dtype=jnp.float32),
            step_count=jnp.array(0, dtype=jnp.int32),
            birth_timestamp=time.time(),
            uptime_s=0.0,
        )

    def predict(self, state: OffPolicyTDState, observation: Observation) -> Float[Array, " 1"]:
        """Compute V(s) = w . phi(s) + b."""
        state, feature_dim = _off_policy_state_contract(state)
        observation = _array_metadata("observation", observation, (feature_dim,))
        return cast(Array, self._predict_jit(state, observation))

    @functools.partial(jax.jit, static_argnums=(0,))
    def _predict_jit(self, state: OffPolicyTDState, observation: Observation) -> Float[Array, " 1"]:
        return jnp.atleast_1d(_finite_cancelling_dot(state.weights, observation) + state.bias)

    def update(
        self,
        state: OffPolicyTDState,
        observation: Observation,
        reward: Array,
        next_observation: Observation,
        gamma: Array,
        rho: Array,
    ) -> OffPolicyTDUpdateResult:
        """Apply one off-policy TD update.

        Args:
            state: Current learner state
            observation: Current feature vector phi(s_t)
            reward: Reward R_{t+1}
            next_observation: Next feature vector phi(s_{t+1})
            gamma: State-dependent discount gamma_t (0 at terminal)
            rho: Importance-sampling ratio pi(a_t|s_t) / b(a_t|s_t).
                Pass 1.0 for on-policy data.

        Returns:
            ``OffPolicyTDUpdateResult`` with updated state, prediction,
            TD error, clipped IS ratio, and a metrics array of shape (5,).
        """
        state, feature_dim = _off_policy_state_contract(state)
        observation = _array_metadata("observation", observation, (feature_dim,))
        next_observation = _array_metadata("next_observation", next_observation, (feature_dim,))
        reward = _scalar_operand("reward", reward)
        gamma = _discount_operand(gamma)
        rho = _importance_ratio_operand(rho)
        result = self._update_jit(state, observation, reward, next_observation, gamma, rho)
        return cast(
            OffPolicyTDUpdateResult,
            result.replace(
                state=result.state.replace(
                    birth_timestamp=state.birth_timestamp,
                    uptime_s=state.uptime_s,
                )
            ),
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def _update_jit(
        self,
        state: OffPolicyTDState,
        observation: Observation,
        reward: Array,
        next_observation: Observation,
        gamma: Array,
        rho: Array,
    ) -> OffPolicyTDUpdateResult:
        alpha = jnp.asarray(self._step_size, dtype=jnp.float32)
        lam = jnp.asarray(self._trace_decay, dtype=jnp.float32)
        clip = jnp.asarray(self._retrace_clip, dtype=jnp.float32)
        gamma_s = jnp.squeeze(gamma).astype(jnp.float32)
        reward_s = jnp.squeeze(reward).astype(jnp.float32)
        rho_s = jnp.squeeze(rho).astype(jnp.float32)

        rho_clipped = jnp.minimum(rho_s, clip)

        v_t = _finite_cancelling_dot(state.weights, observation) + state.bias
        v_next = _finite_cancelling_dot(state.weights, next_observation) + state.bias
        td_error = reward_s + _skip_zero_scale(gamma_s, v_next) - v_t

        # Canonical per-decision IS trace.  Each transition's ratio enters once:
        # the prior ratios are already represented in the stored trace. The
        # decay uses the PRIOR call's discount (state.previous_gamma = gamma_t,
        # the discount into S_t); only the td_error bootstrap uses gamma_s.
        decay = state.previous_gamma * lam
        new_e = _skip_zero_scale(
            rho_clipped, _skip_zero_scale(decay, state.eligibility_traces) + observation
        )
        new_e_b = _skip_zero_scale(
            rho_clipped, _skip_zero_scale(decay, state.bias_eligibility_trace) + 1.0
        )

        # rho_clipped is already represented in the trace.
        scaled_update = alpha * td_error
        terminal = gamma_s == jnp.asarray(0.0, dtype=jnp.float32)
        proposed_state = OffPolicyTDState(  # type: ignore[call-arg]
            weights=state.weights + _skip_zero_scale(scaled_update, new_e),
            bias=state.bias + _skip_zero_scale(scaled_update, new_e_b),
            eligibility_traces=jnp.where(terminal, jnp.zeros_like(new_e), new_e),
            bias_eligibility_trace=jnp.where(terminal, jnp.zeros_like(new_e_b), new_e_b),
            previous_gamma=gamma_s,
            step_count=jnp.minimum(state.step_count, _INT32_MAX - 1) + 1,
            birth_timestamp=state.birth_timestamp,
            uptime_s=state.uptime_s,
        )
        # Inf reward makes scaled_update * e = 0*inf = NaN on a silent feature.
        inputs_valid = (
            jnp.all(jnp.isfinite(observation))
            & jnp.isfinite(reward_s)
            & ((gamma_s == 0.0) | jnp.all(jnp.isfinite(next_observation)))
            & (gamma_s >= 0.0)
            & (gamma_s <= 1.0)
            & jnp.isfinite(rho_s)
            & (rho_s >= 0.0)
            & (state.step_count >= 0)
        )
        previous_checked = state.replace(  # type: ignore[attr-defined]
            eligibility_traces=_zero_if_unused(decay, state.eligibility_traces),
            bias_eligibility_trace=_zero_if_unused(decay, state.bias_eligibility_trace),
        )
        squared_td = td_error**2
        mean_e = jnp.mean(jnp.abs(proposed_state.eligibility_traces))
        candidate_metrics = jnp.array(
            [squared_td, td_error, rho_clipped, alpha, mean_e], dtype=jnp.float32
        )
        update_applied = (
            inputs_valid
            & _floating_tree_is_finite(previous_checked)
            & _floating_tree_is_finite(proposed_state)
            & jnp.all(jnp.isfinite(candidate_metrics))
        )
        new_state = jax.lax.cond(
            update_applied,
            lambda: proposed_state,
            lambda: state,
        )

        return OffPolicyTDUpdateResult(  # type: ignore[call-arg]
            state=new_state,
            prediction=jnp.where(
                update_applied, jnp.atleast_1d(v_t), jnp.zeros_like(jnp.atleast_1d(v_t))
            ),
            td_error=jnp.where(update_applied, td_error, jnp.zeros_like(td_error)),
            rho_clipped=jnp.where(update_applied, rho_clipped, jnp.zeros_like(rho_clipped)),
            metrics=jnp.where(update_applied, candidate_metrics, jnp.zeros_like(candidate_metrics)),
            update_applied=update_applied,
        )

    def to_config(self) -> dict[str, Any]:
        """Serialize to dict."""
        return {
            "type": "OffPolicyTDLinearLearner",
            "step_size": self._step_size,
            "trace_decay": self._trace_decay,
            "retrace_clip": self._retrace_clip,
        }

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> OffPolicyTDLinearLearner:
        """Reconstruct from dict."""
        return cls(**_serialized_payload(
            config,
            type_name=cls.__name__,
            fields=frozenset({"step_size", "trace_decay", "retrace_clip"}),
        ))


class ETDLinearLearner:
    """Off-policy linear emphatic TD(lambda).

    Unlike the clipped per-decision learner above, ETD(lambda) uses a
    follow-on trace and scalar emphasis. Per Sutton, Mahmood & White (2016),
    eqs. 17-20, the follow-on trace advances on the *previous* step's ratio
    while the eligibility trace uses the *current* one -- this offset is
    deliberate, not a typo:

    ``F_t = rho_{t-1} * gamma_t * F_{t-1} + i_t``
    ``M_t = lambda * i_t + (1 - lambda) * F_t``
    ``e_t = rho_t * (gamma_t * lambda * e_{t-1} + M_t * phi_t)``
    ``w_{t+1} = w_t + alpha * delta_t * e_t``

    Here ``gamma_t`` is the discount *into* the state being processed --
    the prior update call's discount, carried as ``previous_gamma`` (a
    zero there means the previous transition terminated, which wipes the
    stale traces at the start of a new episode). The current call's
    ``gamma`` argument is only the bootstrap discount into the next
    state. With ``rho=1``, ``gamma=0``, and ``lambda=0``, this reduces to
    the standard LMS/TD(0) terminating update.

    Attributes:
        step_size: Learning rate alpha
        trace_decay: Eligibility trace decay lambda
    """

    def __init__(
        self,
        step_size: float = 0.05,
        trace_decay: float = 0.0,
    ):
        """Initialize the emphatic TD learner.

        Args:
            step_size: Learning rate alpha (scalar)
            trace_decay: Eligibility trace decay lambda in [0, 1]
        """
        self._step_size = _validated_config_float("step_size", step_size, positive=True)
        self._trace_decay = _validated_config_float(
            "trace_decay", trace_decay, lower=0.0, upper=1.0
        )

    @property
    def step_size(self) -> float:
        """Learning rate alpha."""
        return self._step_size

    @property
    def trace_decay(self) -> float:
        """Trace decay lambda."""
        return self._trace_decay

    def init(self, feature_dim: int) -> ETDState:
        """Initialize learner state with zero weights and zero traces."""
        feature_dim = _require_feature_dim(
            feature_dim, vectors=2, fixed_scalars=7, update_vectors=9
        )
        return ETDState(  # type: ignore[call-arg]
            weights=jnp.zeros(feature_dim, dtype=jnp.float32),
            bias=jnp.array(0.0, dtype=jnp.float32),
            eligibility_traces=jnp.zeros(feature_dim, dtype=jnp.float32),
            bias_eligibility_trace=jnp.array(0.0, dtype=jnp.float32),
            follow_on_trace=jnp.array(0.0, dtype=jnp.float32),
            emphasis=jnp.array(0.0, dtype=jnp.float32),
            previous_rho=jnp.array(1.0, dtype=jnp.float32),
            previous_gamma=jnp.array(1.0, dtype=jnp.float32),
            step_count=jnp.array(0, dtype=jnp.int32),
            birth_timestamp=time.time(),
            uptime_s=0.0,
        )

    def predict(self, state: ETDState, observation: Observation) -> Float[Array, " 1"]:
        """Compute V(s) = w . phi(s) + b."""
        state, feature_dim = _etd_state_contract(state)
        observation = _array_metadata("observation", observation, (feature_dim,))
        return cast(Array, self._predict_jit(state, observation))

    @functools.partial(jax.jit, static_argnums=(0,))
    def _predict_jit(self, state: ETDState, observation: Observation) -> Float[Array, " 1"]:
        return jnp.atleast_1d(_finite_cancelling_dot(state.weights, observation) + state.bias)

    def update(
        self,
        state: ETDState,
        observation: Observation,
        reward: Array,
        next_observation: Observation,
        gamma: Array,
        rho: Array,
        interest: Array | float = 1.0,
    ) -> ETDUpdateResult:
        """Apply one ETD(lambda) update.

        Args:
            state: Current learner state
            observation: Current feature vector phi(s_t)
            reward: Reward R_{t+1}
            next_observation: Next feature vector phi(s_{t+1})
            gamma: State-dependent discount gamma (0 at terminal)
            rho: Importance-sampling ratio pi(a_t|s_t) / b(a_t|s_t).
            interest: State interest i_t. Defaults to 1.0.

        Returns:
            ``ETDUpdateResult`` with updated state, prediction, TD error,
            follow-on trace, emphasis, and a metrics array of shape (7,).
        """
        state, feature_dim = _etd_state_contract(state)
        observation = _array_metadata("observation", observation, (feature_dim,))
        next_observation = _array_metadata("next_observation", next_observation, (feature_dim,))
        reward = _scalar_operand("reward", reward)
        gamma = _discount_operand(gamma)
        rho = _importance_ratio_operand(rho)
        interest = _interest_operand(interest)
        result = self._update_jit(
            state, observation, reward, next_observation, gamma, rho, interest
        )
        return cast(
            ETDUpdateResult,
            result.replace(
                state=result.state.replace(
                    birth_timestamp=state.birth_timestamp,
                    uptime_s=state.uptime_s,
                )
            ),
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def _update_jit(
        self,
        state: ETDState,
        observation: Observation,
        reward: Array,
        next_observation: Observation,
        gamma: Array,
        rho: Array,
        interest: Array,
    ) -> ETDUpdateResult:
        alpha = jnp.asarray(self._step_size, dtype=jnp.float32)
        lam = jnp.asarray(self._trace_decay, dtype=jnp.float32)
        gamma_s = jnp.squeeze(gamma).astype(jnp.float32)
        reward_s = jnp.squeeze(reward).astype(jnp.float32)
        rho_s = jnp.squeeze(rho).astype(jnp.float32)
        interest_s = jnp.squeeze(jnp.asarray(interest, dtype=jnp.float32))

        v_t = _finite_cancelling_dot(state.weights, observation) + state.bias
        v_next = _finite_cancelling_dot(state.weights, next_observation) + state.bias
        td_error = reward_s + _skip_zero_scale(gamma_s, v_next) - v_t

        # F_t = rho_{t-1} * gamma_t * F_{t-1} + i_t (Sutton, Mahmood & White
        # 2016, eq. 20): the follow-on trace advances on the PRIOR call's
        # ratio (state.previous_rho) AND the prior call's discount
        # (state.previous_gamma = gamma_t, the discount into S_t), not
        # rho_s/gamma_s -- only e_t below uses the current call's ratio,
        # and only the td_error bootstrap uses the current call's gamma.
        prev_gamma = state.previous_gamma
        follow_on = (
            _skip_zero_scale(
                prev_gamma,
                _skip_zero_scale(state.previous_rho, state.follow_on_trace),
            )
            + interest_s
        )
        emphasis = _skip_zero_scale(lam, interest_s) + _skip_zero_scale(1.0 - lam, follow_on)

        trace_decay = prev_gamma * lam
        eligibility_core = (
            _skip_zero_scale(trace_decay, state.eligibility_traces) + emphasis * observation
        )
        bias_core = _skip_zero_scale(trace_decay, state.bias_eligibility_trace) + emphasis
        new_e = _skip_zero_scale(rho_s, eligibility_core)
        new_e_b = _skip_zero_scale(rho_s, bias_core)

        scaled_update = alpha * td_error
        terminal = gamma_s == jnp.asarray(0.0, dtype=jnp.float32)
        proposed_state = ETDState(  # type: ignore[call-arg]
            weights=state.weights + _skip_zero_scale(scaled_update, new_e),
            bias=state.bias + _skip_zero_scale(scaled_update, new_e_b),
            eligibility_traces=jnp.where(terminal, jnp.zeros_like(new_e), new_e),
            bias_eligibility_trace=jnp.where(terminal, jnp.zeros_like(new_e_b), new_e_b),
            follow_on_trace=jnp.where(terminal, jnp.zeros_like(follow_on), follow_on),
            emphasis=emphasis,
            previous_rho=rho_s,
            previous_gamma=gamma_s,
            step_count=jnp.minimum(state.step_count, _INT32_MAX - 1) + 1,
            birth_timestamp=state.birth_timestamp,
            uptime_s=state.uptime_s,
        )
        inputs_valid = (
            jnp.all(jnp.isfinite(observation))
            & jnp.isfinite(reward_s)
            & ((gamma_s == 0.0) | jnp.all(jnp.isfinite(next_observation)))
            & (gamma_s >= 0.0)
            & (gamma_s <= 1.0)
            & jnp.isfinite(rho_s)
            & (rho_s >= 0.0)
            & jnp.isfinite(interest_s)
            & (state.step_count >= 0)
            & (interest_s >= 0.0)
        )
        previous_checked = state.replace(  # type: ignore[attr-defined]
            eligibility_traces=_zero_if_unused(trace_decay, state.eligibility_traces),
            bias_eligibility_trace=_zero_if_unused(trace_decay, state.bias_eligibility_trace),
            follow_on_trace=_zero_if_unused(prev_gamma, state.follow_on_trace),
            previous_rho=_zero_if_unused(prev_gamma, state.previous_rho),
        )
        squared_td = td_error**2
        mean_e = jnp.mean(jnp.abs(proposed_state.eligibility_traces))
        candidate_metrics = jnp.array(
            [squared_td, td_error, rho_s, alpha, mean_e, follow_on, emphasis],
            dtype=jnp.float32,
        )
        update_applied = (
            inputs_valid
            & _floating_tree_is_finite(previous_checked)
            & _floating_tree_is_finite(proposed_state)
            & jnp.all(jnp.isfinite(candidate_metrics))
        )
        new_state = jax.lax.cond(
            update_applied,
            lambda: proposed_state,
            lambda: state,
        )

        return ETDUpdateResult(  # type: ignore[call-arg]
            state=new_state,
            prediction=jnp.where(
                update_applied, jnp.atleast_1d(v_t), jnp.zeros_like(jnp.atleast_1d(v_t))
            ),
            td_error=jnp.where(update_applied, td_error, jnp.zeros_like(td_error)),
            follow_on_trace=jnp.where(update_applied, follow_on, jnp.zeros_like(follow_on)),
            emphasis=jnp.where(update_applied, emphasis, jnp.zeros_like(emphasis)),
            metrics=jnp.where(update_applied, candidate_metrics, jnp.zeros_like(candidate_metrics)),
            update_applied=update_applied,
        )

    def to_config(self) -> dict[str, Any]:
        """Serialize to dict."""
        return {
            "type": "ETDLinearLearner",
            "step_size": self._step_size,
            "trace_decay": self._trace_decay,
        }

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> ETDLinearLearner:
        """Reconstruct from dict."""
        return cls(**_serialized_payload(
            config,
            type_name=cls.__name__,
            fields=frozenset({"step_size", "trace_decay"}),
        ))


class GradientTDLinearLearner:
    """Linear off-policy Gradient-TD/TDC learner with secondary weights.

    This implements the linear TDC/GTD(lambda)-style correction with an
    auxiliary weight vector, descending the projected Bellman-error objective in
    the standard linear setting:

    ``delta = r + gamma theta^T phi' - theta^T phi``
    ``e = rho * (phi + gamma * lambda * e)``
    ``theta += alpha * (delta * e - gamma * (1 - lambda) * (h^T e) * phi')``
    ``h += beta * (delta * e - (h^T phi) * phi)``

    The implementation is intentionally linear. Nonlinear shared-trunk GTD is a
    separate approximation problem; this class supplies the exact secondary
    weight correction missing from semi-gradient off-policy TD/Horde.
    """

    def __init__(
        self,
        step_size: float = 0.01,
        secondary_step_size: float = 0.05,
        trace_decay: float = 0.0,
        ratio_clip: float = 10.0,
    ):
        """Initialize the learner."""
        self._step_size = _validated_config_float("step_size", step_size, positive=True)
        self._secondary_step_size = _validated_config_float(
            "secondary_step_size", secondary_step_size, lower=0.0
        )
        self._trace_decay = _validated_config_float(
            "trace_decay", trace_decay, lower=0.0, upper=1.0
        )
        self._ratio_clip = _positive_float32_or_infinity("ratio_clip", ratio_clip)

    @property
    def step_size(self) -> float:
        """Primary learning rate."""
        return self._step_size

    @property
    def secondary_step_size(self) -> float:
        """Secondary-weight learning rate."""
        return self._secondary_step_size

    @property
    def trace_decay(self) -> float:
        """Eligibility trace decay."""
        return self._trace_decay

    @property
    def ratio_clip(self) -> float:
        """Importance-ratio clip."""
        return self._ratio_clip

    def init(self, feature_dim: int) -> GradientTDState:
        """Initialize primary weights, secondary weights, and traces."""
        feature_dim = _require_feature_dim(
            feature_dim,
            vectors=3,
            fixed_scalars=2,
            update_vectors=15,
            augmented=True,
        )
        augmented_dim = feature_dim + 1
        return GradientTDState(  # type: ignore[call-arg]
            weights=jnp.zeros(augmented_dim, dtype=jnp.float32),
            secondary_weights=jnp.zeros(augmented_dim, dtype=jnp.float32),
            eligibility_traces=jnp.zeros(augmented_dim, dtype=jnp.float32),
            previous_gamma=jnp.array(1.0, dtype=jnp.float32),
            step_count=jnp.array(0, dtype=jnp.int32),
            birth_timestamp=time.time(),
            uptime_s=0.0,
        )

    @staticmethod
    def _augment(observation: Observation) -> Array:
        """Append the bias feature."""
        return jnp.concatenate(
            (
                jnp.asarray(observation, dtype=jnp.float32),
                jnp.ones((1,), dtype=jnp.float32),
            )
        )

    def predict(self, state: GradientTDState, observation: Observation) -> Float[Array, " 1"]:
        """Compute ``theta^T phi`` with an appended bias feature."""
        state, feature_dim = _gradient_state_contract(state)
        observation = _array_metadata("observation", observation, (feature_dim,))
        return cast(Array, self._predict_jit(state, observation))

    @functools.partial(jax.jit, static_argnums=(0,))
    def _predict_jit(self, state: GradientTDState, observation: Observation) -> Float[Array, " 1"]:
        return jnp.atleast_1d(_finite_cancelling_dot(state.weights, self._augment(observation)))

    def update(
        self,
        state: GradientTDState,
        observation: Observation,
        reward: Array,
        next_observation: Observation,
        gamma: Array,
        rho: Array,
    ) -> GradientTDUpdateResult:
        """Apply one off-policy Gradient-TD/TDC update."""
        state, feature_dim = _gradient_state_contract(state)
        observation = _array_metadata("observation", observation, (feature_dim,))
        next_observation = _array_metadata("next_observation", next_observation, (feature_dim,))
        reward = _scalar_operand("reward", reward)
        gamma = _discount_operand(gamma)
        rho = _importance_ratio_operand(rho)
        result = self._update_jit(state, observation, reward, next_observation, gamma, rho)
        return cast(
            GradientTDUpdateResult,
            result.replace(
                state=result.state.replace(
                    birth_timestamp=state.birth_timestamp,
                    uptime_s=state.uptime_s,
                )
            ),
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def _update_jit(
        self,
        state: GradientTDState,
        observation: Observation,
        reward: Array,
        next_observation: Observation,
        gamma: Array,
        rho: Array,
    ) -> GradientTDUpdateResult:
        alpha = jnp.asarray(self._step_size, dtype=jnp.float32)
        beta = jnp.asarray(self._secondary_step_size, dtype=jnp.float32)
        lam = jnp.asarray(self._trace_decay, dtype=jnp.float32)
        ratio_clip = jnp.asarray(self._ratio_clip, dtype=jnp.float32)
        gamma_s = jnp.squeeze(gamma).astype(jnp.float32)
        reward_s = jnp.squeeze(reward).astype(jnp.float32)
        rho_s = jnp.squeeze(rho).astype(jnp.float32)
        rho_clipped = jnp.minimum(jnp.maximum(rho_s, 0.0), ratio_clip)

        phi = self._augment(observation)
        next_phi = self._augment(next_observation)
        prediction = _finite_cancelling_dot(state.weights, phi)
        next_prediction = _finite_cancelling_dot(state.weights, next_phi)
        td_error = reward_s + _skip_zero_scale(gamma_s, next_prediction) - prediction

        traces = _skip_zero_scale(
            rho_clipped,
            phi + _skip_zero_scale(state.previous_gamma * lam, state.eligibility_traces),
        )
        secondary_dot_trace = _finite_cancelling_dot(state.secondary_weights, traces)
        secondary_dot_phi = _finite_cancelling_dot(state.secondary_weights, phi)

        correction_coefficient = gamma_s * (1.0 - lam)
        scaled_secondary_trace = _skip_zero_scale(
            alpha * correction_coefficient, secondary_dot_trace
        )
        bootstrap_correction = _skip_zero_scale(scaled_secondary_trace, next_phi)
        primary_step = _skip_zero_scale(alpha * td_error, traces) - bootstrap_correction
        secondary_step = _skip_zero_scale(beta * td_error, traces) - _skip_zero_scale(
            _skip_zero_scale(beta, secondary_dot_phi), phi
        )

        terminal = gamma_s == jnp.asarray(0.0, dtype=jnp.float32)
        proposed_state = GradientTDState(  # type: ignore[call-arg]
            weights=state.weights + primary_step,
            secondary_weights=state.secondary_weights + secondary_step,
            eligibility_traces=jnp.where(terminal, jnp.zeros_like(traces), traces),
            previous_gamma=gamma_s,
            step_count=jnp.minimum(state.step_count, _INT32_MAX - 1) + 1,
            birth_timestamp=state.birth_timestamp,
            uptime_s=state.uptime_s,
        )
        inputs_valid = (
            jnp.all(jnp.isfinite(observation))
            & jnp.isfinite(reward_s)
            & ((gamma_s == 0.0) | jnp.all(jnp.isfinite(next_observation)))
            & (gamma_s >= 0.0)
            & (gamma_s <= 1.0)
            & jnp.isfinite(rho_s)
            & (rho_s >= 0.0)
            & (state.step_count >= 0)
        )
        previous_checked = state.replace(  # type: ignore[attr-defined]
            eligibility_traces=_zero_if_unused(
                state.previous_gamma * lam, state.eligibility_traces
            ),
        )
        candidate_metrics = jnp.array(
            [
                td_error**2,
                td_error,
                rho_clipped,
                _stable_rms(proposed_state.weights),
                _stable_rms(proposed_state.secondary_weights),
                jnp.mean(jnp.abs(proposed_state.eligibility_traces)),
            ],
            dtype=jnp.float32,
        )
        update_applied = (
            inputs_valid
            & _floating_tree_is_finite(previous_checked)
            & _floating_tree_is_finite(proposed_state)
            & jnp.all(jnp.isfinite(candidate_metrics))
        )
        new_state = jax.lax.cond(
            update_applied,
            lambda: proposed_state,
            lambda: state,
        )
        return GradientTDUpdateResult(  # type: ignore[call-arg]
            state=new_state,
            prediction=jnp.where(
                update_applied,
                jnp.atleast_1d(prediction),
                jnp.zeros_like(jnp.atleast_1d(prediction)),
            ),
            td_error=jnp.where(update_applied, td_error, jnp.zeros_like(td_error)),
            rho_clipped=jnp.where(update_applied, rho_clipped, jnp.zeros_like(rho_clipped)),
            metrics=jnp.where(update_applied, candidate_metrics, jnp.zeros_like(candidate_metrics)),
            update_applied=update_applied,
        )

    def to_config(self) -> dict[str, Any]:
        """Serialize to dict."""
        return {
            "type": "GradientTDLinearLearner",
            "step_size": self._step_size,
            "secondary_step_size": self._secondary_step_size,
            "trace_decay": self._trace_decay,
            "ratio_clip": self._ratio_clip,
        }

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> GradientTDLinearLearner:
        """Reconstruct from dict."""
        return cls(**_serialized_payload(
            config,
            type_name=cls.__name__,
            fields=frozenset({"step_size", "secondary_step_size", "trace_decay", "ratio_clip"}),
        ))


def run_gradient_td_learning_loop(
    learner: GradientTDLinearLearner,
    state: GradientTDState,
    observations: Array,
    rewards: Array,
    next_observations: Array,
    gammas: Array,
    rhos: Array,
) -> GradientTDArrayResult:
    """Run Gradient-TD/TDC over arrays using ``jax.lax.scan``."""

    state, feature_dim = _gradient_state_contract(state)
    try:
        observations_shape = tuple(observations.shape)
    except Exception as error:
        raise ValueError("observations must expose array metadata") from error
    if len(observations_shape) != 2 or observations_shape[0] < 1:
        raise ValueError("observations must have shape (num_steps, feature_dim)")
    num_steps = observations_shape[0]
    _require_scan_resources(num_steps, feature_dim)
    if num_steps > _MAX_LEARNING_LOOP_STEPS:
        raise ValueError("num_steps exceeds the learning-loop scan limit")
    _array_metadata("observations", observations, (num_steps, feature_dim))
    _array_metadata("next_observations", next_observations, (num_steps, feature_dim))
    for name, value in (("rewards", rewards), ("gammas", gammas), ("rhos", rhos)):
        _array_metadata(name, value, (num_steps,))

    def step_fn(
        carry: GradientTDState,
        inputs: tuple[Array, Array, Array, Array, Array],
    ) -> tuple[GradientTDState, tuple[Array, Array, Array, Array, Array]]:
        obs, reward, next_obs, gamma, rho = inputs
        result = learner._update_jit(carry, obs, reward, next_obs, gamma, rho)
        return (
            result.state,
            (
                result.prediction[0],
                result.td_error,
                result.rho_clipped,
                result.metrics,
                result.update_applied,
            ),
        )

    t0 = time.time()
    final_state, (predictions, td_errors, rho_clipped, metrics, updates_applied) = jax.lax.scan(
        step_fn,
        state,
        (observations, rewards, next_observations, gammas, rhos),
    )
    elapsed = time.time() - t0
    final_state = final_state.replace(  # type: ignore[attr-defined]
        birth_timestamp=state.birth_timestamp,
        uptime_s=state.uptime_s + elapsed,
    )
    return GradientTDArrayResult(  # type: ignore[call-arg]
        state=final_state,
        predictions=predictions,
        td_errors=td_errors,
        rho_clipped=rho_clipped,
        metrics=metrics,
        updates_applied=updates_applied,
    )
