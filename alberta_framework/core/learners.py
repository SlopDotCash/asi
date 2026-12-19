"""Learning units for continual learning (Alberta Plan Step 1).

Combines function approximation with pluggable step-size optimizers under
temporal uniformity: every component updates at every time step, with no
train/eval phases.  Four learner families live here:

- :class:`LinearLearner` — ``y = w @ x + b`` with any core optimizer
  (LMS/IDBD/Autostep/ObGD) and an optional online feature normalizer.
- :class:`MLPLearner` — small MLP with backprop, sparse initialization, and
  dormant-neuron diagnostics/reset for plasticity studies.
- :class:`TDLinearLearner` — linear TD value prediction with eligibility
  traces and TD-aware step-size adaptation (TDIDBD family; Kearney et al.
  2019).
- :class:`TrueOnlineTDLearner` — True Online TD(lambda) with Dutch traces
  (van Seijen & Sutton 2014).

The ``run_*_learning_loop`` functions drive a learner over a
:class:`~alberta_framework.streams.base.ScanStream` inside ``jax.lax.scan``
so the whole loop JIT-compiles; the ``*_batched`` variants ``jax.vmap`` the
same loop over seeds for multi-seed experiments.
"""

import functools
import operator
import time
from typing import Any, Protocol, SupportsIndex, TypeVar, cast

import chex
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import Bool, Float

from alberta_framework._scan_resources import ScanBudget, require_scan_steps, require_step_units
from alberta_framework.core._float32_scalars import (
    validated_float32_scalar,
    validated_float32_scalar_with_ratio,
)
from alberta_framework.core.initializers import sparse_init
from alberta_framework.core.normalizers import (
    EMANormalizerState,
    Normalizer,
    StreamingBatchNormalizerState,
    WelfordNormalizerState,
    _saturating_int32_counter_increment,
)
from alberta_framework.core.optimizers import (
    LMS,
    TDIDBD,
    Bounder,
    Optimizer,
    TDOptimizer,
)
from alberta_framework.core.types import (
    AutostepParamState,
    AutostepState,
    AutoTDIDBDState,
    BatchedLearningResult,
    BatchedMLPResult,
    IDBDParamState,
    IDBDState,
    LearnerState,
    LMSState,
    MLPLearnerState,
    MLPParams,
    NormalizerHistory,
    NormalizerTrackingConfig,
    ObGDState,
    Observation,
    Prediction,
    StepSizeHistory,
    StepSizeTrackingConfig,
    Target,
    TDIDBDState,
    TDLearnerState,
    TDTimeStep,
)
from alberta_framework.core.update_safety import (
    floating_tree_is_finite,
    neutralize_array,
    select_transaction,
)
from alberta_framework.streams.base import ScanStream

_INT32_MAX = 2**31 - 1
_MAX_RESOURCE_BYTES = 256 * 1024 * 1024
# Documented public protocol: README / package ``__init__`` / loop docstrings
# last-fit ``num_steps=10_000`` and batched ``30`` seeds. Not an INT32 cap.
_LEARNING_LOOP_MAX_STEPS = 10_000
_LEARNING_LOOP_MAX_SEEDS = 30
_LEARNING_LOOP_MAX_SEED_STEPS = _LEARNING_LOOP_MAX_SEEDS * _LEARNING_LOOP_MAX_STEPS
_LEARNING_LOOP_BUDGET = ScanBudget(
    "learning-loop",
    maximum_steps=_LEARNING_LOOP_MAX_STEPS,
    maximum_parallel=_LEARNING_LOOP_MAX_SEEDS,
    maximum_step_units=_LEARNING_LOOP_MAX_SEED_STEPS,
)
_FLOAT32_HALF_MIN_SUBNORMAL_DENOMINATOR = 1 << 150
_MLP_CONFIG_FIELDS = frozenset(
    {
        "type",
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
        "track_neuron_utility",
        "neuron_utility_decay",
    }
)
_ACTUAL_INT_TYPES = frozenset({int, *(np.dtype(code).type for code in "bBhHiIlLqQpP")})


def _require_int32(name: str, value: object, *, minimum: int) -> int:
    actual_type = type(value)
    if not any(actual_type is allowed_type for allowed_type in _ACTUAL_INT_TYPES):
        raise ValueError(f"{name} must be an integer in [{minimum}, {_INT32_MAX}]")
    canonical = operator.index(cast(SupportsIndex, value))
    if not minimum <= canonical <= _INT32_MAX:
        raise ValueError(f"{name} must be an integer in [{minimum}, {_INT32_MAX}]")
    return canonical


def _require_learning_loop_steps(name: str, value: object) -> int:
    return require_scan_steps(name, value, _LEARNING_LOOP_BUDGET)


def _require_learning_loop_keys(keys: object) -> int:
    if not isinstance(keys, jax.Array):
        raise TypeError("keys must be a JAX array")
    try:
        typed = jnp.issubdtype(keys.dtype, jax.dtypes.prng_key)
        implementation = str(jax.random.key_impl(keys))
        words = jax.random.key_data(keys)
    except (AttributeError, TypeError, ValueError) as error:
        raise TypeError("keys must be typed threefry2x32 JAX PRNG keys") from error
    if (
        not typed
        or implementation != "threefry2x32"
        or words.dtype != jnp.dtype(jnp.uint32)
    ):
        raise TypeError("keys must be typed threefry2x32 JAX PRNG keys")
    if keys.ndim != 1 or words.shape != (*keys.shape, 2):
        raise ValueError("keys must have shape (num_seeds,)")
    num_seeds = int(keys.shape[0])
    if num_seeds < 1 or num_seeds > _LEARNING_LOOP_MAX_SEEDS:
        raise ValueError(
            f"keys must cover an integer seed count in [1, {_LEARNING_LOOP_MAX_SEEDS}]"
        )
    return num_seeds


def _require_learning_loop_seed_steps(num_steps: int, num_seeds: int) -> None:
    try:
        require_step_units(num_steps, num_seeds, _LEARNING_LOOP_BUDGET)
    except ValueError:
        raise ValueError(
            "learning-loop seed-steps exceed the documented protocol budget "
            f"({_LEARNING_LOOP_MAX_SEED_STEPS})"
        ) from None


def _require_hidden_sizes(hidden_sizes: object) -> tuple[int, ...]:
    if type(hidden_sizes) is not tuple:
        raise ValueError("hidden_sizes must be an actual tuple")
    return tuple(
        _require_int32(f"hidden_sizes[{index}]", width, minimum=1)
        for index, width in enumerate(hidden_sizes)
    )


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


def _require_exact_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be an exact bool")
    return value


def _require_prediction_observation(observation: Observation, feature_dim: int) -> None:
    """Reject inputs ``dot`` would broadcast into many predictions or keep complex."""
    if jnp.shape(observation) != (feature_dim,):
        raise ValueError(f"observation must have shape ({feature_dim},)")
    if jnp.iscomplexobj(observation):
        raise ValueError("observation must be real")


def _preflight_float32_resources(name: str, scalar_count: int) -> None:
    byte_count = 4 * scalar_count
    if scalar_count > _INT32_MAX or byte_count > _INT32_MAX:
        raise ValueError(f"{name} resource must fit signed-int32 scalar and byte bounds")
    if byte_count > _MAX_RESOURCE_BYTES:
        raise ValueError(f"{name} resource must not exceed the 256 MiB budget")


def _learner_clock_has_capacity(step_count: Array) -> Bool[Array, ""]:
    """Validate one learner clock and report whether another commit is identifiable.

    The int32 clock is the only committed-update identity carried by these
    legacy states. Once it reaches ``INT32_MAX``, applying another parameter
    update while retaining the same clock would alias two distinct commits.
    """

    if getattr(step_count, "shape", None) != ():
        raise ValueError("learner step_count must be scalar")
    if getattr(step_count, "dtype", None) != jnp.dtype(jnp.int32):
        raise TypeError("learner step_count must have dtype int32")
    maximum = jnp.asarray(_INT32_MAX, dtype=jnp.int32)
    return (step_count >= 0) & (step_count < maximum)


def _skip_zero_scale(scale: Array, value: Array) -> Array:
    """Skip a collapsed 0*inf product before it becomes NaN."""
    return jnp.where(scale == 0.0, jnp.zeros_like(value), scale * value)


def _exact_scaled_dot_sum(
    w_scaled: Array, x_scaled: Array, bias_scaled: Array
) -> Array:
    """Exact ``sum(w_scaled * x_scaled) + bias_scaled`` as a float32.

    Each product is decomposed into a signed 48-bit integer mantissa
    (frexp mantissas are exact 24-bit integers scaled by 2**24) and an
    exponent. Mantissas accumulate sign-magnitude into base-2**24
    buckets spanning the full float32 exponent range, so no term can
    be absorbed by a larger cancelling term whatever the summation
    order -- an ordinary float32 reduction of the scaled products
    loses a small term added before a large cancellation (products
    2**121, 3*2**-79, -2**121 reduce to 0 instead of 3*2**-79). The
    exact integer sum is rounded once to float32, round-to-nearest-even.
    """
    bucket_bits = 24
    bucket_base = jnp.int64(1 << bucket_bits)
    exp_min = -480
    n_buckets = 40

    mw, ew = jnp.frexp(w_scaled)
    mx, ex = jnp.frexp(x_scaled)
    prod_mant = (mw * 16777216.0).astype(jnp.int64) * (mx * 16777216.0).astype(
        jnp.int64
    )
    prod_exp = ew.astype(jnp.int32) + ex.astype(jnp.int32) - 48
    mb, eb = jnp.frexp(bias_scaled)
    mants = jnp.concatenate(
        [prod_mant, (mb * 16777216.0).astype(jnp.int64).reshape(1)]
    )
    exps = jnp.concatenate([prod_exp, (eb.astype(jnp.int32) - 24).reshape(1)])

    def _add_term(carry, term):
        pos, neg = carry
        mant, exp = term
        mag = jnp.abs(mant)
        for chunk, chunk_exp in ((mag & jnp.int64(0xFFFFFF), exp), (mag >> 24, exp + 24)):
            k = jnp.clip((chunk_exp - exp_min) // bucket_bits, 0, n_buckets - 1)
            offset = (chunk_exp - exp_min) % bucket_bits
            shifted = chunk << offset.astype(jnp.int64)
            pos = pos.at[k].add(jnp.where(mant > 0, shifted, jnp.int64(0)))
            neg = neg.at[k].add(jnp.where(mant < 0, shifted, jnp.int64(0)))
        return (pos, neg), None

    zeros = jnp.zeros(n_buckets, dtype=jnp.int64)
    (pos, neg), _ = jax.lax.scan(_add_term, (zeros, zeros), (mants, exps))

    def _normalize(buckets):
        def _step(carry, bucket):
            total = bucket + carry
            return total // bucket_base, total % bucket_base

        carry, digits = jax.lax.scan(_step, jnp.int64(0), buckets)
        _, extra = jax.lax.scan(_step, carry, jnp.zeros(4, dtype=jnp.int64))
        return jnp.concatenate([digits, extra])

    def _subtract(a, b):
        def _step(borrow, pair):
            x_digit, y_digit = pair
            diff = x_digit - y_digit - borrow
            borrow_out = jnp.where(diff < 0, jnp.int64(1), jnp.int64(0))
            return borrow_out, diff + borrow_out * bucket_base

        borrow, digits = jax.lax.scan(_step, jnp.int64(0), (a, b))
        return digits, borrow

    diff, borrow = _subtract(_normalize(pos), _normalize(neg))
    negative = borrow == 1
    negated, _ = _subtract(jnp.zeros_like(diff), diff)
    mag_digits = jnp.where(negative, negated, diff)

    idx = jnp.arange(mag_digits.shape[0])
    h = jnp.max(jnp.where(mag_digits != 0, idx, -1))
    top = mag_digits[jnp.maximum(h, 0)]
    next_digit = mag_digits[jnp.maximum(h - 1, 0)]
    # bit length of top (1..24 when top > 0), by binary splitting
    bl = jnp.int32(0)
    v = top.astype(jnp.int32)
    for shift_bits in (16, 8, 4, 2, 1):
        take = v >= (1 << shift_bits)
        bl = jnp.where(take, bl + shift_bits, bl)
        v = jnp.where(take, v >> shift_bits, v)
    bl = bl + jnp.where(top > 0, 1, 0)
    top24 = (top << (24 - bl).astype(jnp.int64)) | (next_digit >> bl.astype(jnp.int64))
    round_bit = (next_digit >> (bl - 1).astype(jnp.int64)) & jnp.int64(1)
    sticky = ((next_digit & ((jnp.int64(1) << (bl - 1).astype(jnp.int64)) - 1)) != 0) | jnp.any(
        (mag_digits != 0) & (idx < h - 1)
    )
    round_up = (round_bit == 1) & (sticky | ((top24 & jnp.int64(1)) == 1))
    top24 = top24 + jnp.where(round_up, jnp.int64(1), jnp.int64(0))
    mant_overflow = top24 == bucket_base
    top24 = jnp.where(mant_overflow, top24 >> 1, top24)
    shift = 24 * h + bl - 24 + jnp.where(mant_overflow, 1, 0)
    rounded = jnp.ldexp(top24.astype(jnp.float32), exp_min + shift)
    exact_small = jnp.ldexp(top.astype(jnp.float32), jnp.int32(exp_min))
    result = jnp.where(h <= 0, exact_small, rounded)
    result = jnp.where(h < 0, jnp.float32(0.0), result)
    return jnp.where(negative, -result, result)


def _finite_cancelling_dot(weights: Array, features: Array, bias: Array) -> Array:
    """Compute ``weights @ features + bias``, recovering finite cancelling sums.

    The direct dot is kept bit-for-bit whenever it is finite or any input
    is non-finite. Only when finite inputs overflow in the pairwise
    products or the reduction is the sum recomputed after a shared
    power-of-two rescale, and only when that rescale is exact for every
    active pair (each scaled factor round-trips). The scaled sum itself
    is accumulated exactly in integer buckets (see
    :func:`_exact_scaled_dot_sum`), so a small term cannot be absorbed
    by a larger cancelling term in the reduction. A representable
    prediction is recovered instead of collapsing to NaN/inf.
    """
    direct = jnp.dot(weights, features) + bias
    can_recover = (
        ~jnp.isfinite(direct)
        & jnp.all(jnp.isfinite(weights))
        & jnp.all(jnp.isfinite(features))
        & jnp.isfinite(bias)
    )

    def _recover() -> Array:
        _, w_exp = jnp.frexp(weights)
        _, x_exp = jnp.frexp(features)
        _, b_exp = jnp.frexp(bias)
        magnitude_mask = jnp.uint32(0x7FFFFFFF)
        weight_bits = jax.lax.bitcast_convert_type(weights, jnp.uint32)
        feature_bits = jax.lax.bitcast_convert_type(features, jnp.uint32)
        active = ((weight_bits & magnitude_mask) != 0) & (
            (feature_bits & magnitude_mask) != 0
        )
        pair_exp = jnp.where(
            active,
            w_exp.astype(jnp.int32) + x_exp.astype(jnp.int32),
            jnp.asarray(-1024, dtype=jnp.int32),
        )
        max_pair_exp = jnp.maximum(jnp.max(pair_exp), b_exp.astype(jnp.int32))
        headroom = max(weights.shape[0] - 1, 0).bit_length() + 2
        total_shift = jnp.maximum(max_pair_exp + headroom - 126, 0)
        half_shift = total_shift // 2
        rem_shift = total_shift - half_shift
        w_scaled = jnp.where(active, jnp.ldexp(weights, -half_shift), 0.0)
        x_scaled = jnp.where(active, jnp.ldexp(features, -rem_shift), 0.0)
        restored_weights = jax.lax.bitcast_convert_type(
            jnp.ldexp(w_scaled, half_shift), jnp.uint32
        )
        restored_features = jax.lax.bitcast_convert_type(
            jnp.ldexp(x_scaled, rem_shift), jnp.uint32
        )
        # The rescale must be exact for every active factor; the scaled
        # sum is then accumulated exactly, so no product-magnitude
        # floor is needed to keep the reduction honest.
        exact_scaling = jnp.all(
            ~active
            | (
                (restored_weights == weight_bits)
                & (restored_features == feature_bits)
            )
        )
        bias_scaled = jnp.ldexp(bias, -total_shift)
        bias_bits = jax.lax.bitcast_convert_type(bias, jnp.uint32)
        bias_exact = (bias == 0.0) | (
            jax.lax.bitcast_convert_type(jnp.ldexp(bias_scaled, total_shift), jnp.uint32)
            == bias_bits
        )
        total_scaled = _exact_scaled_dot_sum(w_scaled, x_scaled, bias_scaled)
        step1 = jnp.clip(total_shift, -126, 127)
        rem1 = total_shift - step1
        step2 = jnp.clip(rem1, -126, 127)
        rem2 = rem1 - step2
        recovered = jnp.ldexp(jnp.ldexp(jnp.ldexp(total_scaled, step1), step2), rem2)
        return jnp.where(can_recover & exact_scaling & bias_exact, recovered, direct)

    return cast(Array, jax.lax.cond(can_recover, _recover, lambda: direct))


def _reduction_safe_row_l2_norm(values: Array) -> Array:
    """Keep representable row norms finite when their square sum overflows."""

    direct = jnp.sqrt(jnp.sum(values * values, axis=1) + 1e-12)
    scale = jnp.max(jnp.abs(values), axis=1, keepdims=True)
    _, exponents = jnp.frexp(scale)
    scaled = jnp.ldexp(values, -exponents)
    stable = jnp.ldexp(
        jnp.sqrt(jnp.sum(scaled * scaled, axis=1)),
        jnp.squeeze(exponents, axis=1),
    )
    reduction_only_overflow = ~jnp.isfinite(direct) & jnp.all(
        jnp.isfinite(values), axis=1
    )
    return jnp.where(reduction_only_overflow, stable, direct)


# Type variable for TD stream state
StateT = TypeVar("StateT")

# Type alias for any optimizer type
AnyOptimizer = (
    Optimizer[LMSState]
    | Optimizer[IDBDState]
    | Optimizer[AutostepState]
    | Optimizer[ObGDState]
    | Optimizer[AutostepParamState]
    | Optimizer[IDBDParamState]
)

# Type alias for any TD optimizer type
AnyTDOptimizer = TDOptimizer[TDIDBDState] | TDOptimizer[AutoTDIDBDState]


@chex.dataclass(frozen=True)
class UpdateResult:
    """Result of a learner update step.

    Attributes:
        state: Updated learner state
        prediction: Prediction made before update
        error: Prediction error
        metrics: Array of metrics -- shape (3,) without normalizer,
            (4,) with normalizer
        update_applied: Whether the complete learner transaction committed
    """

    state: LearnerState
    prediction: Prediction
    error: Float[Array, ""]
    metrics: Array
    update_applied: Bool[Array, ""]


@chex.dataclass(frozen=True)
class MLPUpdateResult:
    """Result of an MLP learner update step.

    Attributes:
        state: Updated MLP learner state
        prediction: Prediction made before update
        error: Prediction error
        metrics: Array of metrics -- shape (3,) without normalizer,
            (4,) with normalizer
    """

    state: MLPLearnerState
    prediction: Prediction
    error: Float[Array, ""]
    metrics: Array
    update_applied: Bool[Array, ""]


class LinearLearner:
    """Linear function approximator with pluggable optimizer and optional normalizer.

    Computes predictions as: ``y = w @ x + b``

    The learner maintains weights and bias, delegating the adaptation
    of learning rates to the optimizer (e.g., LMS or IDBD).

    This follows the Alberta Plan philosophy of temporal uniformity:
    every component updates at every time step.

    Attributes:
        optimizer: The optimizer to use for weight updates
        normalizer: Optional online feature normalizer
    """

    def __init__(
        self,
        optimizer: AnyOptimizer | None = None,
        normalizer: (
            Normalizer[EMANormalizerState]
            | Normalizer[WelfordNormalizerState]
            | Normalizer[StreamingBatchNormalizerState]
            | None
        ) = None,
    ):
        """Initialize the linear learner.

        Args:
            optimizer: Optimizer for weight updates. Defaults to LMS(0.01)
            normalizer: Optional feature normalizer (e.g. EMANormalizer, WelfordNormalizer)
        """
        self._optimizer: AnyOptimizer = (
            optimizer if optimizer is not None else LMS(step_size=0.01)
        )
        self._normalizer = normalizer

    @property
    def normalizer(
        self,
    ) -> (
        Normalizer[EMANormalizerState]
        | Normalizer[WelfordNormalizerState]
        | Normalizer[StreamingBatchNormalizerState]
        | None
    ):
        """The feature normalizer, or None if normalization is disabled."""
        return self._normalizer

    def init(self, feature_dim: int) -> LearnerState:
        """Initialize learner state.

        Args:
            feature_dim: Dimension of the input feature vector

        Returns:
            Initial learner state with zero weights and bias
        """
        feature_dim = _require_int32("feature_dim", feature_dim, minimum=1)
        _preflight_float32_resources("linear learner state", feature_dim + 2)
        optimizer_state = self._optimizer.init(feature_dim)

        normalizer_state = None
        if self._normalizer is not None:
            normalizer_state = self._normalizer.init(feature_dim)

        return LearnerState(
            weights=jnp.zeros(feature_dim, dtype=jnp.float32),
            bias=jnp.array(0.0, dtype=jnp.float32),
            optimizer_state=optimizer_state,
            normalizer_state=normalizer_state,
            step_count=jnp.array(0, dtype=jnp.int32),
            birth_timestamp=time.time(),
            uptime_s=0.0,
        )

    def predict(self, state: LearnerState, observation: Observation) -> Prediction:
        """Compute prediction for a raw observation.

        When a normalizer is configured the observation is normalized with the
        statistics held in ``state`` first, so the prediction is the one the
        learned weights were trained to produce. ``update`` reports the same
        prediction for the statistics it commits.

        Args:
            state: Current learner state
            observation: Raw input feature vector

        Returns:
            Scalar prediction ``y = w @ phi(x) + b`` where ``phi`` is the
            configured normalizer (identity when none is configured)
        """
        _require_prediction_observation(observation, state.weights.size)
        obs = observation
        if self._normalizer is not None and state.normalizer_state is not None:
            obs = self._normalizer.normalize_only(state.normalizer_state, observation)
        return self._predict_normalized(state, obs)

    @staticmethod
    def _predict_normalized(state: LearnerState, normalized: Observation) -> Prediction:
        """Affine map on an observation the normalizer has already processed."""
        return jnp.atleast_1d(_finite_cancelling_dot(state.weights, normalized, state.bias))

    def update(
        self,
        state: LearnerState,
        observation: Observation,
        target: Target,
    ) -> UpdateResult:
        """Update learner given observation and target.

        Performs one step of the learning algorithm:
        1. Optionally normalize observation
        2. Compute prediction
        3. Compute error
        4. Get weight updates from optimizer
        5. Apply updates to weights and bias

        Args:
            state: Current learner state
            observation: Input feature vector
            target: Desired output

        Returns:
            UpdateResult with new state, prediction, error, and metrics
        """
        clock_has_capacity = _learner_clock_has_capacity(state.step_count)
        new_normalizer_state = state.normalizer_state
        obs = observation
        normalizer_update_applied = jnp.asarray(True, dtype=jnp.bool_)
        if self._normalizer is not None and state.normalizer_state is not None:
            normalizer_result = self._normalizer.normalize_with_diagnostics(
                state.normalizer_state, observation
            )
            obs = normalizer_result.normalized
            new_normalizer_state = normalizer_result.state
            normalizer_update_applied = normalizer_result.update_applied

        prediction = self._predict_normalized(state, obs)

        error = jnp.squeeze(target) - jnp.squeeze(prediction)

        opt_update = self._optimizer.update(
            state.optimizer_state,
            error,
            obs,
        )

        new_weights = state.weights + opt_update.weight_delta
        new_bias = state.bias + opt_update.bias_delta

        candidate_state = LearnerState(
            weights=new_weights,
            bias=new_bias,
            optimizer_state=opt_update.new_state,
            normalizer_state=new_normalizer_state,
            step_count=_saturating_int32_counter_increment(state.step_count),
            birth_timestamp=state.birth_timestamp,
            uptime_s=state.uptime_s,
        )

        # Pack metrics as array for scan compatibility
        squared_error = error**2
        mean_step_size = opt_update.metrics.get("mean_step_size", 0.0)

        if self._normalizer is not None and new_normalizer_state is not None:
            normalizer_mean_var = jnp.mean(new_normalizer_state.var)
            # Recover reduction overflow only when each variance is finite.
            normalizer_mean_var = jnp.where(
                jnp.isinf(normalizer_mean_var) & jnp.all(jnp.isfinite(new_normalizer_state.var)),
                jnp.sum(new_normalizer_state.var / new_normalizer_state.var.size),
                normalizer_mean_var,
            )
            metrics = jnp.array(
                [squared_error, error, mean_step_size, normalizer_mean_var],
                dtype=jnp.float32,
            )
        else:
            metrics = jnp.array(
                [squared_error, error, mean_step_size], dtype=jnp.float32
            )

        inputs_valid = jnp.all(jnp.isfinite(observation)) & jnp.all(
            jnp.isfinite(target)
        )
        update_applied = (
            clock_has_capacity
            & floating_tree_is_finite(state)
            & inputs_valid
            & normalizer_update_applied
            & opt_update.update_applied
            & floating_tree_is_finite(candidate_state)
            & jnp.all(jnp.isfinite(prediction))
            & jnp.isfinite(error)
            & jnp.all(jnp.isfinite(metrics))
        )
        new_state = select_transaction(
            update_applied, candidate_state, state
        ).replace(  # type: ignore[attr-defined]
            birth_timestamp=state.birth_timestamp,
            uptime_s=state.uptime_s,
        )

        return UpdateResult(
            state=new_state,
            prediction=neutralize_array(update_applied, prediction),
            error=neutralize_array(update_applied, jnp.atleast_1d(error)),
            metrics=neutralize_array(update_applied, metrics),
            update_applied=update_applied,
        )


def _maybe_record(
    should_record: Array,
    history: Array | None,
    recording_idx: Array,
    value: Array,
) -> Array | None:
    """Conditionally write *value* into *history* at *recording_idx*.

    Returns *history* unchanged when it is ``None`` or when *should_record* is
    ``False``.  Intended for use inside ``jax.lax.scan`` bodies.
    """
    if history is None:
        return None
    result: Array = jax.lax.cond(
        should_record,
        lambda _: history.at[recording_idx].set(value),
        lambda _: history,
        None,
    )
    return result


def run_learning_loop[StreamStateT](
    learner: LinearLearner,
    stream: ScanStream[StreamStateT],
    num_steps: int,
    key: Array,
    learner_state: LearnerState | None = None,
    step_size_tracking: StepSizeTrackingConfig | None = None,
    normalizer_tracking: NormalizerTrackingConfig | None = None,
) -> (
    tuple[LearnerState, Array]
    | tuple[LearnerState, Array, StepSizeHistory]
    | tuple[LearnerState, Array, NormalizerHistory]
    | tuple[LearnerState, Array, StepSizeHistory, NormalizerHistory]
):
    """Run the learning loop using jax.lax.scan.

    This is a JIT-compiled learning loop that uses scan for efficiency.
    It returns metrics as a fixed-size array rather than a list of dicts.

    Supports both plain and normalized learners. When the learner has a
    normalizer, metrics have 4 columns; otherwise 3 columns.

    Args:
        learner: The learner to train
        stream: Experience stream providing (observation, target) pairs
        num_steps: Number of learning steps to run
        key: JAX random key for stream initialization
        learner_state: Initial state (if None, will be initialized from stream)
        step_size_tracking: Optional config for recording per-weight step-sizes.
            When provided, returns StepSizeHistory.
        normalizer_tracking: Optional config for recording per-feature normalizer
            state. When provided, returns NormalizerHistory with means and
            variances over time.

    Returns:
        If no tracking:
            Tuple of (final_state, metrics_array) where metrics_array has shape
            (num_steps, 3) or (num_steps, 4) depending on normalizer
        If step_size_tracking only:
            Tuple of (final_state, metrics_array, step_size_history)
        If normalizer_tracking only:
            Tuple of (final_state, metrics_array, normalizer_history)
        If both:
            Tuple of (final_state, metrics_array, step_size_history, normalizer_history)

    Raises:
        ValueError: If tracking interval is invalid or ``num_steps`` exceeds
            the documented protocol ceiling (``10_000``)
    """
    num_steps = _require_learning_loop_steps("num_steps", num_steps)
    _preflight_float32_resources("learning loop scan result", num_steps * 4)
    # Validate tracking configs
    if step_size_tracking is not None:
        if step_size_tracking.interval < 1:
            raise ValueError(
                f"step_size_tracking.interval must be >= 1, got {step_size_tracking.interval}"
            )
        if step_size_tracking.interval > num_steps:
            raise ValueError(
                f"step_size_tracking.interval ({step_size_tracking.interval}) "
                f"must be <= num_steps ({num_steps})"
            )

    if normalizer_tracking is not None:
        if learner.normalizer is None:
            raise ValueError("normalizer_tracking requires a learner with a normalizer")
        if normalizer_tracking.interval < 1:
            raise ValueError(
                f"normalizer_tracking.interval must be >= 1, got {normalizer_tracking.interval}"
            )
        if normalizer_tracking.interval > num_steps:
            raise ValueError(
                f"normalizer_tracking.interval ({normalizer_tracking.interval}) "
                f"must be <= num_steps ({num_steps})"
            )

    # Initialize states
    if learner_state is None:
        learner_state = learner.init(stream.feature_dim)
    stream_state = stream.init(key)

    feature_dim = stream.feature_dim

    # No tracking - simple case
    if step_size_tracking is None and normalizer_tracking is None:

        def step_fn(
            carry: tuple[LearnerState, StreamStateT], idx: Array
        ) -> tuple[tuple[LearnerState, StreamStateT], Array]:
            l_state, s_state = carry
            timestep, new_s_state = stream.step(s_state, idx)
            result = learner.update(l_state, timestep.observation, timestep.target)
            return (result.state, new_s_state), result.metrics

        t0 = time.time()
        (final_learner, _), metrics = jax.lax.scan(
            step_fn, (learner_state, stream_state), jnp.arange(num_steps)
        )
        jax.block_until_ready((final_learner, metrics))  # type: ignore[no-untyped-call]
        elapsed = time.time() - t0
        final_learner = final_learner.replace(  # type: ignore[attr-defined]
            birth_timestamp=learner_state.birth_timestamp,
            uptime_s=learner_state.uptime_s + elapsed,
        )

        return final_learner, metrics

    # Tracking enabled - need to set up history arrays
    ss_interval = step_size_tracking.interval if step_size_tracking else num_steps + 1
    norm_interval = normalizer_tracking.interval if normalizer_tracking else num_steps + 1

    ss_num_recordings = -(-num_steps // ss_interval) if step_size_tracking else 0
    norm_num_recordings = -(-num_steps // norm_interval) if normalizer_tracking else 0

    # Pre-allocate step-size history arrays
    ss_history = (
        jnp.zeros((ss_num_recordings, feature_dim), dtype=jnp.float32)
        if step_size_tracking
        else None
    )
    ss_bias_history = (
        jnp.zeros(ss_num_recordings, dtype=jnp.float32)
        if step_size_tracking and step_size_tracking.include_bias
        else None
    )
    ss_rec_indices = jnp.zeros(ss_num_recordings, dtype=jnp.int32) if step_size_tracking else None

    # Check if we need to track Autostep normalizers
    track_autostep_normalizers = hasattr(learner_state.optimizer_state, "normalizers")
    ss_normalizers = (
        jnp.zeros((ss_num_recordings, feature_dim), dtype=jnp.float32)
        if step_size_tracking and track_autostep_normalizers
        else None
    )

    # Pre-allocate normalizer state history arrays
    norm_means = (
        jnp.zeros((norm_num_recordings, feature_dim), dtype=jnp.float32)
        if normalizer_tracking
        else None
    )
    norm_vars = (
        jnp.zeros((norm_num_recordings, feature_dim), dtype=jnp.float32)
        if normalizer_tracking
        else None
    )
    norm_rec_indices = (
        jnp.zeros(norm_num_recordings, dtype=jnp.int32) if normalizer_tracking else None
    )

    def step_fn_with_tracking(
        carry: tuple[
            LearnerState,
            StreamStateT,
            Array | None,
            Array | None,
            Array | None,
            Array | None,
            Array | None,
            Array | None,
            Array | None,
        ],
        idx: Array,
    ) -> tuple[
        tuple[
            LearnerState,
            StreamStateT,
            Array | None,
            Array | None,
            Array | None,
            Array | None,
            Array | None,
            Array | None,
            Array | None,
        ],
        Array,
    ]:
        (
            l_state,
            s_state,
            ss_hist,
            ss_bias_hist,
            ss_rec,
            ss_norm,
            n_means,
            n_vars,
            n_rec,
        ) = carry

        # Perform learning step
        timestep, new_s_state = stream.step(s_state, idx)
        result = learner.update(l_state, timestep.observation, timestep.target)

        # Step-size tracking
        new_ss_hist = ss_hist
        new_ss_bias_hist = ss_bias_hist
        new_ss_rec = ss_rec
        new_ss_norm = ss_norm

        if ss_hist is not None:
            should_record_ss = (idx % ss_interval) == 0
            recording_idx = idx // ss_interval

            # Extract current step-sizes
            opt_state = result.state.optimizer_state
            if hasattr(opt_state, "log_step_sizes"):
                # IDBD stores log step-sizes
                weight_ss = jnp.exp(opt_state.log_step_sizes)
                bias_ss = opt_state.bias_step_size
            elif hasattr(opt_state, "step_sizes"):
                # Autostep stores step-sizes directly
                weight_ss = opt_state.step_sizes
                bias_ss = opt_state.bias_step_size
            else:
                # LMS has a single fixed step-size
                weight_ss = jnp.full(feature_dim, opt_state.step_size)
                bias_ss = opt_state.step_size

            new_ss_hist = _maybe_record(should_record_ss, ss_hist, recording_idx, weight_ss)
            new_ss_bias_hist = _maybe_record(
                should_record_ss, ss_bias_hist, recording_idx, bias_ss
            )
            new_ss_rec = _maybe_record(should_record_ss, ss_rec, recording_idx, idx)
            # Track Autostep normalizers (v_i) if applicable
            if ss_norm is not None and hasattr(opt_state, "normalizers"):
                new_ss_norm = _maybe_record(
                    should_record_ss, ss_norm, recording_idx, opt_state.normalizers
                )

        # Normalizer state tracking
        new_n_means = n_means
        new_n_vars = n_vars
        new_n_rec = n_rec

        if n_means is not None:
            should_record_norm = (idx % norm_interval) == 0
            norm_recording_idx = idx // norm_interval

            norm_state = result.state.normalizer_state
            new_n_means = _maybe_record(
                should_record_norm, n_means, norm_recording_idx, norm_state.mean
            )
            new_n_vars = _maybe_record(
                should_record_norm, n_vars, norm_recording_idx, norm_state.var
            )
            new_n_rec = _maybe_record(should_record_norm, n_rec, norm_recording_idx, idx)

        return (
            result.state,
            new_s_state,
            new_ss_hist,
            new_ss_bias_hist,
            new_ss_rec,
            new_ss_norm,
            new_n_means,
            new_n_vars,
            new_n_rec,
        ), result.metrics

    initial_carry = (
        learner_state,
        stream_state,
        ss_history,
        ss_bias_history,
        ss_rec_indices,
        ss_normalizers,
        norm_means,
        norm_vars,
        norm_rec_indices,
    )

    t0 = time.time()
    (
        (
            final_learner,
            _,
            final_ss_hist,
            final_ss_bias_hist,
            final_ss_rec,
            final_ss_norm,
            final_n_means,
            final_n_vars,
            final_n_rec,
        ),
        metrics,
    ) = jax.lax.scan(step_fn_with_tracking, initial_carry, jnp.arange(num_steps))
    jax.block_until_ready((final_learner, metrics))  # type: ignore[no-untyped-call]
    elapsed = time.time() - t0
    final_learner = final_learner.replace(  # type: ignore[attr-defined]
        birth_timestamp=learner_state.birth_timestamp,
        uptime_s=learner_state.uptime_s + elapsed,
    )

    # Build return values based on what was tracked
    ss_history_result = None
    if step_size_tracking is not None and final_ss_hist is not None:
        ss_history_result = StepSizeHistory(
            step_sizes=final_ss_hist,
            bias_step_sizes=final_ss_bias_hist,
            recording_indices=final_ss_rec,
            normalizers=final_ss_norm,
        )

    norm_history_result = None
    if normalizer_tracking is not None and final_n_means is not None:
        norm_history_result = NormalizerHistory(
            means=final_n_means,
            variances=final_n_vars,
            recording_indices=final_n_rec,
        )

    # Return appropriate tuple based on what was tracked
    if ss_history_result is not None and norm_history_result is not None:
        return final_learner, metrics, ss_history_result, norm_history_result
    elif ss_history_result is not None:
        return final_learner, metrics, ss_history_result
    elif norm_history_result is not None:
        return final_learner, metrics, norm_history_result
    else:
        return final_learner, metrics


def run_learning_loop_batched[StreamStateT](
    learner: LinearLearner,
    stream: ScanStream[StreamStateT],
    num_steps: int,
    keys: Array,
    learner_state: LearnerState | None = None,
    step_size_tracking: StepSizeTrackingConfig | None = None,
    normalizer_tracking: NormalizerTrackingConfig | None = None,
) -> BatchedLearningResult:
    """Run learning loop across multiple seeds in parallel using jax.vmap.

    All seeds share one compiled program, so multi-seed experiments
    parallelize on accelerators instead of running sequentially.

    Supports both plain and normalized learners.

    Args:
        learner: The learner to train
        stream: Experience stream providing (observation, target) pairs
        num_steps: Number of learning steps to run per seed
        keys: Typed Threefry JAX random keys with shape (num_seeds,)
        learner_state: Initial state (if None, will be initialized from stream).
            The same initial state is used for all seeds.
        step_size_tracking: Optional config for recording per-weight step-sizes.
            When provided, history arrays have shape (num_seeds, num_recordings, ...)
        normalizer_tracking: Optional config for recording normalizer state.
            When provided, history arrays have shape (num_seeds, num_recordings, ...)

    Returns:
        BatchedLearningResult containing:
            - states: Batched final states with shape (num_seeds, ...) for each array
            - metrics: Array of shape (num_seeds, num_steps, num_cols)
            - step_size_history: Batched history or None if tracking disabled
            - normalizer_history: Batched history or None if tracking disabled

    Examples:
    ```python
    import jax.random as jr
    from alberta_framework import LinearLearner, IDBD, RandomWalkStream
    from alberta_framework import run_learning_loop_batched

    stream = RandomWalkStream(feature_dim=10)
    learner = LinearLearner(optimizer=IDBD())

    # Run 30 seeds in parallel
    keys = jr.split(jr.key(42), 30)
    result = run_learning_loop_batched(learner, stream, num_steps=10000, keys=keys)

    # result.metrics has shape (30, 10000, 3)
    mean_error = result.metrics[:, :, 0].mean(axis=0)  # Average over seeds
    ```
    """
    num_steps = _require_learning_loop_steps("num_steps", num_steps)
    num_seeds = _require_learning_loop_keys(keys)
    _require_learning_loop_seed_steps(num_steps, num_seeds)

    # Define single-seed function that returns consistent structure
    def single_seed_run(
        key: Array,
    ) -> tuple[LearnerState, Array, StepSizeHistory | None, NormalizerHistory | None]:
        result = run_learning_loop(
            learner, stream, num_steps, key, learner_state,
            step_size_tracking, normalizer_tracking,
        )

        # Unpack based on what tracking was enabled
        if step_size_tracking is not None and normalizer_tracking is not None:
            state, metrics, ss_history, norm_history = cast(
                tuple[LearnerState, Array, StepSizeHistory, NormalizerHistory],
                result,
            )
            return state, metrics, ss_history, norm_history
        elif step_size_tracking is not None:
            state, metrics, ss_history = cast(
                tuple[LearnerState, Array, StepSizeHistory], result
            )
            return state, metrics, ss_history, None
        elif normalizer_tracking is not None:
            state, metrics, norm_history = cast(
                tuple[LearnerState, Array, NormalizerHistory], result
            )
            return state, metrics, None, norm_history
        else:
            state, metrics = cast(tuple[LearnerState, Array], result)
            return state, metrics, None, None

    # vmap over the keys dimension
    t0 = time.time()
    batched_states, batched_metrics, batched_ss_history, batched_norm_history = jax.vmap(
        single_seed_run
    )(keys)
    jax.block_until_ready(  # type: ignore[no-untyped-call]
        (batched_states, batched_metrics, batched_ss_history, batched_norm_history)
    )
    elapsed = time.time() - t0
    batched_states = batched_states.replace(  # type: ignore[attr-defined]
        birth_timestamp=np.full(
            num_seeds,
            learner_state.birth_timestamp if learner_state is not None else t0,
            dtype=np.float64,
        ),
        uptime_s=np.full(
            num_seeds,
            (learner_state.uptime_s if learner_state is not None else 0.0) + elapsed,
            dtype=np.float64,
        ),
    )

    # Reconstruct batched histories if tracking was enabled
    if step_size_tracking is not None and batched_ss_history is not None:
        batched_step_size_history = StepSizeHistory(
            step_sizes=batched_ss_history.step_sizes,
            bias_step_sizes=batched_ss_history.bias_step_sizes,
            recording_indices=batched_ss_history.recording_indices,
            normalizers=batched_ss_history.normalizers,
        )
    else:
        batched_step_size_history = None

    if normalizer_tracking is not None and batched_norm_history is not None:
        batched_normalizer_history = NormalizerHistory(
            means=batched_norm_history.means,
            variances=batched_norm_history.variances,
            recording_indices=batched_norm_history.recording_indices,
        )
    else:
        batched_normalizer_history = None

    return BatchedLearningResult(
        states=batched_states,
        metrics=batched_metrics,
        step_size_history=batched_step_size_history,
        normalizer_history=batched_normalizer_history,
    )


def metrics_to_dicts(metrics: Array, normalized: bool = False) -> list[dict[str, float]]:
    """Convert metrics array to list of dicts for backward compatibility.

    Args:
        metrics: Array of shape (num_steps, 3) or (num_steps, 4)
        normalized: If True, expects 4 columns including normalizer_mean_var

    Returns:
        List of metric dictionaries
    """
    result = []
    for row in metrics:
        d = {
            "squared_error": float(row[0]),
            "error": float(row[1]),
            "mean_step_size": float(row[2]),
        }
        if normalized and len(row) > 3:
            d["normalizer_mean_var"] = float(row[3])
        result.append(d)
    return result


# =============================================================================
# MLP Learner (Step 2 of Alberta Plan)
# =============================================================================


def _update_from_gradient_with_diagnostics(
    optimizer: Any,
    state: Any,
    gradient: Array,
    *,
    error: Array | None,
    param: Array | None = None,
) -> tuple[Array, Any, Bool[Array, ""]]:
    """Adapt a learner's additive trace direction to the checked optimizer API.

    With no separate error, shared trunks already supply an additive update
    direction (the negative loss gradient). Baseline optimizers consume loss
    gradients instead; reverse their input and descent step at this boundary.
    """
    loss_gradient_path = error is None and optimizer.gradient_update_returns_delta()
    optimizer_gradient = -gradient if loss_gradient_path else gradient
    if optimizer.gradient_update_requires_param():
        if param is None:
            raise ValueError(
                f"{type(optimizer).__name__} requires the current parameter "
                "for gradient updates"
            )
        result = optimizer.update_from_gradient_checked(
            state, optimizer_gradient, error=error, param=param
        )
    else:
        result = optimizer.update_from_gradient_checked(state, optimizer_gradient, error=error)
    step = -result.step if loss_gradient_path else result.step
    return step, result.new_state, result.update_applied


def _gradient_step_error(optimizer: Any, error: Array) -> Array:
    """Multiplier/bounder error for one optimizer's returned gradient step."""
    return jnp.ones_like(error) if optimizer.gradient_update_returns_delta() else error


class MLPLearner:
    """Multi-layer perceptron with composable optimizer, bounder, and normalizer.

    Architecture: ``Input -> [Dense(H) -> LayerNorm -> LeakyReLU] x N -> Dense(1)``

    When ``use_layer_norm=False``, the architecture simplifies to:
    ``Input -> [Dense(H) -> LeakyReLU] x N -> Dense(1)``

    Uses parameterless layer normalization and sparse initialization following
    Elsayed et al. 2024. Accepts a pluggable optimizer (LMS, Autostep), an
    optional bounder (ObGDBounding), and an optional feature normalizer
    (EMANormalizer, WelfordNormalizer).

    The update flow:
    1. If normalizer: normalize observation, update normalizer state
    2. Forward pass + ``jax.grad`` to get per-layer prediction gradients
    3. Update eligibility traces: ``z = gamma * lamda * z + grad``
    4. Per-layer optimizer step: ``step, new_opt = optimizer.update_from_gradient(state, z)``
    5. If bounder: bound all steps globally
    6. Apply: ``param += scale * error * step``

    Reference: Elsayed et al. 2024, "Streaming Deep Reinforcement Learning
    Finally Works"

    Attributes:
        hidden_sizes: Tuple of hidden layer sizes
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
    observations (1D arrays of shape ``(feature_dim,)``). This is the
    intended usage for daemon-style deployments.

    For low-latency daemon use, pre-compile ``predict`` and ``update``
    at startup by running a dummy warmup call:

    ```python
    dummy_obs = jnp.zeros(feature_dim)
    dummy_target = jnp.zeros(1)
    _ = learner.predict(state, dummy_obs)
    result = learner.update(state, dummy_obs, dummy_target)
    ```
    """

    def __init__(
        self,
        hidden_sizes: tuple[int, ...] = (128, 128),
        optimizer: AnyOptimizer | None = None,
        step_size: float = 1.0,
        bounder: Bounder | None = None,
        gamma: float = 0.0,
        lamda: float = 0.0,
        normalizer: (
            Normalizer[EMANormalizerState] | Normalizer[WelfordNormalizerState] | None
        ) = None,
        sparsity: float = 0.9,
        leaky_relu_slope: float = 0.01,
        use_layer_norm: bool = True,
        head_optimizer: AnyOptimizer | None = None,
        track_neuron_utility: bool = False,
        neuron_utility_decay: float = 0.99,
    ):
        """Initialize MLP learner.

        Args:
            hidden_sizes: Tuple of hidden layer sizes (default: two layers of 128)
            optimizer: Optimizer for weight updates. Defaults to LMS(step_size).
                Must support ``init_for_shape`` and ``update_from_gradient``.
            step_size: Base learning rate (used only when optimizer is None,
                default: 1.0)
            bounder: Optional update bounder (e.g. ObGDBounding for ObGD-style
                bounding). When None, no bounding is applied.
            gamma: Discount factor for trace decay (default: 0.0 for supervised)
            lamda: Eligibility trace decay parameter (default: 0.0 for supervised)
            normalizer: Optional feature normalizer. When provided, features are
                normalized before prediction and learning.
            sparsity: Fraction of weights zeroed out per output neuron (default: 0.9)
            leaky_relu_slope: Negative slope for LeakyReLU (default: 0.01)
            use_layer_norm: Whether to apply parameterless layer normalization
                between hidden layers (default: True). Set to False for ablation
                studies.
            head_optimizer: Optional separate optimizer for the output (head) layer.
                When None (default), all layers use ``optimizer``. When set, hidden
                layers use ``optimizer`` while the output layer uses
                ``head_optimizer``. This enables hybrid configurations like
                stable LMS for the trunk with adaptive Autostep for the head.
            track_neuron_utility: When True, maintain a per-hidden-unit EMA of
                the gradient L2 norm in ``MLPLearnerState.neuron_utility``.
                Enables dormant-neuron detection for long-running continual agents.
                Default False to avoid overhead when unused.
            neuron_utility_decay: EMA decay for neuron utility (default 0.99).
                Higher values track slower, smoother utility signals.
        """
        self._hidden_sizes = _require_hidden_sizes(hidden_sizes)
        step_size = validated_float32_scalar("step_size", step_size, positive=True)
        sparsity = _validated_nonnegative_float32_scalar(
            "sparsity", sparsity, upper=1.0
        )
        leaky_relu_slope = _validated_nonnegative_float32_scalar(
            "leaky_relu_slope", leaky_relu_slope
        )
        gamma = _validated_nonnegative_float32_scalar("gamma", gamma, upper=1.0)
        lamda = _validated_nonnegative_float32_scalar("lamda", lamda, upper=1.0)
        if gamma != 0.0 and lamda != 0.0:
            _validated_nonnegative_float32_scalar(
                "gamma * lamda",
                gamma * lamda,
                upper=1.0,
            )
        neuron_utility_decay = _validated_nonnegative_float32_scalar(
            "neuron_utility_decay",
            neuron_utility_decay,
            upper=1.0,
            upper_inclusive=False,
        )
        use_layer_norm = _require_exact_bool("use_layer_norm", use_layer_norm)
        track_neuron_utility = _require_exact_bool(
            "track_neuron_utility", track_neuron_utility
        )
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
        self._track_neuron_utility = track_neuron_utility
        self._neuron_utility_decay = neuron_utility_decay

    @property
    def normalizer(
        self,
    ) -> Normalizer[EMANormalizerState] | Normalizer[WelfordNormalizerState] | None:
        """The feature normalizer, or None if normalization is disabled."""
        return self._normalizer

    @staticmethod
    def dormant_neuron_fraction(
        state: MLPLearnerState, threshold: float = 0.01
    ) -> float:
        """Fraction of hidden neurons whose utility EMA is below *threshold*.

        Args:
            state: Current MLP learner state (must have neuron_utility tracked).
            threshold: Neurons with utility below this are counted as dormant.

        Returns:
            Scalar fraction in [0, 1].  Returns 0.0 when neuron_utility is None.
        """
        if state.neuron_utility is None:
            return 0.0
        total = 0
        dormant = 0
        for u in state.neuron_utility:
            total += u.shape[0]
            dormant += int(jnp.sum(u < threshold).item())
        return dormant / total if total > 0 else 0.0

    def reset_dormant_neurons(
        self,
        state: MLPLearnerState,
        key: Array,
        threshold: float = 0.01,
    ) -> MLPLearnerState:
        """Re-initialise weights for dormant hidden neurons.

        For each hidden layer, neurons whose utility EMA is below *threshold*
        receive fresh sparse-initialised incoming weights, zero eligibility
        traces, and optimizer state slices re-initialised from the optimizer's
        ``init_for_shape`` values (shared scalar leaves such as meta step-sizes
        are left untouched).  Out-going weights from dormant neurons to
        downstream layers are also zeroed so the reset does not inject a
        sudden large signal.

        This is a Python-level operation (not JIT-compiled) because the
        dormancy mask changes structure per call.  Call periodically, e.g.
        every N environment steps.

        Args:
            state: Current MLP learner state.
            key: JAX random key for re-initialisation.
            threshold: Utility below which a neuron is considered dormant.

        Returns:
            Updated state with dormant neurons re-initialised.
        """
        if state.neuron_utility is None:
            return state

        new_weights = list(state.params.weights)
        new_biases = list(state.params.biases)
        new_traces = list(state.traces)
        new_opt_states = list(state.optimizer_states)
        new_utility = list(state.neuron_utility)

        n_hidden = len(self._hidden_sizes)
        dormant_masks: list[Array | None] = [None] * n_hidden
        for layer_i in range(n_hidden):
            utility = state.neuron_utility[layer_i]
            dormant_mask = (~jnp.isfinite(utility)) | (utility < threshold)
            if not jnp.any(dormant_mask):
                continue
            dormant_masks[layer_i] = dormant_mask
            h_out, h_in = new_weights[layer_i].shape
            key, subkey = jax.random.split(key)
            fresh_w = sparse_init(subkey, (h_out, h_in), sparsity=self._sparsity)
            new_w = jnp.where(dormant_mask[:, None], fresh_w, new_weights[layer_i])
            zero_b = jnp.zeros_like(new_biases[layer_i])
            new_b = jnp.where(dormant_mask, zero_b, new_biases[layer_i])
            new_weights[layer_i] = new_w
            new_biases[layer_i] = new_b
            # Zero traces for incoming weights/biases of reset neurons
            new_traces[2 * layer_i] = jnp.where(dormant_mask[:, None], 0.0, new_traces[2 * layer_i])
            new_traces[2 * layer_i + 1] = jnp.where(dormant_mask, 0.0, new_traces[2 * layer_i + 1])
            # Re-initialise optimizer state slices for reset neurons from the
            # optimizer's own init_for_shape values, not zeros: IDBD stores
            # *log* step-sizes (zero would mean exp(0)=1.0) and Autostep
            # step-sizes adapt multiplicatively (zero would stick at zero).
            # Scalar leaves (shared values like meta_step_size) stay untouched.
            fresh_w_opt = self._optimizer.init_for_shape((h_out, h_in))
            fresh_b_opt = self._optimizer.init_for_shape((h_out,))

            def _reset_by_mask(x: Array, fresh: Array, m: Array = dormant_mask) -> Array:
                if x.ndim == 0:
                    return x
                sel = m[:, None] if x.ndim == 2 else m
                return jnp.where(sel, fresh, x)

            new_opt_states[2 * layer_i] = jax.tree_util.tree_map(
                _reset_by_mask, new_opt_states[2 * layer_i], fresh_w_opt
            )
            new_opt_states[2 * layer_i + 1] = jax.tree_util.tree_map(
                _reset_by_mask, new_opt_states[2 * layer_i + 1], fresh_b_opt
            )
            # Reset utility for reset neurons
            new_utility[layer_i] = jnp.where(dormant_mask, 0.0, new_utility[layer_i])

        for layer_i, dormant_mask_opt in enumerate(dormant_masks):
            if dormant_mask_opt is None or layer_i + 1 >= len(new_weights):
                continue
            dormant_mask = dormant_mask_opt
            out_w = new_weights[layer_i + 1]  # shape (h_{i+1}, h_i)
            new_weights[layer_i + 1] = jnp.where(dormant_mask[None, :], 0.0, out_w)
            new_traces[2 * (layer_i + 1)] = jnp.where(
                dormant_mask[None, :], 0.0, new_traces[2 * (layer_i + 1)]
            )
            is_output_layer = layer_i + 1 == len(new_weights) - 1
            out_optimizer = (
                self._head_optimizer
                if is_output_layer and self._head_optimizer is not None
                else self._optimizer
            )
            fresh_out_opt = out_optimizer.init_for_shape(out_w.shape)

            def _reset_out_col(
                x: Array, fresh: Array, m: Array = dormant_mask
            ) -> Array:
                if x.ndim != 2:
                    return x
                return jnp.where(m[None, :], fresh, x)

            new_opt_states[2 * (layer_i + 1)] = jax.tree_util.tree_map(
                _reset_out_col, new_opt_states[2 * (layer_i + 1)], fresh_out_opt
            )

        return state.replace(  # type: ignore[attr-defined, no-any-return]
            params=MLPParams(weights=tuple(new_weights), biases=tuple(new_biases)),
            traces=tuple(new_traces),
            optimizer_states=tuple(new_opt_states),
            neuron_utility=tuple(new_utility),
        )

    def to_config(self) -> dict[str, Any]:
        """Serialize learner configuration to dict.

        Returns:
            Dict with all constructor arguments needed to recreate
            the learner via ``from_config()``.
        """
        config: dict[str, Any] = {
            "type": "MLPLearner",
            "hidden_sizes": list(self._hidden_sizes),
            "optimizer": self._optimizer.to_config(),
            "bounder": self._bounder.to_config() if self._bounder is not None else None,
            "normalizer": self._normalizer.to_config() if self._normalizer is not None else None,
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
            "track_neuron_utility": self._track_neuron_utility,
            "neuron_utility_decay": self._neuron_utility_decay,
        }
        return config

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "MLPLearner":
        """Reconstruct learner from a config dict.

        Args:
            config: Dict as produced by ``to_config()``

        Returns:
            Reconstructed MLPLearner instance
        """
        from alberta_framework.core.normalizers import normalizer_from_config
        from alberta_framework.core.optimizers import (
            bounder_from_config,
            optimizer_from_config,
        )

        if type(config) is not dict:
            raise ValueError("MLPLearner config must be a plain dict")
        if not all(type(key) is str for key in config) or set(config) != _MLP_CONFIG_FIELDS:
            raise ValueError("MLPLearner config fields do not match the schema")
        if type(config["type"]) is not str or config["type"] != "MLPLearner":
            raise ValueError("unexpected MLPLearner config type")
        if type(config["hidden_sizes"]) is not list:
            raise ValueError("hidden_sizes must be a list")
        config = config.copy()
        config.pop("type")

        optimizer = optimizer_from_config(config.pop("optimizer"))
        bounder_cfg = config.pop("bounder", None)
        bounder = bounder_from_config(bounder_cfg) if bounder_cfg is not None else None
        normalizer_cfg = config.pop("normalizer", None)
        normalizer = normalizer_from_config(normalizer_cfg) if normalizer_cfg is not None else None
        head_opt_cfg = config.pop("head_optimizer", None)
        head_optimizer = optimizer_from_config(head_opt_cfg) if head_opt_cfg is not None else None

        return cls(
            hidden_sizes=tuple(config.pop("hidden_sizes")),
            optimizer=optimizer,
            bounder=bounder,
            normalizer=normalizer,
            head_optimizer=head_optimizer,
            **config,
        )

    def init(self, feature_dim: int, key: Array) -> MLPLearnerState:
        """Initialize MLP learner state with sparse weights.

        Args:
            feature_dim: Dimension of the input feature vector
            key: JAX random key for weight initialization

        Returns:
            Initial MLP learner state with sparse weights and zero biases
        """
        feature_dim = _require_int32("feature_dim", feature_dim, minimum=1)
        layer_sizes = [feature_dim, *self._hidden_sizes, 1]
        parameter_count = sum(
            fan_out * (fan_in + 1)
            for fan_in, fan_out in zip(layer_sizes, layer_sizes[1:])
        )
        utility_count = sum(self._hidden_sizes) if self._track_neuron_utility else 0
        hidden_weight_count = (
            sum(
                fan_out * fan_in
                for fan_in, fan_out in zip(
                    layer_sizes[:-2], layer_sizes[1:-1], strict=True
                )
            )
            if self._track_neuron_utility
            else 0
        )
        # Parameters, traces, optimizer working/state copies, optional utility,
        # and the scaled-gradient plus row temporaries for safe utility norms.
        _preflight_float32_resources(
            "MLP learner state, initialization, and update work",
            8 * parameter_count
            + utility_count
            + hidden_weight_count
            + 3 * utility_count
            + 3,
        )

        # Build layer sizes: [feature_dim, hidden1, hidden2, ..., 1]

        weights_list = []
        biases_list = []
        traces_list = []
        opt_states_list = []

        n_total_layers = len(layer_sizes) - 1
        for i in range(n_total_layers):
            fan_out = layer_sizes[i + 1]
            fan_in = layer_sizes[i]
            key, subkey = jax.random.split(key)
            w = sparse_init(subkey, (fan_out, fan_in), sparsity=self._sparsity)
            b = jnp.zeros(fan_out, dtype=jnp.float32)
            weights_list.append(w)
            biases_list.append(b)
            # Traces for weights and biases (interleaved: w0, b0, w1, b1, ...)
            traces_list.append(jnp.zeros_like(w))
            traces_list.append(jnp.zeros_like(b))
            # Optimizer states: use head_optimizer for the output layer if set
            is_output = i == n_total_layers - 1
            opt = (
                self._head_optimizer
                if (self._head_optimizer is not None and is_output)
                else self._optimizer
            )
            opt_states_list.append(opt.init_for_shape(w.shape))
            opt_states_list.append(opt.init_for_shape(b.shape))

        params = MLPParams(
            weights=tuple(weights_list),
            biases=tuple(biases_list),
        )

        normalizer_state = None
        if self._normalizer is not None:
            normalizer_state = self._normalizer.init(feature_dim)

        neuron_utility: tuple[Array, ...] | None = None
        if self._track_neuron_utility:
            neuron_utility = tuple(
                jnp.zeros(layer_sizes[i + 1], dtype=jnp.float32)
                for i in range(len(layer_sizes) - 2)  # hidden layers only
            )

        return MLPLearnerState(
            params=params,
            optimizer_states=tuple(opt_states_list),
            traces=tuple(traces_list),
            normalizer_state=normalizer_state,
            neuron_utility=neuron_utility,
            step_count=jnp.array(0, dtype=jnp.int32),
            birth_timestamp=time.time(),
            uptime_s=0.0,
        )

    @staticmethod
    def _forward(
        weights: tuple[Array, ...],
        biases: tuple[Array, ...],
        observation: Array,
        leaky_relu_slope: float,
        use_layer_norm: bool = True,
    ) -> Array:
        """Pure forward pass for use with jax.grad.

        Args:
            weights: Tuple of weight matrices
            biases: Tuple of bias vectors
            observation: Input feature vector
            leaky_relu_slope: Negative slope for LeakyReLU
            use_layer_norm: Whether to apply parameterless layer normalization

        Returns:
            Scalar prediction
        """
        x = observation
        num_layers = len(weights)
        for i in range(num_layers - 1):
            x = weights[i] @ x + biases[i]
            if use_layer_norm:
                # Parameterless layer normalization
                mean = jnp.mean(x)
                var = jnp.var(x)
                x = (x - mean) / jnp.sqrt(var + 1e-5)
            # LeakyReLU
            x = jnp.where(x >= 0, x, leaky_relu_slope * x)
        # Output layer (no activation)
        x = weights[-1] @ x + biases[-1]
        return jnp.squeeze(x)

    @functools.partial(jax.jit, static_argnums=(0,))
    def predict(self, state: MLPLearnerState, observation: Observation) -> Prediction:
        """Compute prediction for an observation.

        JIT-compiled automatically. First call triggers tracing; subsequent
        calls with the same learner instance use the cached compilation.

        When a normalizer is configured the observation is normalized with the
        statistics held in ``state`` first, matching the input ``update``
        trains the network on.

        Args:
            state: Current MLP learner state
            observation: Raw input feature vector

        Returns:
            Scalar prediction
        """
        _require_prediction_observation(observation, state.params.weights[0].shape[1])
        obs = observation
        if self._normalizer is not None and state.normalizer_state is not None:
            obs = self._normalizer.normalize_only(state.normalizer_state, observation)
        y = self._forward(
            state.params.weights,
            state.params.biases,
            obs,
            self._leaky_relu_slope,
            self._use_layer_norm,
        )
        return jnp.atleast_1d(y)

    @functools.partial(jax.jit, static_argnums=(0,))
    def update(
        self,
        state: MLPLearnerState,
        observation: Observation,
        target: Target,
    ) -> MLPUpdateResult:
        """Update MLP given observation and target.

        JIT-compiled automatically. Performs one step of the learning
        algorithm:

        1. Optionally normalize observation
        2. Compute prediction and error
        3. Compute gradients via jax.grad on the forward pass
        4. Update eligibility traces
        5. Per-layer optimizer step from traces
        6. Optionally bound steps
        7. Apply bounded weight updates

        Args:
            state: Current MLP learner state
            observation: Input feature vector
            target: Desired output

        Returns:
            MLPUpdateResult with new state, prediction, error, and metrics
        """
        target_scalar = jnp.squeeze(target)

        obs = observation
        clock_has_capacity = _learner_clock_has_capacity(state.step_count)
        new_normalizer_state = state.normalizer_state
        normalizer_update_applied = jnp.asarray(True, dtype=jnp.bool_)
        if self._normalizer is not None and state.normalizer_state is not None:
            normalizer_result = self._normalizer.normalize_with_diagnostics(
                state.normalizer_state, observation
            )
            obs = normalizer_result.normalized
            new_normalizer_state = normalizer_result.state
            normalizer_update_applied = normalizer_result.update_applied

        # Forward pass for prediction
        prediction_val = self._forward(
            state.params.weights,
            state.params.biases,
            obs,
            self._leaky_relu_slope,
            self._use_layer_norm,
        )
        prediction = jnp.atleast_1d(prediction_val)
        error = target_scalar - prediction_val

        # Compute gradients w.r.t. prediction
        slope = self._leaky_relu_slope
        ln = self._use_layer_norm

        def pred_fn(weights: tuple[Array, ...], biases: tuple[Array, ...]) -> Array:
            return self._forward(weights, biases, obs, slope, ln)

        weight_grads, bias_grads = jax.grad(pred_fn, argnums=(0, 1))(
            state.params.weights, state.params.biases
        )

        # Update eligibility traces: z = gamma * lamda * z + grad
        gamma_lamda = jnp.array(self._gamma * self._lamda, dtype=jnp.float32)
        n_layers = len(state.params.weights)

        new_traces = []
        for i in range(n_layers):
            # Weight trace (index 2*i). Skip 0 * inf before adding the gradient.
            new_wt = (
                jnp.where(
                    gamma_lamda == 0.0,
                    jnp.zeros_like(state.traces[2 * i]),
                    gamma_lamda * state.traces[2 * i],
                )
                + weight_grads[i]
            )
            new_traces.append(new_wt)
            new_bt = (
                jnp.where(
                    gamma_lamda == 0.0,
                    jnp.zeros_like(state.traces[2 * i + 1]),
                    gamma_lamda * state.traces[2 * i + 1],
                )
                + bias_grads[i]
            )
            new_traces.append(new_bt)

        # Per-parameter optimizer step from traces
        # Output layer uses head_optimizer if set (last 2 entries: weight + bias)
        n_trace_entries = len(new_traces)
        all_params = []
        for i in range(n_layers):
            all_params.append(state.params.weights[i])
            all_params.append(state.params.biases[i])
        direct_steps = self._optimizer.gradient_update_returns_delta() or (
            self._head_optimizer is not None
            and self._head_optimizer.gradient_update_returns_delta()
        )
        step_error = jnp.ones_like(error) if direct_steps else error
        all_steps = []
        new_opt_states = []
        optimizer_updates_applied = []
        for j in range(n_trace_entries):
            is_output = self._head_optimizer is not None and j >= n_trace_entries - 2
            opt = self._head_optimizer if is_output else self._optimizer
            step, new_opt, optimizer_update_applied = (
                _update_from_gradient_with_diagnostics(
                    opt,
                    state.optimizer_states[j],
                    new_traces[j],
                    error=error,
                    param=all_params[j],
                )
            )
            if direct_steps and not opt.gradient_update_returns_delta():
                step = error * step
            all_steps.append(step)
            new_opt_states.append(new_opt)
            optimizer_updates_applied.append(optimizer_update_applied)

        # Bounding (optional)
        bounding_metric = jnp.array(1.0, dtype=jnp.float32)
        if self._bounder is not None:
            bounded_steps, bounding_metric = self._bounder.bound(
                tuple(all_steps), step_error, tuple(all_params)
            )
            all_steps = list(bounded_steps)

        new_weights = []
        new_biases = []
        for i in range(n_layers):
            new_w = state.params.weights[i] + step_error * all_steps[2 * i]
            new_weights.append(new_w)
            new_b = state.params.biases[i] + step_error * all_steps[2 * i + 1]
            new_biases.append(new_b)

        new_params = MLPParams(
            weights=tuple(new_weights), biases=tuple(new_biases)
        )

        # Per-hidden-unit gradient utility: EMA of row-wise L2 norm of weight gradients
        new_neuron_utility: tuple[Array, ...] | None = state.neuron_utility
        if state.neuron_utility is not None:
            decay = jnp.array(self._neuron_utility_decay, dtype=jnp.float32)
            new_neuron_utility = tuple(
                jnp.where(
                    decay == 0.0,
                    jnp.zeros_like(state.neuron_utility[i]),
                    decay * state.neuron_utility[i],
                )
                + (1.0 - decay)
                * _reduction_safe_row_l2_norm(weight_grads[i])
                for i in range(len(self._hidden_sizes))
            )

        proposed_state = MLPLearnerState(
            params=new_params,
            optimizer_states=tuple(new_opt_states),
            traces=tuple(new_traces),
            normalizer_state=new_normalizer_state,
            neuron_utility=new_neuron_utility,
            step_count=_saturating_int32_counter_increment(state.step_count),
            birth_timestamp=state.birth_timestamp,
            uptime_s=state.uptime_s,
        )
        previous_checked = state
        if self._gamma * self._lamda == 0.0:
            previous_checked = state.replace(  # type: ignore[attr-defined]
                traces=tuple(jnp.zeros_like(trace) for trace in state.traces),
            )
        if (
            state.neuron_utility is not None
            and self._neuron_utility_decay == 0.0
        ):
            previous_checked = previous_checked.replace(  # type: ignore[attr-defined]
                neuron_utility=tuple(
                    jnp.zeros_like(utility) for utility in state.neuron_utility
                ),
            )
        inputs_valid = jnp.all(jnp.isfinite(observation)) & jnp.isfinite(target_scalar)
        update_applied = (
            clock_has_capacity
            & inputs_valid
            & floating_tree_is_finite(previous_checked)
            & floating_tree_is_finite(proposed_state)
            & normalizer_update_applied
            & jnp.all(jnp.stack(optimizer_updates_applied))
            & jnp.isfinite(prediction_val)
            & jnp.isfinite(error)
            & jnp.isfinite(bounding_metric)
        )
        new_state = jax.lax.cond(update_applied, lambda: proposed_state, lambda: state)

        squared_error = error**2

        if self._normalizer is not None and new_normalizer_state is not None:
            normalizer_mean_var = jnp.mean(new_normalizer_state.var)
            # Recover reduction overflow only when each variance is finite.
            normalizer_mean_var = jnp.where(
                jnp.isinf(normalizer_mean_var) & jnp.all(jnp.isfinite(new_normalizer_state.var)),
                jnp.sum(new_normalizer_state.var / new_normalizer_state.var.size),
                normalizer_mean_var,
            )
            metrics = jnp.array(
                [squared_error, error, bounding_metric, normalizer_mean_var],
                dtype=jnp.float32,
            )
        else:
            metrics = jnp.array(
                [squared_error, error, bounding_metric], dtype=jnp.float32
            )

        return MLPUpdateResult(
            state=new_state,
            prediction=jnp.where(update_applied, prediction, jnp.zeros_like(prediction)),
            error=jnp.where(
                update_applied,
                jnp.atleast_1d(error),
                jnp.zeros_like(jnp.atleast_1d(error)),
            ),
            metrics=jnp.where(update_applied, metrics, jnp.zeros_like(metrics)),
            update_applied=update_applied,
        )


def run_mlp_learning_loop[StreamStateT](
    learner: MLPLearner,
    stream: ScanStream[StreamStateT],
    num_steps: int,
    key: Array,
    learner_state: MLPLearnerState | None = None,
    normalizer_tracking: NormalizerTrackingConfig | None = None,
) -> (
    tuple[MLPLearnerState, Array]
    | tuple[MLPLearnerState, Array, NormalizerHistory]
):
    """Run the MLP learning loop using jax.lax.scan.

    This is a JIT-compiled learning loop that uses scan for efficiency.

    Args:
        learner: The MLP learner to train
        stream: Experience stream providing (observation, target) pairs
        num_steps: Number of learning steps to run
        key: JAX random key for stream and weight initialization
        learner_state: Initial state (if None, will be initialized from stream)
        normalizer_tracking: Optional config for recording per-feature normalizer
            state. When provided, returns NormalizerHistory.

    Returns:
        If no tracking:
            Tuple of (final_state, metrics_array) where metrics_array has shape
            (num_steps, 3) or (num_steps, 4)
        If normalizer_tracking:
            Tuple of (final_state, metrics_array, normalizer_history)

    Raises:
        ValueError: If normalizer_tracking.interval is invalid or ``num_steps``
            exceeds the documented protocol ceiling (``10_000``)
    """
    num_steps = _require_learning_loop_steps("num_steps", num_steps)
    _preflight_float32_resources("MLP learning loop scan result", num_steps * 4)
    # Validate tracking config
    if normalizer_tracking is not None:
        if learner.normalizer is None:
            raise ValueError("normalizer_tracking requires a learner with a normalizer")
        if normalizer_tracking.interval < 1:
            raise ValueError(
                f"normalizer_tracking.interval must be >= 1, got {normalizer_tracking.interval}"
            )
        if normalizer_tracking.interval > num_steps:
            raise ValueError(
                f"normalizer_tracking.interval ({normalizer_tracking.interval}) "
                f"must be <= num_steps ({num_steps})"
            )

    # Split key for initialization
    stream_key, init_key = jax.random.split(key)

    # Initialize states
    if learner_state is None:
        learner_state = learner.init(stream.feature_dim, init_key)
    stream_state = stream.init(stream_key)

    feature_dim = stream.feature_dim

    if normalizer_tracking is None:
        # Simple case without tracking
        def step_fn(
            carry: tuple[MLPLearnerState, StreamStateT], idx: Array
        ) -> tuple[tuple[MLPLearnerState, StreamStateT], Array]:
            l_state, s_state = carry
            timestep, new_s_state = stream.step(s_state, idx)
            result = learner.update(l_state, timestep.observation, timestep.target)
            return (result.state, new_s_state), result.metrics

        t0 = time.time()
        (final_learner, _), metrics = jax.lax.scan(
            step_fn, (learner_state, stream_state), jnp.arange(num_steps)
        )
        jax.block_until_ready((final_learner, metrics))  # type: ignore[no-untyped-call]
        elapsed = time.time() - t0
        # update() is JIT-compiled, so the scan returns float32 host clocks.
        # Restore the incoming Python values and add this scan's time to the
        # original uptime; float32 cannot represent a large uptime plus a
        # short elapsed interval.
        final_learner = final_learner.replace(  # type: ignore[attr-defined]
            birth_timestamp=learner_state.birth_timestamp,
            uptime_s=learner_state.uptime_s + elapsed,
        )

        return final_learner, metrics

    # Tracking enabled
    norm_interval = normalizer_tracking.interval
    norm_num_recordings = -(-num_steps // norm_interval)

    norm_means = jnp.zeros((norm_num_recordings, feature_dim), dtype=jnp.float32)
    norm_vars = jnp.zeros((norm_num_recordings, feature_dim), dtype=jnp.float32)
    norm_rec_indices = jnp.zeros(norm_num_recordings, dtype=jnp.int32)

    def step_fn_with_tracking(
        carry: tuple[MLPLearnerState, StreamStateT, Array, Array, Array],
        idx: Array,
    ) -> tuple[
        tuple[MLPLearnerState, StreamStateT, Array, Array, Array],
        Array,
    ]:
        l_state, s_state, n_means, n_vars, n_rec = carry

        # Perform learning step
        timestep, new_s_state = stream.step(s_state, idx)
        result = learner.update(l_state, timestep.observation, timestep.target)

        # Normalizer state tracking
        should_record = (idx % norm_interval) == 0
        recording_idx = idx // norm_interval

        norm_state = result.state.normalizer_state
        new_n_means = _maybe_record(should_record, n_means, recording_idx, norm_state.mean)
        new_n_vars = _maybe_record(should_record, n_vars, recording_idx, norm_state.var)
        new_n_rec = _maybe_record(should_record, n_rec, recording_idx, idx)

        return (  # type: ignore[return-value]  # n_* are non-None when tracking is enabled
            result.state,
            new_s_state,
            new_n_means,
            new_n_vars,
            new_n_rec,
        ), result.metrics

    initial_carry = (
        learner_state,
        stream_state,
        norm_means,
        norm_vars,
        norm_rec_indices,
    )

    t0 = time.time()
    (
        (final_learner, _, final_n_means, final_n_vars, final_n_rec),
        metrics,
    ) = jax.lax.scan(step_fn_with_tracking, initial_carry, jnp.arange(num_steps))
    jax.block_until_ready((final_learner, metrics))  # type: ignore[no-untyped-call]
    elapsed = time.time() - t0
    # Same host-clock restore as the untracked MLP loop above.
    final_learner = final_learner.replace(  # type: ignore[attr-defined]
        birth_timestamp=learner_state.birth_timestamp,
        uptime_s=learner_state.uptime_s + elapsed,
    )

    norm_history = NormalizerHistory(
        means=final_n_means,
        variances=final_n_vars,
        recording_indices=final_n_rec,
    )

    return final_learner, metrics, norm_history


def run_mlp_learning_loop_batched[StreamStateT](
    learner: MLPLearner,
    stream: ScanStream[StreamStateT],
    num_steps: int,
    keys: Array,
    learner_state: MLPLearnerState | None = None,
    normalizer_tracking: NormalizerTrackingConfig | None = None,
) -> BatchedMLPResult:
    """Run MLP learning loop across multiple seeds in parallel using jax.vmap.

    All seeds share one compiled program, so multi-seed MLP experiments
    parallelize on accelerators instead of running sequentially.

    Args:
        learner: The MLP learner to train
        stream: Experience stream providing (observation, target) pairs
        num_steps: Number of learning steps to run per seed
        keys: Typed Threefry JAX random keys with shape (num_seeds,)
        learner_state: Initial state (if None, will be initialized from stream).
            The same initial state is used for all seeds.
        normalizer_tracking: Optional config for recording normalizer state.
            When provided, history arrays have shape (num_seeds, num_recordings, ...)

    Returns:
        BatchedMLPResult containing:
            - states: Batched final states with shape (num_seeds, ...) for each array
            - metrics: Array of shape (num_seeds, num_steps, num_cols)
            - normalizer_history: Batched history or None if tracking disabled

    Examples:
    ```python
    import jax.random as jr
    from alberta_framework import MLPLearner, RandomWalkStream
    from alberta_framework import run_mlp_learning_loop_batched

    stream = RandomWalkStream(feature_dim=10)
    learner = MLPLearner(hidden_sizes=(128, 128))

    # Run 30 seeds in parallel
    keys = jr.split(jr.key(42), 30)
    result = run_mlp_learning_loop_batched(learner, stream, num_steps=10000, keys=keys)

    # result.metrics has shape (30, 10000, 3)
    mean_error = result.metrics[:, :, 0].mean(axis=0)  # Average over seeds
    ```
    """
    num_steps = _require_learning_loop_steps("num_steps", num_steps)
    num_seeds = _require_learning_loop_keys(keys)
    _require_learning_loop_seed_steps(num_steps, num_seeds)

    def single_seed_run(
        key: Array,
    ) -> tuple[MLPLearnerState, Array, NormalizerHistory | None]:
        result = run_mlp_learning_loop(
            learner, stream, num_steps, key, learner_state, normalizer_tracking
        )

        if normalizer_tracking is not None:
            state, metrics, norm_history = cast(
                tuple[MLPLearnerState, Array, NormalizerHistory], result
            )
            return state, metrics, norm_history
        else:
            state, metrics = cast(tuple[MLPLearnerState, Array], result)
            return state, metrics, None

    t0 = time.time()
    batched_states, batched_metrics, batched_norm_history = jax.vmap(single_seed_run)(keys)
    jax.block_until_ready(  # type: ignore[no-untyped-call]
        (batched_states, batched_metrics, batched_norm_history)
    )
    elapsed = time.time() - t0
    batched_states = batched_states.replace(  # type: ignore[attr-defined]
        birth_timestamp=np.full(
            num_seeds,
            learner_state.birth_timestamp if learner_state is not None else t0,
            dtype=np.float64,
        ),
        uptime_s=np.full(
            num_seeds,
            (learner_state.uptime_s if learner_state is not None else 0.0) + elapsed,
            dtype=np.float64,
        ),
    )

    if normalizer_tracking is not None and batched_norm_history is not None:
        batched_normalizer_history = NormalizerHistory(
            means=batched_norm_history.means,
            variances=batched_norm_history.variances,
            recording_indices=batched_norm_history.recording_indices,
        )
    else:
        batched_normalizer_history = None

    return BatchedMLPResult(
        states=batched_states,
        metrics=batched_metrics,
        normalizer_history=batched_normalizer_history,
    )


# =============================================================================
# TD Learning (for Step 3+ of Alberta Plan)
# =============================================================================


@chex.dataclass(frozen=True)
class TDUpdateResult:
    """Result of a TD learner update step.

    Attributes:
        state: Updated TD learner state
        prediction: Value prediction V(s) before update
        td_error: TD error delta = R + gamma*V(s') - V(s)
        metrics: Array of metrics [squared_td_error, td_error, mean_step_size, ...]
    """

    state: TDLearnerState
    prediction: Prediction
    td_error: Float[Array, ""]
    metrics: Float[Array, " 4"]
    update_applied: Bool[Array, ""]


class TDLinearLearner:
    """Linear function approximator for TD learning.

    Computes value predictions as: ``V(s) = w @ phi(s) + b``

    The learner maintains weights, bias, and eligibility traces, delegating
    the adaptation of learning rates to the TD optimizer (e.g., TDIDBD).

    This follows the Alberta Plan philosophy of temporal uniformity:
    every component updates at every time step.

    Reference: Kearney et al. 2019, "Learning Feature Relevance Through Step Size
    Adaptation in Temporal-Difference Learning"

    Attributes:
        optimizer: The TD optimizer to use for weight updates
    """

    def __init__(self, optimizer: AnyTDOptimizer | None = None):
        """Initialize the TD linear learner.

        Args:
            optimizer: TD optimizer for weight updates. Defaults to TDIDBD()
        """
        self._optimizer: AnyTDOptimizer = (
            optimizer if optimizer is not None else TDIDBD()
        )

    def init(self, feature_dim: int) -> TDLearnerState:
        """Initialize TD learner state.

        Args:
            feature_dim: Dimension of the input feature vector

        Returns:
            Initial TD learner state with zero weights and bias
        """
        feature_dim = _require_int32("feature_dim", feature_dim, minimum=1)
        _preflight_float32_resources("TD learner state", feature_dim + 2)
        optimizer_state = self._optimizer.init(feature_dim)

        return TDLearnerState(
            weights=jnp.zeros(feature_dim, dtype=jnp.float32),
            bias=jnp.array(0.0, dtype=jnp.float32),
            optimizer_state=optimizer_state,
            step_count=jnp.array(0, dtype=jnp.int32),
            birth_timestamp=time.time(),
            uptime_s=0.0,
        )

    def predict(self, state: TDLearnerState, observation: Observation) -> Prediction:
        """Compute value prediction for an observation.

        Args:
            state: Current TD learner state
            observation: Input feature vector phi(s)

        Returns:
            Scalar value prediction ``V(s) = w @ phi(s) + b``
        """
        _require_prediction_observation(observation, state.weights.size)
        return jnp.atleast_1d(_finite_cancelling_dot(state.weights, observation, state.bias))

    def update(
        self,
        state: TDLearnerState,
        observation: Observation,
        reward: Array,
        next_observation: Observation,
        gamma: Array,
    ) -> TDUpdateResult:
        """Update learner given a TD transition.

        Performs one step of TD learning:
        1. Compute V(s) and V(s')
        2. Compute TD error delta = R + gamma*V(s') - V(s)
        3. Get weight updates from TD optimizer
        4. Apply updates to weights and bias

        Args:
            state: Current TD learner state
            observation: Current observation phi(s)
            reward: Reward R received
            next_observation: Next observation phi(s')
            gamma: Discount factor gamma (0 at terminal states)

        Returns:
            TDUpdateResult with new state, prediction, TD error, and metrics
        """
        clock_has_capacity = _learner_clock_has_capacity(state.step_count)
        prediction = self.predict(state, observation)
        next_prediction = self.predict(state, next_observation)

        gamma_scalar = jnp.squeeze(gamma)
        next_value = jnp.squeeze(next_prediction)
        td_error = (
            jnp.squeeze(reward)
            + _skip_zero_scale(gamma_scalar, next_value)
            - jnp.squeeze(prediction)
        )

        opt_update = self._optimizer.update(
            state.optimizer_state,
            td_error,
            observation,
            next_observation,
            gamma,
        )

        new_weights = state.weights + opt_update.weight_delta
        new_bias = state.bias + opt_update.bias_delta

        candidate_state = TDLearnerState(
            weights=new_weights,
            bias=new_bias,
            optimizer_state=opt_update.new_state,
            step_count=_saturating_int32_counter_increment(state.step_count),
            birth_timestamp=state.birth_timestamp,
            uptime_s=state.uptime_s,
        )

        # Pack metrics as array for scan compatibility
        squared_td_error = td_error**2
        mean_step_size = opt_update.metrics.get("mean_step_size", 0.0)
        mean_elig_trace = opt_update.metrics.get("mean_eligibility_trace", 0.0)
        metrics = jnp.array(
            [squared_td_error, td_error, mean_step_size, mean_elig_trace],
            dtype=jnp.float32,
        )

        inputs_valid = (
            jnp.all(jnp.isfinite(observation))
            & jnp.all(jnp.isfinite(reward))
            & (jnp.all(jnp.isfinite(next_observation)) | (gamma_scalar == 0.0))
            & jnp.all(jnp.isfinite(gamma))
        )
        update_applied = (
            clock_has_capacity
            & floating_tree_is_finite(state)
            & inputs_valid
            & opt_update.update_applied
            & floating_tree_is_finite(candidate_state)
            & jnp.all(jnp.isfinite(prediction))
            & jnp.isfinite(td_error)
            & jnp.all(jnp.isfinite(metrics))
        )
        new_state = select_transaction(
            update_applied, candidate_state, state
        ).replace(  # type: ignore[attr-defined]
            birth_timestamp=state.birth_timestamp,
            uptime_s=state.uptime_s,
        )

        return TDUpdateResult(
            state=new_state,
            prediction=neutralize_array(update_applied, prediction),
            td_error=neutralize_array(update_applied, jnp.atleast_1d(td_error)),
            metrics=neutralize_array(update_applied, metrics),
            update_applied=update_applied,
        )


@chex.dataclass(frozen=True)
class TrueOnlineTDState:
    """State for True Online TD(lambda) with Dutch traces.

    ``previous_gamma`` is the discount from the prior update call, carried so
    the Dutch trace decays by ``gamma_t`` (the discount of the transition into
    ``S_t``) while the TD error bootstraps with ``gamma_{t+1}`` (Sutton & Barto
    2nd ed., eqs. 12.23/12.25). It is seeded to 1.0, which is inert against the
    zero initial traces.
    """

    weights: Float[Array, " feature_dim"]
    bias: Float[Array, ""]
    eligibility_traces: Float[Array, " feature_dim"]
    bias_eligibility_trace: Float[Array, ""]
    v_old: Float[Array, ""]
    previous_gamma: Float[Array, ""]
    step_count: Array = None  # type: ignore[assignment]
    birth_timestamp: float = 0.0
    uptime_s: float = 0.0


@chex.dataclass(frozen=True)
class TrueOnlineTDUpdateResult:
    """Result of one True Online TD(lambda) update.

    ``metrics`` columns: squared TD error, TD error, mean absolute
    eligibility trace, and the stored ``v_old`` bootstrap value.
    """

    state: TrueOnlineTDState
    prediction: Prediction
    next_prediction: Prediction
    td_error: Float[Array, ""]
    metrics: Float[Array, " 4"]
    update_applied: Bool[Array, ""]


class TrueOnlineTDLearner:
    """Linear True Online TD(lambda) learner with Dutch traces.

    Implements the true-online update for a linear value function with an
    explicit bias feature. The ``gamma`` passed to :meth:`update` is
    ``gamma_{t+1}`` and enters only the TD-error bootstrap; the Dutch trace
    decays by the prior call's discount carried in ``state.previous_gamma``,
    so the update that carries a terminal reward still credits the traces
    accumulated within the episode. At terminal transitions (``gamma == 0``),
    the stored traces and ``v_old`` are reset to zero so repeated one-step
    supervised transitions reduce exactly to LMS.

    References:
        van Seijen & Sutton (2014). "True Online TD(lambda)." ICML.
        van Seijen et al. (2016). "True Online Temporal-Difference
            Learning." JMLR.
    """

    def __init__(self, step_size: float = 0.05, trace_decay: float = 0.9):
        """Initialize the learner."""
        self._step_size = validated_float32_scalar("step_size", step_size, positive=True)
        self._trace_decay = validated_float32_scalar(
            "trace_decay", trace_decay, lower=0.0, upper=1.0
        )

    def init(self, feature_dim: int) -> TrueOnlineTDState:
        """Initialize learner state."""
        feature_dim = _require_int32("feature_dim", feature_dim, minimum=1)
        _preflight_float32_resources("true-online TD state", 2 * feature_dim + 6)
        return TrueOnlineTDState(
            weights=jnp.zeros(feature_dim, dtype=jnp.float32),
            bias=jnp.array(0.0, dtype=jnp.float32),
            eligibility_traces=jnp.zeros(feature_dim, dtype=jnp.float32),
            bias_eligibility_trace=jnp.array(0.0, dtype=jnp.float32),
            v_old=jnp.array(0.0, dtype=jnp.float32),
            previous_gamma=jnp.array(1.0, dtype=jnp.float32),
            step_count=jnp.array(0, dtype=jnp.int32),
            birth_timestamp=time.time(),
            uptime_s=0.0,
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def predict(self, state: TrueOnlineTDState, observation: Observation) -> Prediction:
        """Compute scalar value prediction."""
        _require_prediction_observation(observation, state.weights.size)
        return jnp.atleast_1d(_finite_cancelling_dot(state.weights, observation, state.bias))

    @functools.partial(jax.jit, static_argnums=(0,))
    def update(
        self,
        state: TrueOnlineTDState,
        observation: Observation,
        reward: Array,
        next_observation: Observation,
        gamma: Array,
    ) -> TrueOnlineTDUpdateResult:
        """Apply one True Online TD(lambda) update."""
        clock_has_capacity = _learner_clock_has_capacity(state.step_count)
        alpha = jnp.asarray(self._step_size, dtype=jnp.float32)
        lamda = jnp.asarray(self._trace_decay, dtype=jnp.float32)
        gamma_scalar = jnp.squeeze(gamma).astype(jnp.float32)

        value = jnp.squeeze(self.predict(state, observation))
        next_value = jnp.squeeze(self.predict(state, next_observation))
        # Keep ordinary rounding. Recover only an overflowing partial sum
        # whose cancellation against V(s) is a finite TD error.
        reward_scalar = jnp.squeeze(reward)
        bootstrap = _skip_zero_scale(gamma_scalar, next_value)
        direct_partial = reward_scalar + bootstrap
        direct_td = direct_partial - value
        recovered_td = reward_scalar + (bootstrap - value)
        td_error = jnp.where(jnp.isfinite(direct_partial), direct_td, recovered_td)

        trace_dot = jnp.dot(state.eligibility_traces, observation)
        trace_dot = trace_dot + state.bias_eligibility_trace
        # The Dutch trace decays by the PRIOR call's discount
        # (state.previous_gamma = gamma_t, the discount into S_t); only the
        # TD-error bootstrap above uses this call's gamma_{t+1}.
        decay_scale = jnp.where(
            (state.previous_gamma == 0.0) | (lamda == 0.0),
            jnp.zeros_like(state.previous_gamma),
            state.previous_gamma * lamda,
        )
        trace_scale = 1.0 - alpha * _skip_zero_scale(decay_scale, trace_dot)
        new_traces = (
            _skip_zero_scale(decay_scale, state.eligibility_traces) + trace_scale * observation
        )
        new_bias_trace = _skip_zero_scale(decay_scale, state.bias_eligibility_trace) + trace_scale

        correction = jnp.where(
            decay_scale == 0.0,
            jnp.zeros_like(value),
            value - state.v_old,
        )
        # Direct form: alpha * (delta + correction) * e - alpha * correction * phi.
        # When delta and the correction are both huge, that sum overflows even
        # though alpha * delta * e + alpha * correction * (e - phi) is finite.
        direct_scale = alpha * (td_error + correction)
        direct_weights = (
            state.weights
            + direct_scale * new_traces
            - alpha * correction * observation
        )
        direct_bias = state.bias + direct_scale * new_bias_trace - alpha * correction
        recovered_weights = state.weights + (alpha * td_error) * new_traces + (
            alpha * correction
        ) * (new_traces - observation)
        recovered_bias = state.bias + (alpha * td_error) * new_bias_trace + (
            alpha * correction
        ) * (new_bias_trace - 1.0)
        direct_update_finite = (
            jnp.isfinite(direct_scale)
            & jnp.all(jnp.isfinite(direct_weights))
            & jnp.isfinite(direct_bias)
        )
        new_weights = jnp.where(direct_update_finite, direct_weights, recovered_weights)
        new_bias = jnp.where(direct_update_finite, direct_bias, recovered_bias)

        terminal = gamma_scalar == 0.0
        stored_traces = jnp.where(terminal, jnp.zeros_like(new_traces), new_traces)
        stored_bias_trace = jnp.where(terminal, 0.0, new_bias_trace)
        new_v_old = jnp.where(terminal, 0.0, next_value)
        proposed_state = TrueOnlineTDState(
            weights=new_weights,
            bias=new_bias,
            eligibility_traces=stored_traces,
            bias_eligibility_trace=stored_bias_trace,
            v_old=new_v_old,
            previous_gamma=gamma_scalar,
            step_count=_saturating_int32_counter_increment(state.step_count),
            birth_timestamp=state.birth_timestamp,
            uptime_s=state.uptime_s,
        )
        # Inf reward * a silent feature is 0*inf = NaN in the Dutch-trace
        # update. Hold the previous finite state.
        inputs_valid = (
            jnp.all(jnp.isfinite(observation))
            & jnp.isfinite(jnp.squeeze(reward))
            & (jnp.all(jnp.isfinite(next_observation)) | (gamma_scalar == 0.0))
            & jnp.isfinite(gamma_scalar)
            & (gamma_scalar >= 0.0)
            & (gamma_scalar <= 1.0)
        )
        proposed_finite = (
            jnp.all(jnp.isfinite(proposed_state.weights))
            & jnp.isfinite(proposed_state.bias)
            & jnp.all(jnp.isfinite(proposed_state.eligibility_traces))
            & jnp.isfinite(proposed_state.bias_eligibility_trace)
            & jnp.isfinite(proposed_state.v_old)
        )
        update_applied = (
            clock_has_capacity
            & inputs_valid
            & floating_tree_is_finite(state)
            & proposed_finite
        )
        new_state = jax.lax.cond(
            update_applied,
            lambda: proposed_state,
            lambda: state,
        )
        metrics = jnp.array(
            [
                td_error**2,
                td_error,
                jnp.mean(jnp.abs(new_state.eligibility_traces)),
                new_state.v_old,
            ],
            dtype=jnp.float32,
        )
        return TrueOnlineTDUpdateResult(
            state=new_state,
            prediction=jnp.where(
                update_applied,
                jnp.atleast_1d(value),
                jnp.zeros_like(jnp.atleast_1d(value)),
            ),
            next_prediction=jnp.where(
                update_applied,
                jnp.atleast_1d(jnp.where(jnp.isfinite(next_value), next_value, 0.0)),
                jnp.zeros_like(jnp.atleast_1d(next_value)),
            ),
            td_error=jnp.where(
                update_applied,
                jnp.atleast_1d(td_error),
                jnp.zeros_like(jnp.atleast_1d(td_error)),
            ),
            metrics=jnp.where(update_applied, metrics, jnp.zeros_like(metrics)),
            update_applied=update_applied,
        )


class TDStream(Protocol[StateT]):
    """Protocol for TD experience streams.

    TD streams produce (s, r, s', gamma) tuples for temporal-difference learning.
    """

    feature_dim: int

    def init(self, key: Array) -> StateT:
        """Initialize stream state."""
        ...

    def step(self, state: StateT, idx: Array) -> tuple[TDTimeStep, StateT]:
        """Generate next TD transition."""
        ...


def run_td_learning_loop[StreamStateT](
    learner: TDLinearLearner,
    stream: TDStream[StreamStateT],
    num_steps: int,
    key: Array,
    learner_state: TDLearnerState | None = None,
) -> tuple[TDLearnerState, Array]:
    """Run the TD learning loop using jax.lax.scan.

    This is a JIT-compiled learning loop that uses scan for efficiency.
    It returns metrics as a fixed-size array rather than a list of dicts.

    Args:
        learner: The TD learner to train
        stream: TD experience stream providing (s, r, s', gamma) tuples
        num_steps: Number of learning steps to run
        key: JAX random key for stream initialization
        learner_state: Initial state (if None, will be initialized from stream)

    Returns:
        Tuple of (final_state, metrics_array) where metrics_array has shape
        (num_steps, 4) with columns [squared_td_error, td_error, mean_step_size,
        mean_eligibility_trace]
    """
    num_steps = _require_learning_loop_steps("num_steps", num_steps)
    _preflight_float32_resources("TD learning loop scan result", num_steps * 4)
    # Initialize states
    if learner_state is None:
        learner_state = learner.init(stream.feature_dim)
    stream_state = stream.init(key)

    def step_fn(
        carry: tuple[TDLearnerState, StreamStateT], idx: Array
    ) -> tuple[tuple[TDLearnerState, StreamStateT], Array]:
        l_state, s_state = carry
        timestep, new_s_state = stream.step(s_state, idx)
        result = learner.update(
            l_state,
            timestep.observation,
            timestep.reward,
            timestep.next_observation,
            timestep.gamma,
        )
        return (result.state, new_s_state), result.metrics

    t0 = time.time()
    (final_learner, _), metrics = jax.lax.scan(
        step_fn, (learner_state, stream_state), jnp.arange(num_steps)
    )
    elapsed = time.time() - t0
    final_learner = final_learner.replace(  # type: ignore[attr-defined]
        birth_timestamp=learner_state.birth_timestamp,
        uptime_s=learner_state.uptime_s + elapsed,
    )

    return final_learner, metrics


def run_true_online_td_loop[StreamStateT](
    learner: TrueOnlineTDLearner,
    stream: TDStream[StreamStateT],
    num_steps: int,
    key: Array,
    learner_state: TrueOnlineTDState | None = None,
) -> tuple[TrueOnlineTDState, Array]:
    """Run True Online TD(lambda) over a TD stream with ``jax.lax.scan``."""
    num_steps = _require_learning_loop_steps("num_steps", num_steps)
    _preflight_float32_resources("true online TD learning loop scan result", num_steps * 4)
    if learner_state is None:
        learner_state = learner.init(stream.feature_dim)
    stream_state = stream.init(key)

    def step_fn(
        carry: tuple[TrueOnlineTDState, StreamStateT],
        idx: Array,
    ) -> tuple[tuple[TrueOnlineTDState, StreamStateT], Array]:
        l_state, s_state = carry
        timestep, new_s_state = stream.step(s_state, idx)
        result = learner.update(
            l_state,
            timestep.observation,
            timestep.reward,
            timestep.next_observation,
            timestep.gamma,
        )
        return (result.state, new_s_state), result.metrics

    t0 = time.time()
    (final_learner, _), metrics = jax.lax.scan(
        step_fn,
        (learner_state, stream_state),
        jnp.arange(num_steps),
    )
    elapsed = time.time() - t0
    # update() is JIT-compiled, so the scan returns float32 host clocks.
    # Restore the incoming Python values and add this scan's time to the
    # original uptime.
    final_learner = final_learner.replace(  # type: ignore[attr-defined]
        birth_timestamp=learner_state.birth_timestamp,
        uptime_s=learner_state.uptime_s + elapsed,
    )
    return final_learner, metrics
