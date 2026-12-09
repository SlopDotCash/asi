"""Multi-timescale nexting evaluation harness for GVF Horde predictions.

Implements the "nexting" evaluation protocol of Modayil, White, Sutton (2014),
"Multi-timescale nexting in a reinforcement learning robot": predict each
cumulant channel at multiple discount factors gamma, and compare each
prediction at time t against the empirical forward-view return computed
from the actual trajectory.

The empirical forward-view return for cumulant c with discount gamma is::

    G_t = sum_{k=0..} gamma^k * c_{t+k+1}

For finite trajectories this is computed by reverse-cumulative-sum::

    G_T = c_T
    G_t = c_{t+1} + gamma * G_{t+1}     for t < T

This module provides:
- ``forward_view_returns`` : compute G_t for a cumulant series at a fixed gamma
- ``multi_horizon_returns`` : compute G_t at several gammas in one pass
- ``per_horizon_rmse`` : aggregate per-step prediction-vs-return errors

These are the gold-standard targets that any temporal GVF prediction
algorithm should track. The harness is JAX-compatible so it can be used
inside scan loops or compared against scan-collected predictions.

References:
    Modayil, J., White, A., & Sutton, R.S. (2014).
    Multi-timescale nexting in a reinforcement learning robot.
    Adaptive Behavior 22(2), pp. 146-160.
"""

from __future__ import annotations

from functools import partial
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import Float

# Documented public trajectory last-fit (README / package ``__init__`` 10_000).
# Origin reverse-scanned T=20_000 with no reject.
_NEXTING_MAX_STEPS = 10_000
_NEXTING_MAX_HORIZONS = 16
_NEXTING_MAX_CHANNELS = 8


def _is_bool(value: object) -> bool:
    return type(value) is bool or type(value) is np.bool_


def _concrete_numeric_array(
    name: str,
    value: object,
    *,
    ndim: int,
) -> np.ndarray | None:
    """Return a concrete numeric host view, or ``None`` for a JAX tracer."""
    if isinstance(value, jax.core.Tracer):
        if value.ndim != ndim:
            raise ValueError(f"{name} must be {ndim}-dimensional")
        if jnp.issubdtype(value.dtype, jnp.bool_):
            raise ValueError(f"{name} must not be boolean")
        if jnp.issubdtype(value.dtype, jnp.complexfloating):
            raise ValueError(f"{name} must be real-valued")
        return None
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional")
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be real-valued")
    return array


def _require_host_discount[T](name: str, value: T, *, ndim: int) -> T:
    """Reject boolean / non-finite host discounts before they become 0/1 identities."""
    if _is_bool(value):
        raise ValueError(f"{name} must be a finite discount in [0, 1], not a boolean")
    array = _concrete_numeric_array(name, value, ndim=ndim)
    if array is None:
        return value
    if array.dtype.kind == "b":
        raise ValueError(f"{name} must be a finite discount in [0, 1], not a boolean")
    if not bool(np.all(np.isfinite(array))) or not bool(
        np.all((array >= 0.0) & (array <= 1.0))
    ):
        raise ValueError(f"{name} must be a finite discount in [0, 1]")
    return value


def _require_discount_endpoint_preserved(
    name: str,
    value: object,
    *,
    ndim: int,
    compute_dtype: np.dtype,
) -> None:
    """Reject a host discount that narrows onto the wrong endpoint.

    Host validation above checks the exact supplied value, but execution
    narrows it to the compute dtype: ``gamma=1-1e-10`` would otherwise run
    as the undiscounted ``gamma=1`` identity and ``gamma=1e-50`` as the
    myopic ``gamma=0`` identity, silently changing the horizon.  Exact
    endpoints and discounts representable strictly inside ``(0, 1)`` at the
    compute dtype remain legal, as does a wider compute dtype (x64) that
    preserves the interior value.  Traced discounts carry no host value to
    check and keep the device formula.
    """
    array = _concrete_numeric_array(name, value, ndim=ndim)
    if array is None or array.dtype.kind not in "f":
        return
    with np.errstate(under="ignore", over="ignore"):
        narrowed = array.astype(compute_dtype)
    interior = (array > 0.0) & (array < 1.0)
    collapsed = (narrowed == 0.0) | (narrowed == 1.0)
    if bool(np.any(interior & collapsed)):
        raise ValueError(
            f"{name} must remain strictly inside (0, 1) once narrowed to "
            f"{compute_dtype.name}, not collapse to an endpoint"
        )


def _require_leading_length(
    name: str,
    value: object,
    *,
    ndim: int,
    maximum: int,
) -> None:
    if isinstance(value, (jax.core.Tracer, jax.Array)):
        if value.ndim != ndim:
            raise ValueError(f"{name} must be {ndim}-dimensional")
        if jnp.issubdtype(value.dtype, jnp.complexfloating):
            raise ValueError(f"{name} must be real-valued")
        length = int(value.shape[0])
    else:
        array = _concrete_numeric_array(name, value, ndim=ndim)
        if array is None:
            return
        length = int(array.shape[0])
    if length < 1 or length > maximum:
        raise ValueError(f"{name} length must be an integer in [1, {maximum}]")


def _require_host_finite_real[T](name: str, value: T) -> T:
    """Reject boolean / non-finite host scalars before they become 0/1 bootstraps."""
    if _is_bool(value):
        raise ValueError(f"{name} must be a finite real number, not a boolean")
    array = _concrete_numeric_array(name, value, ndim=0)
    if array is None:
        return value
    if array.dtype.kind == "b":
        raise ValueError(f"{name} must be a finite real number, not a boolean")
    if not bool(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite real number")
    return value


def forward_view_returns(
    cumulants: Float[Array, " T"],
    gamma: float | Float[Array, ""],
    terminal_value: float = 0.0,
) -> Float[Array, " T"]:
    """Compute the forward-view return G_t for each step of a cumulant series.

    Uses the recursion ``G_t = c_{t+1} + gamma * G_{t+1}`` with terminal
    condition ``G_T = terminal_value`` (default 0). Implemented via
    ``jax.lax.scan`` over reversed indices for JIT efficiency.

    Args:
        cumulants: 1-D series of cumulants with length ``T`` -- the
            cumulant emitted at step ``t+1`` of a trajectory.
        gamma: Constant discount factor (or 0-D array).
        terminal_value: Value at the post-terminal step (default 0.0).

    Returns:
        Array of shape ``(T,)`` where index ``t`` is the forward-view
        return ``G_t = c_{t+1} + gamma * c_{t+2} + gamma^2 * c_{t+3} + ...``.
    """
    gamma = _require_host_discount("gamma", gamma, ndim=0)
    terminal_value = _require_host_finite_real("terminal_value", terminal_value)
    _require_leading_length(
        "cumulants", cumulants, ndim=1, maximum=_NEXTING_MAX_STEPS
    )
    # Promote to a floating computation dtype so an integer/boolean cumulant
    # series does not truncate gamma (``asarray(0.9, int32) == 0``) or the
    # terminal value, which would collapse the bootstrap and degenerate the
    # reverse scan into a raw cumulant echo (or a logical-OR for booleans).
    # Promotion is over static dtypes only, so it stays traceable under
    # jit + vmap.
    compute_dtype = jnp.result_type(
        cumulants.dtype,
        jnp.asarray(gamma).dtype,
        jnp.asarray(terminal_value).dtype,
    )
    if not jnp.issubdtype(compute_dtype, jnp.floating):
        compute_dtype = jnp.float32
    _require_discount_endpoint_preserved(
        "gamma", gamma, ndim=0, compute_dtype=np.dtype(compute_dtype)
    )
    cumulants = cumulants.astype(compute_dtype)
    gamma_s = jnp.asarray(gamma, dtype=compute_dtype)
    init = jnp.asarray(terminal_value, dtype=compute_dtype)

    def step(carry: Array, c: Array) -> tuple[Array, Array]:
        # gamma=0 must not multiply an inf later return (0*inf).
        bootstrap = jnp.where(gamma_s == 0.0, jnp.zeros_like(carry), gamma_s * carry)
        new_carry = c + bootstrap
        return new_carry, new_carry

    _, returns_reversed = jax.lax.scan(step, init, cumulants[::-1])
    return returns_reversed[::-1]


def multi_horizon_returns(
    cumulants: Float[Array, " T"],
    gammas: Float[Array, " H"],
    terminal_value: float = 0.0,
) -> Float[Array, "T H"]:
    """Compute forward-view returns for one cumulant at several discount factors.

    Equivalent to running ``forward_view_returns`` once per gamma but
    batched via ``jax.vmap``.

    Args:
        cumulants: 1-D series of cumulants, length ``T``.
        gammas: 1-D array of discount factors, length ``H``.
        terminal_value: Post-terminal G value (default 0.0).

    Returns:
        Array of shape ``(T, H)`` -- ``[t, h]`` is the forward-view return
        from step ``t`` at horizon ``gammas[h]``.
    """
    gammas = _require_host_discount("gammas", gammas, ndim=1)
    terminal_value = _require_host_finite_real("terminal_value", terminal_value)
    _require_leading_length(
        "cumulants", cumulants, ndim=1, maximum=_NEXTING_MAX_STEPS
    )
    _require_leading_length("gammas", gammas, ndim=1, maximum=_NEXTING_MAX_HORIZONS)
    # Each horizon is traced inside the vmap below, so the host endpoint
    # check must run on the concrete vector before mapping.
    compute_dtype = jnp.result_type(
        jnp.asarray(cumulants).dtype,
        jnp.asarray(gammas).dtype,
        jnp.asarray(terminal_value).dtype,
    )
    if not jnp.issubdtype(compute_dtype, jnp.floating):
        compute_dtype = jnp.float32
    _require_discount_endpoint_preserved(
        "gammas", gammas, ndim=1, compute_dtype=np.dtype(compute_dtype)
    )

    def per_gamma(g: Array) -> Array:
        return forward_view_returns(cumulants, g, terminal_value=terminal_value)

    return jax.vmap(per_gamma, out_axes=1)(gammas)


def multi_channel_horizon_returns(
    cumulants: Float[Array, "T C"],
    gammas: Float[Array, " H"],
    terminal_value: float = 0.0,
) -> Float[Array, "T C H"]:
    """Compute forward-view returns for ``C`` cumulant channels at ``H`` horizons.

    Args:
        cumulants: 2-D array of cumulants, shape ``(T, C)``.
        gammas: 1-D discount factors, shape ``(H,)``.
        terminal_value: Post-terminal G value (default 0.0).

    Returns:
        Array of shape ``(T, C, H)`` of forward-view returns.
    """
    gammas = _require_host_discount("gammas", gammas, ndim=1)
    terminal_value = _require_host_finite_real("terminal_value", terminal_value)
    _require_leading_length(
        "cumulants", cumulants, ndim=2, maximum=_NEXTING_MAX_STEPS
    )
    if isinstance(cumulants, (jax.core.Tracer, jax.Array)):
        if cumulants.ndim != 2:
            raise ValueError("cumulants must be 2-dimensional")
        channel_count = int(cumulants.shape[1])
    else:
        array = _concrete_numeric_array("cumulants", cumulants, ndim=2)
        if array is not None:
            channel_count = int(array.shape[1])
    if channel_count < 1 or channel_count > _NEXTING_MAX_CHANNELS:
        raise ValueError(
            "cumulants channel count must be an integer in "
            f"[1, {_NEXTING_MAX_CHANNELS}]"
        )
    _require_leading_length("gammas", gammas, ndim=1, maximum=_NEXTING_MAX_HORIZONS)
    # Vmap over channels: for each channel apply multi_horizon_returns
    def per_channel(c_series: Array) -> Array:
        return multi_horizon_returns(c_series, gammas, terminal_value=terminal_value)

    return jax.vmap(per_channel, in_axes=1, out_axes=1)(cumulants)


def _validate_rmse_inputs(
    predictions: Float[Array, "T H"],
    forward_returns: Float[Array, "T H"],
) -> tuple[Array, Array, int]:
    pred_arr = (
        predictions
        if isinstance(predictions, (jax.core.Tracer, jax.Array))
        else jnp.asarray(predictions)
    )
    ret_arr = (
        forward_returns
        if isinstance(forward_returns, (jax.core.Tracer, jax.Array))
        else jnp.asarray(forward_returns)
    )
    if (
        pred_arr.ndim != 2
        or ret_arr.ndim != 2
        or pred_arr.shape != ret_arr.shape
        or 0 in pred_arr.shape
    ):
        raise ValueError(
            "predictions and forward_returns must be rank-2 arrays with identical "
            "nonempty shape (T, H) "
            f"(got predictions.shape={pred_arr.shape}, "
            f"forward_returns.shape={ret_arr.shape})"
        )
    for name, arr in (("predictions", pred_arr), ("forward_returns", ret_arr)):
        if jnp.issubdtype(arr.dtype, jnp.bool_):
            raise ValueError(f"{name} must not be boolean")
        if jnp.issubdtype(arr.dtype, jnp.complexfloating):
            raise ValueError(f"{name} must be real-valued")
    compute_dtype = jnp.result_type(pred_arr.dtype, ret_arr.dtype)
    if not jnp.issubdtype(compute_dtype, jnp.floating):
        compute_dtype = jnp.float32
    return (
        pred_arr.astype(compute_dtype),
        ret_arr.astype(compute_dtype),
        pred_arr.shape[0],
    )


def _scaled_rmse_terms(
    predictions: Array,
    forward_returns: Array,
) -> tuple[Array, Array, Array]:
    """Return power-of-two scale, scaled errors, and their RMS."""
    input_scale = jnp.maximum(
        jnp.max(jnp.abs(predictions), axis=0),
        jnp.max(jnp.abs(forward_returns), axis=0),
    )
    input_shift = jnp.where(input_scale > 1.0e38, jnp.int32(1), jnp.int32(0))
    errors = jnp.ldexp(predictions, -input_shift) - jnp.ldexp(
        forward_returns, -input_shift
    )
    scale = jnp.max(jnp.abs(errors), axis=0)
    _, exponent = jnp.frexp(scale)
    scaled_errors = jnp.ldexp(errors, -exponent)
    scaled_rmse = jnp.sqrt(jnp.mean(scaled_errors**2, axis=0))
    total_exponent = jnp.where(
        scaled_rmse > 0.0, exponent + input_shift, jnp.int32(0)
    )
    return total_exponent, scaled_errors, scaled_rmse


@jax.custom_jvp
def _finite_rmse(predictions: Array, forward_returns: Array) -> Array:
    """Compute finite-column RMSE without overflow or reciprocal underflow."""
    exponent, _, scaled_rmse = _scaled_rmse_terms(predictions, forward_returns)
    return jnp.ldexp(scaled_rmse, exponent)


@_finite_rmse.defjvp
def _finite_rmse_jvp(
    primals: tuple[Array, Array],
    tangents: tuple[Array, Array],
) -> tuple[Array, Array]:
    """Differentiate in the scaled domain so huge finite gradients stay valid."""
    (predictions, forward_returns), (predictions_dot, returns_dot) = (
        primals,
        tangents,
    )
    exponent, scaled_errors, scaled_rmse = _scaled_rmse_terms(
        predictions, forward_returns
    )
    rmse = jnp.ldexp(scaled_rmse, exponent)
    # Zero is a valid subgradient for an all-zero column and avoids a 0 / 0.
    safe_scaled_rmse = jnp.where(
        scaled_rmse > 0.0,
        scaled_rmse,
        jnp.ones_like(scaled_rmse),
    )
    # Normalize derivative weights before summing finite tangent contributions.
    weights = scaled_errors / safe_scaled_rmse / predictions.shape[0]
    rmse_dot = jnp.sum(weights * predictions_dot, axis=0) - jnp.sum(
        weights * returns_dot, axis=0
    )
    return rmse, rmse_dot


def _sliding_sum(values: Array, window_size: int) -> Array:
    """Sum each trailing window directly, without a global prefix sum.

    Differencing a global cumulative sum cancels catastrophically: once the
    prefix has grown past the magnitude of later terms, those terms fall below
    its floating-point ulp and the window difference collapses to zero. A
    per-window reduction only ever adds the window's own terms.
    """
    # A concrete zero lets JAX lower this to its windowed sum, which carries
    # forward- and reverse-mode rules; a traced init value would fall back to
    # the generic reducer, which has no transpose rule.
    summed: Array = jax.lax.reduce_window(
        values,
        np.zeros((), dtype=values.dtype),
        jax.lax.add,
        window_dimensions=(window_size, 1),
        window_strides=(1, 1),
        padding="VALID",
    )
    return summed


def _window_slice(values: Array, start: Array, window_size: int) -> Array:
    """Return one statically sized time window from a traced start index."""
    return jax.lax.dynamic_slice_in_dim(values, start, window_size, axis=0)


@partial(jax.custom_jvp, nondiff_argnums=(2,))
def _finite_running_rmse(
    predictions: Array,
    forward_returns: Array,
    window_size: int,
) -> Array:
    """Compute a finite sliding RMSE with an independent scale per window."""
    starts = jnp.arange(predictions.shape[0] - window_size + 1, dtype=jnp.int32)

    def per_window(start: Array) -> Array:
        pred_window = _window_slice(predictions, start, window_size)
        ret_window = _window_slice(forward_returns, start, window_size)
        exponent, _, scaled_rmse = _scaled_rmse_terms(pred_window, ret_window)
        return jnp.ldexp(scaled_rmse, exponent)

    return cast(Array, jax.lax.map(per_window, starts))


@_finite_running_rmse.defjvp
def _finite_running_rmse_jvp(
    window_size: int,
    primals: tuple[Array, Array],
    tangents: tuple[Array, Array],
) -> tuple[Array, Array]:
    (predictions, forward_returns), (predictions_dot, returns_dot) = (
        primals,
        tangents,
    )
    starts = jnp.arange(predictions.shape[0] - window_size + 1, dtype=jnp.int32)

    def per_window(start: Array) -> tuple[Array, Array]:
        pred_window = _window_slice(predictions, start, window_size)
        ret_window = _window_slice(forward_returns, start, window_size)
        pred_tangent = _window_slice(predictions_dot, start, window_size)
        ret_tangent = _window_slice(returns_dot, start, window_size)
        exponent, scaled_errors, scaled_rmse = _scaled_rmse_terms(
            pred_window, ret_window
        )
        running = jnp.ldexp(scaled_rmse, exponent)
        safe_scaled_rmse = jnp.where(
            scaled_rmse > 0.0,
            scaled_rmse,
            jnp.ones_like(scaled_rmse),
        )
        weights = scaled_errors / safe_scaled_rmse / window_size
        running_dot = jnp.sum(weights * pred_tangent, axis=0) - jnp.sum(
            weights * ret_tangent, axis=0
        )
        return running, running_dot

    return cast(tuple[Array, Array], jax.lax.map(per_window, starts))


def per_horizon_rmse(
    predictions: Float[Array, "T H"],
    forward_returns: Float[Array, "T H"],
    burn_in: int = 0,
) -> Float[Array, " H"]:
    """Per-horizon root-mean-squared error of predictions vs forward-view returns.

    Args:
        predictions: Predictions over time at each horizon, shape ``(T, H)``.
        forward_returns: Ground-truth forward-view returns, shape ``(T, H)``.
        burn_in: Exact built-in ``int`` number of initial steps to skip (helps
            when the learner has not yet warmed up). Defaults to 0. When JIT
            compiling a non-default value, close over it or mark ``burn_in``
            static with ``static_argnames``.

    Returns:
        Array of shape ``(H,)`` with RMSE per horizon.

    Raises:
        ValueError: If the arrays do not have identical nonempty ``(T, H)``
            shapes, or if ``burn_in`` is not an exact built-in ``int`` in
            ``[0, T)``.
    """
    if type(burn_in) is not int:
        raise ValueError("burn_in must be a built-in int")
    predictions, forward_returns, n_steps = _validate_rmse_inputs(
        predictions, forward_returns
    )
    if not 0 <= burn_in < n_steps:
        raise ValueError(
            f"burn_in must satisfy 0 <= burn_in < n_steps "
            f"(got burn_in={burn_in}, n_steps={n_steps})"
        )
    if burn_in:
        predictions = predictions[burn_in:]
        forward_returns = forward_returns[burn_in:]

    # Scale before squaring so large, finite float32 errors do not overflow.
    # Mask non-finite columns before every arithmetic operation, and divide by
    # one for all-zero columns.  This keeps debug/checkify modes free of
    # discarded overflow and 0/0 operations while retaining NaN/Inf diagnostics
    # in the final result.
    finite_inputs = jnp.isfinite(predictions) & jnp.isfinite(forward_returns)
    finite_columns = jnp.all(finite_inputs, axis=0)
    safe_predictions = jnp.where(
        finite_columns[None, :], predictions, jnp.zeros_like(predictions)
    )
    safe_returns = jnp.where(
        finite_columns[None, :], forward_returns, jnp.zeros_like(forward_returns)
    )
    # Arbitrary division by a near-max float32 scale can lower to a reciprocal
    # that underflows to zero.  ldexp performs exact power-of-two scaling and
    # keeps the normalized magnitudes in range without that reciprocal.
    stable_rmse = _finite_rmse(safe_predictions, safe_returns)
    # A maximum absolute error carries the desired diagnostic: NaN if any
    # error is NaN, otherwise Inf if any error is infinite.  Deriving it from
    # the input avoids constructing discarded NaN/Inf literals on finite calls.
    nonfinite_predictions = jnp.where(
        finite_columns[None, :], jnp.zeros_like(predictions), predictions
    )
    nonfinite_returns = jnp.where(
        finite_columns[None, :], jnp.zeros_like(forward_returns), forward_returns
    )
    nonfinite_rmse = jnp.max(
        jnp.abs(nonfinite_predictions - nonfinite_returns), axis=0
    )
    return jnp.where(finite_columns, stable_rmse, nonfinite_rmse)


def per_horizon_running_rmse(
    predictions: Float[Array, "T H"],
    forward_returns: Float[Array, "T H"],
    window_size: int = 100,
) -> Float[Array, "T H"]:
    """Per-horizon running RMSE over a sliding window.

    Useful for plotting how prediction accuracy evolves through a non-
    stationary stream (e.g. through Pavlovian phase transitions).

    Args:
        predictions: Shape ``(T, H)``.
        forward_returns: Shape ``(T, H)``.
        window_size: Exact built-in ``int`` length of the trailing average
            window. When JIT compiling a non-default value, close over it or
            mark ``window_size`` static with ``static_argnames``.

    Returns:
        Array of shape ``(T, H)``. The first ``window_size - 1`` rows are
        ``NaN`` because a complete causal trailing window does not exist yet.

    Raises:
        ValueError: If the arrays do not have identical nonempty ``(T, H)``
            shapes, or if ``window_size`` is not an exact built-in ``int`` in
            ``[1, T]``.
    """
    if type(window_size) is not int:
        raise ValueError("window_size must be a built-in int")
    predictions, forward_returns, n_steps = _validate_rmse_inputs(
        predictions, forward_returns
    )
    if not 1 <= window_size <= n_steps:
        raise ValueError(
            f"window_size must satisfy 1 <= window_size <= n_steps "
            f"(got window_size={window_size}, n_steps={n_steps})"
        )
    finite_errors = jnp.isfinite(predictions) & jnp.isfinite(forward_returns)
    safe_predictions = jnp.where(
        finite_errors, predictions, jnp.zeros_like(predictions)
    )
    safe_returns = jnp.where(
        finite_errors, forward_returns, jnp.zeros_like(forward_returns)
    )
    stable_windows = _finite_running_rmse(
        safe_predictions, safe_returns, window_size
    )
    nonfinite_predictions = jnp.where(
        finite_errors, jnp.zeros_like(predictions), predictions
    )
    nonfinite_returns = jnp.where(
        finite_errors, jnp.zeros_like(forward_returns), forward_returns
    )
    errors = nonfinite_predictions - nonfinite_returns
    finite_counts = _sliding_sum(finite_errors.astype(jnp.int32), window_size)
    finite_windows = finite_counts == window_size
    nan_counts = _sliding_sum(jnp.isnan(errors).astype(jnp.int32), window_size)
    inf_counts = _sliding_sum(jnp.isinf(errors).astype(jnp.int32), window_size)
    nan_diagnostic = jnp.broadcast_to(
        jnp.sum(jnp.where(jnp.isnan(errors), errors, jnp.zeros_like(errors)), axis=0),
        stable_windows.shape,
    )
    inf_diagnostic = jnp.broadcast_to(
        jnp.max(
            jnp.where(jnp.isinf(errors), jnp.abs(errors), jnp.zeros_like(errors)),
            axis=0,
        ),
        stable_windows.shape,
    )
    nonfinite_windows = jnp.where(
        nan_counts > 0,
        nan_diagnostic,
        jnp.where(
            inf_counts > 0,
            inf_diagnostic,
            jnp.zeros_like(stable_windows),
        ),
    )
    complete_windows = jnp.where(
        finite_windows,
        stable_windows,
        nonfinite_windows,
    )
    warmup = jnp.full(
        (window_size - 1, errors.shape[1]),
        jnp.nan,
        dtype=complete_windows.dtype,
    )
    return jnp.concatenate([warmup, complete_windows], axis=0)
