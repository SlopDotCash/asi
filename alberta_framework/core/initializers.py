"""Weight initializers for neural networks.

Implements sparse initialization following Elsayed et al. 2024
("Streaming Deep Reinforcement Learning Finally Works").
"""

import math
import operator
from fractions import Fraction
from typing import SupportsIndex, cast

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jaxtyping import Float

from alberta_framework.core._float32_scalars import (
    validated_float32_scalar_with_ratio,
)

_INT32_MAX = 2_147_483_647
_ACTUAL_INT_TYPES = frozenset({int, *(np.dtype(code).type for code in "bBhHiIlLqQpP")})
_ACTUAL_FLOAT_TYPES = frozenset(
    {float, Fraction, *(np.dtype(c).type for c in ("e", "f", "d", "g"))}
)
_ALLOWED_REAL_TYPES = _ACTUAL_INT_TYPES | _ACTUAL_FLOAT_TYPES


def _require_int(name: str, value: object, *, minimum: int, maximum: int = _INT32_MAX) -> int:
    if type(value) not in _ACTUAL_INT_TYPES:
        raise ValueError(f"{name} must be an integer")
    number = operator.index(cast(SupportsIndex, value))
    if number < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    if number > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return number


def _require_float32_in_unit(name: str, value: object) -> tuple[float, bool]:
    """Return the stored float32 value and whether the exact value is 1.

    A non-builtin real just below 1 (e.g. ``Fraction(2**25 - 1, 2**25)``
    or ``np.float64(1 - 2**-30)``) is stored as its binary32 narrowing,
    which is exactly 1.0. Callers that distinguish ``sparsity < 1`` from
    ``sparsity == 1`` must use the exact flag, not the stored value.
    """
    if type(value) not in _ALLOWED_REAL_TYPES:
        raise ValueError(f"{name} must be a real number")
    stored, numerator, denominator = validated_float32_scalar_with_ratio(
        name, value, lower=0.0, upper=1.0
    )
    if not math.isfinite(stored):
        raise ValueError(f"{name} must be finite")
    if stored < 0.0 or stored > 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    if numerator != 0 and abs(numerator) * (1 << 149) <= denominator:
        raise ValueError(f"{name} is subnormal and would flush to zero")
    return stored, numerator == denominator


def _require_init_type(value: object) -> str:
    if type(value) is not str:
        raise ValueError("init_type must be 'uniform' or 'normal'")
    if value not in ("uniform", "normal"):
        raise ValueError("init_type must be 'uniform' or 'normal'")
    return value


def _canonical_threefry_key(value: object) -> Array:
    """Validate one Threefry key and return its typed scalar representation."""
    try:
        key = jnp.asarray(value)
    except Exception as error:
        raise ValueError("key must be a scalar threefry2x32 key") from error
    if key.shape == (2,) and key.dtype == jnp.uint32:
        return cast(Array, jr.wrap_key_data(key, impl="threefry2x32"))
    try:
        implementation = str(jr.key_impl(value))  # type: ignore[arg-type]
        words = jr.key_data(value)  # type: ignore[arg-type]
    except Exception as error:
        raise ValueError("key must be a scalar threefry2x32 key") from error
    if (
        implementation != "threefry2x32"
        or words.shape != (2,)
        or words.dtype != jnp.uint32
        or key.shape != ()
    ):
        raise ValueError("key must be a scalar threefry2x32 key")
    return key


def sparse_init(
    key: Array,
    shape: tuple[int, int],
    sparsity: float = 0.9,
    init_type: str = "uniform",
) -> Float[Array, "fan_out fan_in"]:
    """Create a sparsely initialized weight matrix.

    Applies the paper-specified SparseInit distribution and then zeros out a
    fraction of weights per output neuron. This creates sparser gradient flows
    that improve stability in streaming learning settings.

    Reference: Elsayed et al. 2024, sparse_init.py

    Args:
        key: JAX random key
        shape: Weight matrix shape (fan_out, fan_in)
        sparsity: Fraction of input connections to zero out per output neuron
            (default: 0.9 means 90% sparse)
        init_type: Initialization distribution, "uniform" or "normal"
            (default: the uniform bound specified by SparseInit Algorithm 1)

    Returns:
        Weight matrix of given shape with specified sparsity

    Raises:
        ValueError: If shape is not a two-element tuple or list, dimensions are not
            positive integers, sparsity is not a finite real number in [0.0, 1.0], or
            init_type is not 'uniform' or 'normal'.

    Examples:
    ```python
    import jax.random as jr
    from alberta_framework.core.initializers import sparse_init

    key = jr.key(42)
    weights = sparse_init(key, (128, 10), sparsity=0.9)
    # weights has shape (128, 10), ~90% zeros per row
    ```
    """
    key = _canonical_threefry_key(key)
    if type(shape) not in (tuple, list) or len(shape) != 2:
        raise ValueError("shape must be a two-element tuple or list (fan_out, fan_in)")
    # Extract without invoking hostile __iter__ hooks beyond the exact tuple/list check
    try:
        fan_out_raw, fan_in_raw = shape
    except Exception as error:
        raise ValueError("shape must be a two-element tuple or list (fan_out, fan_in)") from error
    fan_out = _require_int("shape fan_out", fan_out_raw, minimum=1)
    fan_in = _require_int("shape fan_in", fan_in_raw, minimum=1)
    if fan_out > _INT32_MAX or fan_in > _INT32_MAX:
        raise ValueError("shape dimensions must fit signed int32")
    # Allocation-free preflight: fan_out * fan_in * 4 bytes must fit int32
    if fan_out > _INT32_MAX // max(1, fan_in) or 4 * fan_out * fan_in > _INT32_MAX:
        raise ValueError("shape byte count must fit signed int32")
    sparsity_validated, sparsity_exactly_one = _require_float32_in_unit(
        "sparsity", sparsity
    )
    num_zeros = int(sparsity_validated * fan_in + 0.5)  # round to nearest int

    # Split key for init and sparsity mask
    init_key, mask_key = jr.split(key)

    # SparseInit Algorithm 1 uses this exact uniform bound; its variance is
    # deliberately not JAX's canonical ``lecun_uniform`` variance.
    init_type_checked = _require_init_type(init_type)
    scale = 1.0 / fan_in**0.5
    if init_type_checked == "uniform":
        weights = jr.uniform(
            init_key, (fan_out, fan_in), dtype=jnp.float32, minval=-scale, maxval=scale
        )
    elif init_type_checked == "normal":
        weights = jr.normal(init_key, (fan_out, fan_in), dtype=jnp.float32) * scale
    else:
        raise ValueError("init_type must be 'uniform' or 'normal'")

    if num_zeros <= 0:
        return weights
    if num_zeros >= fan_in:
        if sparsity_exactly_one:
            return jnp.zeros_like(weights)
        # sparsity < 1 must keep one live incoming weight per row. The
        # nearest-int count can equal fan_in (0.9 * 5 + 0.5 == 5.0) and
        # the previous branch then returned an all-zero matrix.
        num_zeros = fan_in - 1
        if num_zeros <= 0:
            return weights

    # Exact per-row sparsity without per-row random permutations.  `jr.permutation`
    # lowers to a shuffle kernel that can be very slow to compile in large suites.
    scores = jr.uniform(mask_key, (fan_out, fan_in), dtype=jnp.float32)
    zero_idx = jax.lax.top_k(scores, num_zeros)[1]
    row_idx = jnp.arange(fan_out)[:, None]
    masks = jnp.ones((fan_out, fan_in), dtype=jnp.float32).at[row_idx, zero_idx].set(0.0)

    return weights * masks
