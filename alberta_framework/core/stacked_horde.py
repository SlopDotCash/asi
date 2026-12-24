# mypy: disable-error-code="call-arg"
"""Stacked linear Horde: thousands of GVF demons as one batched TD update.

The existing Horde implementations (:mod:`~alberta_framework.core.horde`,
:mod:`~alberta_framework.core.independent_demon_horde`) unroll a Python loop
over demons inside ``jit``, so program size — and compile time and memory —
grow linearly with the demon count and throughput collapses well before the
"thousands of demons" regime the Horde architecture calls for (Sutton et al.
2011).  This module takes the other route for the linear case: every demon's
parameters live in one stacked array ``(n_demons, feature_dim)`` and the
entire Horde updates with a handful of batched array operations per step — no
per-demon loop exists anywhere, so program size is *constant* in the demon
count and the demon axis scales like any other array axis (and shards across
devices the same way).

Each demon d learns a linear GVF prediction ``v_d(x) = w_d @ x`` about the
shared behavior stream with its own question functions:

- cumulant ``c_d`` (selected from the observation/target channels or passed
  directly),
- pseudo-termination ``gamma_d``,
- trace decay ``lamda_d``,
- optional per-decision importance ratio ``rho`` for off-policy questions
  (per-decision IS with the ratio composed into the trace,
  ``z_d = rho * (gamma_d * lamda_d * z_d + x)``, matching the repo's
  post-fix off-policy convention).

The update is the textbook TD(lambda) per demon over shared features::

    delta_d = c_d + gamma_d * (w_d @ x') - (w_d @ x)
    z_d     = rho * (gamma_d * lamda_d * z_d + x)
    w_d    += alpha * delta_d * z_d

vectorized across all demons at once.  A ``NaN`` cumulant marks a demon
inactive for that step (its trace still decays; its weights freeze), matching
the NaN-masking convention of the loop-based hordes.
"""

import math
import operator
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from numbers import Real
from typing import Any, SupportsIndex, cast

import chex
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import Bool, Float

from alberta_framework._float32 import round_real_to_float32_with_ratio
from alberta_framework.core._float32_scalars import validated_float32_scalar

__all__ = [
    "StackedHordeConfig",
    "StackedHordeState",
    "StackedHordeUpdateResult",
    "StackedLinearHorde",
    "nexting_spec",
]

_FLOAT32_MIN_NORMAL = float.fromhex("0x1.0p-126")
_STEP_SIZE_ERROR = "step_size must be positive"
_NUMPY_STEP_SIZE_TYPES = tuple(
    np.dtype(dtype_code).type
    for dtype_code in (
        "b",
        "B",
        "h",
        "H",
        "i",
        "I",
        "l",
        "L",
        "q",
        "Q",
        "e",
        "f",
        "d",
        "g",
    )
)
_TRUSTED_STEP_SIZE_TYPES = (int, float, Fraction, *_NUMPY_STEP_SIZE_TYPES)


def _snapshot_exact_fraction(value: Fraction) -> Fraction:
    """Copy a structurally canonical exact Fraction without conversion hooks."""
    try:
        numerator = value.numerator
        denominator = value.denominator
    except AttributeError:
        raise ValueError(_STEP_SIZE_ERROR) from None
    if type(numerator) is not int or type(denominator) is not int or denominator <= 0:
        raise ValueError(_STEP_SIZE_ERROR)
    return Fraction(numerator, denominator)


def _require_positive_normal_float32_step_size(value: object) -> float:
    """Return a JSON-safe scalar whose float32 execution value is usable.

    JAX CPU execution flushes float32 subnormals to zero, so accepting a
    positive host value whose binary32 sink is zero or subnormal can create a
    Horde that reports applied updates while its weights never move. Only
    exact trusted scalar families are admitted, so user subclasses are
    refused before conversion hooks can run. Exact Fractions additionally
    require exact builtin-integer components and are copied before shared
    conversion. Exact-ratio conversion prevents overloaded host comparisons
    from hiding a negative value and avoids double-rounding supported
    third-party reals.
    """
    value_type = type(value)
    preserve_builtin_float = value_type is float
    if not any(value_type is trusted_type for trusted_type in _TRUSTED_STEP_SIZE_TYPES):
        raise ValueError(_STEP_SIZE_ERROR)
    real = (
        _snapshot_exact_fraction(cast(Fraction, value))
        if value_type is Fraction
        else cast(Real, value)
    )
    try:
        numerator, _, narrowed = round_real_to_float32_with_ratio(real)
    except (FloatingPointError, OverflowError, TypeError, ValueError):
        raise ValueError(_STEP_SIZE_ERROR) from None
    if numerator <= 0 or not math.isfinite(narrowed) or narrowed < _FLOAT32_MIN_NORMAL:
        raise ValueError(_STEP_SIZE_ERROR)
    # Preserve an already JSON-safe builtin float for payload compatibility.
    # Every other accepted Real is stored as the validated binary32 value.
    return cast(float, value) if preserve_builtin_float else narrowed


def _importance_ratio_operand(value: object) -> Array:
    """Reject exact host negatives before float32 narrowing can erase their sign."""
    actual_type = type(value)
    if actual_type is bool or actual_type is np.bool_:
        raise TypeError("rho must have a real numeric dtype")
    if any(actual_type is trusted_type for trusted_type in _TRUSTED_STEP_SIZE_TYPES):
        try:
            numerator, _, narrowed = round_real_to_float32_with_ratio(cast(Real, value))
        except (FloatingPointError, OverflowError, TypeError, ValueError):
            return jnp.asarray(value, dtype=jnp.float32)
        if numerator < 0:
            raise ValueError("rho must be non-negative")
        return jnp.asarray(narrowed, dtype=jnp.float32)
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_ or np.issubdtype(value.dtype, np.complexfloating):
            raise TypeError("rho must have a real numeric dtype")
        narrowed_np = value.astype(np.float32)
        if np.issubdtype(value.dtype, np.number) and value.dtype != np.float32:
            underflowed_neg = (value < 0) & (narrowed_np == 0.0)
            if np.any(underflowed_neg):
                narrowed_np = np.where(
                    underflowed_neg,
                    np.float32(-_FLOAT32_MIN_NORMAL),
                    narrowed_np,
                )
        return jnp.asarray(narrowed_np, dtype=jnp.float32)
    raw = jnp.asarray(value)
    if raw.dtype == jnp.bool_ or jnp.issubdtype(raw.dtype, jnp.complexfloating):
        raise TypeError("rho must have a real numeric dtype")
    return raw.astype(jnp.float32)


def _skip_zero_scale(scale: Array, value: Array) -> Array:
    """Multiply scale * value while mapping scale == 0 to exact zero before product."""
    safe_value = jnp.where(scale == 0.0, jnp.zeros_like(value), value)
    return jnp.where(scale == 0.0, jnp.zeros_like(value), scale * safe_value)


def _finite_three_factor_step(
    step_size: float,
    masked_delta: Array,
    proposed_traces: Array,
) -> Array:
    """Compute step_size * masked_delta * proposed_traces without premature overflow/underflow."""
    alpha = jnp.asarray(step_size, dtype=jnp.float32)
    zero_mask = (alpha == 0.0) | (masked_delta == 0.0) | (proposed_traces == 0.0)
    safe_traces = jnp.where(zero_mask, jnp.zeros_like(proposed_traces), proposed_traces)
    safe_delta = jnp.where(zero_mask, jnp.zeros_like(masked_delta), masked_delta)
    direct = (alpha * safe_delta) * safe_traces
    min_normal = jnp.asarray(_FLOAT32_MIN_NORMAL, dtype=jnp.float32)
    needs_rescale = (~zero_mask) & (
        (~jnp.isfinite(direct)) | (jnp.abs(direct) < min_normal)
    )

    def _rescale() -> Array:
        m_a, e_a = jnp.frexp(alpha)
        m_b, e_b = jnp.frexp(safe_delta)
        m_c, e_c = jnp.frexp(safe_traces)
        prod_m = (m_a * m_b) * m_c
        total_e = (
            e_a.astype(jnp.int32)
            + e_b.astype(jnp.int32)
            + e_c.astype(jnp.int32)
        )
        step1 = jnp.clip(total_e, -126, 127)
        rem1 = total_e - step1
        step2 = jnp.clip(rem1, -126, 127)
        rem2 = rem1 - step2
        scaled = jnp.ldexp(jnp.ldexp(jnp.ldexp(prod_m, step1), step2), rem2)
        return jnp.where(needs_rescale, scaled, direct)

    return jnp.where(
        zero_mask,
        jnp.zeros_like(proposed_traces),
        jax.lax.cond(jnp.any(needs_rescale), _rescale, lambda: direct),
    )


def _finite_cancelling_matvec(weights: Array, features: Array) -> Array:
    """Compute weights @ features, recovering finite cancelling rows on overflow."""
    direct = weights @ features
    can_recover = (
        ~jnp.isfinite(direct)
        & jnp.all(jnp.isfinite(weights), axis=1)
        & jnp.all(jnp.isfinite(features))
    )

    def _recover() -> Array:
        _, w_exp = jnp.frexp(weights)
        _, x_exp = jnp.frexp(features)
        magnitude_mask = jnp.uint32(0x7FFFFFFF)
        weight_bits = jax.lax.bitcast_convert_type(weights, jnp.uint32)
        feature_bits = jax.lax.bitcast_convert_type(features, jnp.uint32)
        active = ((weight_bits & magnitude_mask) != 0) & ((feature_bits & magnitude_mask) != 0)
        pair_exp = jnp.where(
            active,
            w_exp.astype(jnp.int32) + x_exp[None, :].astype(jnp.int32),
            jnp.asarray(-1024, dtype=jnp.int32),
        )
        max_pair_exp = jnp.max(pair_exp, axis=1, keepdims=True)
        headroom = int(math.ceil(math.log2(max(weights.shape[1], 1)))) + 2
        total_shift = jnp.maximum(max_pair_exp + headroom - 126, 0)
        half_shift = total_shift // 2
        rem_shift = total_shift - half_shift
        w_scaled = jnp.where(active, jnp.ldexp(weights, -half_shift), 0.0)
        x_scaled = jnp.where(active, jnp.ldexp(features[None, :], -rem_shift), 0.0)
        restored_weights = jax.lax.bitcast_convert_type(
            jnp.ldexp(w_scaled, half_shift), jnp.uint32
        )
        restored_features = jax.lax.bitcast_convert_type(
            jnp.ldexp(x_scaled, rem_shift), jnp.uint32
        )
        products = w_scaled * x_scaled
        # Every accepted nonzero product must be a multiple of the smallest
        # normal float32, even after cancellation in the scaled reduction.
        product_magnitude = jax.lax.bitcast_convert_type(products, jnp.uint32) & magnitude_mask
        exact_scaling = jnp.all(
            ~active
            | (
                (restored_weights == weight_bits)
                & (restored_features == feature_bits)
                & (product_magnitude >= jnp.uint32(0x0C000000))
            ),
            axis=1,
        )
        total_scaled = jnp.sum(products, axis=1)
        shift_vec = total_shift[:, 0]
        step1 = jnp.clip(shift_vec, -126, 127)
        rem1 = shift_vec - step1
        step2 = jnp.clip(rem1, -126, 127)
        rem2 = rem1 - step2
        recovered = jnp.ldexp(jnp.ldexp(jnp.ldexp(total_scaled, step1), step2), rem2)
        return jnp.where(can_recover & exact_scaling, recovered, direct)

    return cast(Array, jax.lax.cond(jnp.any(can_recover), _recover, lambda: direct))


_INT32_MAX = 2**31 - 1
_CONFIG_FIELDS = {
    "type",
    "n_demons",
    "feature_dim",
    "gammas",
    "lamdas",
    "cumulant_indices",
    "step_size",
}
_ACTUAL_INT_TYPES = frozenset({int, *(np.dtype(code).type for code in "bBhHiIlLqQpP")})


def _require_int32(name: str, value: object, *, minimum: int, maximum: int = _INT32_MAX) -> int:
    if type(value) not in _ACTUAL_INT_TYPES:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    canonical = operator.index(cast(SupportsIndex, value))
    if not minimum <= canonical <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return canonical


def _require_sequence(name: str, value: object) -> tuple[object, ...]:
    if type(value) is not tuple:
        raise ValueError(f"{name} must be an actual tuple")
    return cast(tuple[object, ...], value)


def _decode_sequence(
    name: str, value: object, *, expected_length: int
) -> tuple[object, ...]:
    if type(value) not in (list, tuple):
        raise ValueError(f"{name} must be an actual list or tuple")
    sequence = cast(list[object] | tuple[object, ...], value)
    if len(sequence) != expected_length:
        raise ValueError(f"{name} must have length n_demons={expected_length}")
    return tuple(sequence)


def _preflight_horde_resources(n_demons: int, feature_dim: int) -> None:
    parameter_scalars = n_demons * feature_dim
    # Static gamma/lambda/index arrays, dynamic weights/traces, and all public
    # per-step result leaves can coexist at the update boundary.
    aggregate_scalars = 2 * parameter_scalars + 6 * n_demons + 2
    aggregate_nbytes = 8 * parameter_scalars + 21 * n_demons + 5
    if aggregate_scalars > _INT32_MAX:
        raise ValueError("stacked Horde aggregate scalars must fit signed int32")
    if aggregate_nbytes > _INT32_MAX:
        raise ValueError("stacked Horde aggregate bytes must fit signed int32")


def _stacked_horde_persistent_bytes(n_demons: int, feature_dim: int) -> int:
    """Named persist already counted inside ``_preflight_horde_resources``."""
    return 8 * n_demons * feature_dim + 4


def _stacked_horde_update_result_extras_bytes(n_demons: int) -> int:
    """Returned ``StackedHordeUpdateResult`` extras excluding persist.

    Nested ``state`` is persist and is already counted in the simultaneous
    persist copies. These extras are the published prediction, TD-error,
    per-head, and diagnostic leaves.
    """
    return 9 * n_demons + 1


def _stacked_horde_update_working_set_bytes(n_demons: int, feature_dim: int) -> int:
    """Persist copies, returned extras, and bounded TD recovery buffers."""
    # Conservatively charge six float32-width per-head buffers (including
    # the narrower recovery mask) for both TD evaluation orders and selection.
    return 3 * _stacked_horde_persistent_bytes(
        n_demons, feature_dim
    ) + _stacked_horde_update_result_extras_bytes(n_demons) + 24 * n_demons


def _preflight_stacked_horde_update_working_set(n_demons: int, feature_dim: int) -> None:
    """Reject an update envelope the host cannot name in signed int32."""
    if _stacked_horde_update_working_set_bytes(n_demons, feature_dim) > _INT32_MAX:
        raise ValueError(
            "stacked Horde update working set byte count must fit signed int32"
        )


def _require_scan_result_resources(num_updates: int, n_demons: int) -> None:
    result_scalars = num_updates * n_demons
    if result_scalars > _INT32_MAX or 4 * result_scalars > _INT32_MAX:
        raise ValueError("stacked Horde scan result bytes must fit signed int32")


def _saturating_int32_increment(value: Array) -> Array:
    maximum = jnp.asarray(_INT32_MAX, dtype=jnp.int32)
    return jnp.minimum(jnp.maximum(value, 0), maximum - 1) + 1


@dataclass(frozen=True)
class StackedHordeConfig:
    """Static configuration for :class:`StackedLinearHorde`.

    Attributes:
        n_demons: Number of GVF demons.
        feature_dim: Shared feature dimension.
        gammas: Per-demon pseudo-termination discounts, length ``n_demons``.
        lamdas: Per-demon trace decays, length ``n_demons``.
        cumulant_indices: Per-demon index into the cumulant-source vector
            handed to :meth:`StackedLinearHorde.update`.
        step_size: Shared TD step-size alpha. Its float32 execution value must
            be finite, positive, and normal; accepted supported non-builtin
            reals are canonicalized to a JSON-safe builtin float.
    """

    n_demons: int
    feature_dim: int
    gammas: tuple[float, ...]
    lamdas: tuple[float, ...]
    cumulant_indices: tuple[int, ...]
    step_size: float = 0.05

    def __post_init__(self) -> None:
        """Validate the configuration."""
        n_demons = _require_int32("n_demons", self.n_demons, minimum=1)
        feature_dim = _require_int32("feature_dim", self.feature_dim, minimum=1)
        _preflight_horde_resources(n_demons, feature_dim)
        _preflight_stacked_horde_update_working_set(n_demons, feature_dim)

        raw_sequences = {
            "gammas": _require_sequence("gammas", self.gammas),
            "lamdas": _require_sequence("lamdas", self.lamdas),
            "cumulant_indices": _require_sequence(
                "cumulant_indices", self.cumulant_indices
            ),
        }
        for name, seq in raw_sequences.items():
            if len(seq) != n_demons:
                raise ValueError(f"{name} must have length n_demons={n_demons}")

        gammas = tuple(
            validated_float32_scalar(
                f"gammas[{i}]", value, lower=0.0, upper=1.0
            )
            for i, value in enumerate(raw_sequences["gammas"])
        )
        lamdas = tuple(
            validated_float32_scalar(
                f"lamdas[{i}]", value, lower=0.0, upper=1.0
            )
            for i, value in enumerate(raw_sequences["lamdas"])
        )

        cumulant_indices = tuple(
            _require_int32(f"cumulant_indices[{i}]", idx, minimum=0)
            for i, idx in enumerate(raw_sequences["cumulant_indices"])
        )

        object.__setattr__(self, "n_demons", n_demons)
        object.__setattr__(self, "feature_dim", feature_dim)
        object.__setattr__(self, "gammas", gammas)
        object.__setattr__(self, "lamdas", lamdas)
        object.__setattr__(self, "cumulant_indices", cumulant_indices)
        object.__setattr__(
            self,
            "step_size",
            _require_positive_normal_float32_step_size(self.step_size),
        )

    def to_config(self) -> dict[str, Any]:
        """Serialize this config to a dictionary."""
        return {
            "type": "StackedHordeConfig",
            "n_demons": self.n_demons,
            "feature_dim": self.feature_dim,
            "gammas": list(self.gammas),
            "lamdas": list(self.lamdas),
            "cumulant_indices": list(self.cumulant_indices),
            "step_size": self.step_size,
        }

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "StackedHordeConfig":
        """Reconstruct a config from :meth:`to_config` output."""
        if type(config) is not dict:
            raise ValueError("stacked Horde config must be an actual dict")
        if not all(type(key) is str for key in config) or set(config) != _CONFIG_FIELDS:
            raise ValueError("stacked Horde config fields do not match the schema")
        config = dict(config)
        serialized_type = config.pop("type")
        if type(serialized_type) is not str or serialized_type != "StackedHordeConfig":
            raise ValueError("unexpected stacked Horde config type")
        n_demons = _require_int32("n_demons", config["n_demons"], minimum=1)
        feature_dim = _require_int32("feature_dim", config["feature_dim"], minimum=1)
        _preflight_horde_resources(n_demons, feature_dim)
        _preflight_stacked_horde_update_working_set(n_demons, feature_dim)
        config["n_demons"] = n_demons
        config["feature_dim"] = feature_dim
        for key in ("gammas", "lamdas", "cumulant_indices"):
            config[key] = _decode_sequence(
                key, config[key], expected_length=n_demons
            )
        return cls(**config)


def nexting_spec(
    feature_dim: int,
    cumulant_indices: tuple[int, ...],
    gammas: tuple[float, ...] = (0.0, 0.5, 0.9, 0.99),
    lamda: float = 0.7,
    step_size: float = 0.05,
) -> StackedHordeConfig:
    """Build a nexting-style config: every cumulant at every timescale.

    Multi-timescale prediction of many sensor channels at once is the
    canonical Horde workload (Modayil, White & Sutton 2014, "nexting").  The
    returned config has ``len(cumulant_indices) * len(gammas)`` demons,
    ordered cumulant-major.

    Args:
        feature_dim: Shared feature dimension.
        cumulant_indices: Which cumulant channels to predict.
        gammas: Prediction timescales for each channel.
        lamda: Shared trace decay.
        step_size: Shared TD step-size.
    """
    feature_dim = _require_int32("feature_dim", feature_dim, minimum=1)
    raw_indices = _require_sequence("cumulant_indices", cumulant_indices)
    raw_gammas = _require_sequence("gammas", gammas)
    n_demons = len(raw_indices) * len(raw_gammas)
    if n_demons < 1 or n_demons > _INT32_MAX:
        raise ValueError("derived n_demons must be in the signed int32 domain")
    _preflight_horde_resources(n_demons, feature_dim)
    _preflight_stacked_horde_update_working_set(n_demons, feature_dim)
    canonical_indices = tuple(
        _require_int32(f"cumulant_indices[{i}]", value, minimum=0)
        for i, value in enumerate(raw_indices)
    )
    canonical_gammas = tuple(
        validated_float32_scalar(f"gammas[{i}]", value, lower=0.0, upper=1.0)
        for i, value in enumerate(raw_gammas)
    )
    canonical_lamda = validated_float32_scalar("lamda", lamda, lower=0.0, upper=1.0)
    idxs: list[int] = []
    gs: list[float] = []
    for c in canonical_indices:
        for g in canonical_gammas:
            idxs.append(c)
            gs.append(g)
    n = len(idxs)
    return StackedHordeConfig(
        n_demons=n,
        feature_dim=feature_dim,
        gammas=tuple(gs),
        lamdas=(canonical_lamda,) * n,
        cumulant_indices=tuple(idxs),
        step_size=step_size,
    )


@chex.dataclass(frozen=True)
class StackedHordeState:
    """State for :class:`StackedLinearHorde`.

    Attributes:
        weights: Stacked demon weights, shape ``(n_demons, feature_dim)``.
        traces: Stacked eligibility traces, same shape.
        step_count: Number of updates applied.
    """

    weights: Float[Array, "n_demons feature_dim"]
    traces: Float[Array, "n_demons feature_dim"]
    step_count: Array


@chex.dataclass(frozen=True)
class StackedHordeUpdateResult:
    """Result of one stacked update.

    Attributes:
        state: Updated horde state.
        predictions: Pre-update predictions ``v_d(x)``, shape ``(n_demons,)``.
        td_errors: Per-demon TD errors (NaN where the demon was inactive).
    """

    state: StackedHordeState
    predictions: Float[Array, " n_demons"]
    td_errors: Float[Array, " n_demons"]
    head_updates_applied: Bool[Array, " n_demons"]
    update_applied: Bool[Array, ""]


class StackedLinearHorde:
    """Batched linear TD(lambda) over a stacked demon axis (module docstring)."""

    def __init__(self, config: StackedHordeConfig):
        """Initialize the horde around a static config."""
        if not isinstance(config, StackedHordeConfig):
            raise TypeError("config must be a StackedHordeConfig")
        # Re-run the config contract on the stored fields: a frozen dataclass
        # can still be torn after construction (e.g. via
        # ``object.__setattr__``), and out-of-domain gammas, a negative
        # cumulant index, or a non-finite step size must fail here by name
        # instead of being baked into the static arrays below.  The rebuilt
        # config is also the canonicalized one this horde retains.
        config = StackedHordeConfig(
            n_demons=config.n_demons,
            feature_dim=config.feature_dim,
            gammas=config.gammas,
            lamdas=config.lamdas,
            cumulant_indices=config.cumulant_indices,
            step_size=config.step_size,
        )
        self._config = config
        self._gammas = jnp.asarray(config.gammas, dtype=jnp.float32)
        self._lamdas = jnp.asarray(config.lamdas, dtype=jnp.float32)
        self._cumulant_idx = jnp.asarray(config.cumulant_indices, dtype=jnp.int32)
        self._max_cumulant_index = max(config.cumulant_indices)

    @property
    def config(self) -> StackedHordeConfig:
        """The static configuration."""
        return self._config

    def to_config(self) -> dict[str, Any]:
        """Serialize this horde to a dictionary."""
        return {"type": "StackedLinearHorde", "config": self._config.to_config()}

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "StackedLinearHorde":
        """Reconstruct a horde from :meth:`to_config` output."""
        if type(config) is not dict:
            raise ValueError("stacked linear Horde config must be an actual dict")
        if not all(type(key) is str for key in config) or set(config) != {"type", "config"}:
            raise ValueError("stacked linear Horde config fields do not match the schema")
        serialized_type = config["type"]
        if type(serialized_type) is not str or serialized_type != "StackedLinearHorde":
            raise ValueError("unexpected stacked linear Horde config type")
        nested = config["config"]
        if type(nested) is not dict:
            raise ValueError("stacked linear Horde nested config must be an actual dict")
        return cls(StackedHordeConfig.from_config(nested))

    def _require_state_contract(self, state: StackedHordeState) -> None:
        if type(state) is not StackedHordeState:
            raise TypeError("state must be an actual StackedHordeState")
        expected = (self._config.n_demons, self._config.feature_dim)
        for name, value in (("weights", state.weights), ("traces", state.traces)):
            if value.shape != expected:
                raise ValueError(f"state {name} must have shape {expected}")
            if value.dtype != jnp.dtype(jnp.float32):
                raise TypeError(f"state {name} must have dtype float32")
        if state.step_count.shape != ():
            raise ValueError("state step_count must be scalar")
        if state.step_count.dtype != jnp.dtype(jnp.int32):
            raise TypeError("state step_count must have dtype int32")

    def init(self) -> StackedHordeState:
        """Initialize zero weights and traces."""
        cfg = self._config
        shape = (cfg.n_demons, cfg.feature_dim)
        return StackedHordeState(
            weights=jnp.zeros(shape, dtype=jnp.float32),
            traces=jnp.zeros(shape, dtype=jnp.float32),
            step_count=jnp.array(0, dtype=jnp.int32),
        )

    def predict(self, state: StackedHordeState, features: Array) -> Array:
        """All demons' predictions for one feature vector, shape ``(n_demons,)``."""
        self._require_state_contract(state)
        if features.shape != (self._config.feature_dim,):
            raise ValueError("features must match configured feature_dim")
        if features.dtype != jnp.dtype(jnp.float32):
            raise TypeError("features must have dtype float32")
        return _finite_cancelling_matvec(state.weights, features)

    def update(
        self,
        state: StackedHordeState,
        features: Array,
        next_features: Array,
        cumulant_source: Array,
        rho: Array | float = 1.0,
    ) -> StackedHordeUpdateResult:
        """One batched TD(lambda) step for every demon at once.

        Args:
            state: Current horde state.
            features: Feature vector ``x_t``, shape ``(feature_dim,)``.
            next_features: Feature vector ``x_{t+1}``.
            cumulant_source: Vector the demons draw their cumulants from via
                ``config.cumulant_indices`` (e.g. the next observation, or a
                dedicated signal vector).  A ``NaN`` entry deactivates every
                demon reading it for this step: the demon's weights freeze
                and its trace only decays.
            rho: Per-decision importance ratio of the behavior action under
                each demon's target policy.  Scalar (shared) or shape
                ``(n_demons,)``.  On-policy questions use 1.0.

        Returns:
            :class:`StackedHordeUpdateResult` with per-demon predictions and
            TD errors (TD errors are NaN for inactive demons).
        """
        cfg = self._config
        self._require_state_contract(state)
        for name, value in (("features", features), ("next_features", next_features)):
            if value.shape != (cfg.feature_dim,):
                raise ValueError(f"{name} must match configured feature_dim")
            if value.dtype != jnp.dtype(jnp.float32):
                raise TypeError(f"{name} must have dtype float32")
        if cumulant_source.dtype != jnp.dtype(jnp.float32):
            raise TypeError("cumulant_source must have dtype float32")
        source_shape = jnp.shape(cumulant_source)
        # JAX clips out-of-range positive gather indices instead of raising,
        # so a short source would silently train demons on the wrong channel.
        # Shapes are static, so these checks also fire at jit/scan trace time.
        if len(source_shape) != 1:
            raise ValueError(f"cumulant_source must be rank-one, got shape {source_shape}")
        if source_shape[0] <= self._max_cumulant_index:
            raise ValueError(
                f"cumulant_source has {source_shape[0]} channels but "
                f"config.cumulant_indices requires index {self._max_cumulant_index}"
            )
        cumulants = cumulant_source[self._cumulant_idx]  # (n_demons,)
        requested = ~jnp.isnan(cumulants)
        active = jnp.isfinite(cumulants)
        rho_vec = jnp.broadcast_to(_importance_ratio_operand(rho), (cfg.n_demons,))
        rho_valid = jnp.isfinite(rho_vec) & (rho_vec >= 0.0)

        v = _finite_cancelling_matvec(state.weights, features)  # (n_demons,)
        v_next = _finite_cancelling_matvec(state.weights, next_features)
        # gamma=0 must not multiply an inf bootstrap (0*inf).
        bootstrap = jnp.where(self._gammas == 0.0, 0.0, self._gammas * v_next)
        cumulant_bootstrap = cumulants + bootstrap
        # Keep ordinary rounding; recover only an overflowing partial sum
        # whose subtraction of the current prediction can make TD finite.
        raw_td_errors = jnp.where(
            jnp.isfinite(cumulant_bootstrap),
            cumulant_bootstrap - v,
            cumulants + (bootstrap - v),
        )
        prediction_valid = jnp.isfinite(v) & ((self._gammas == 0.0) | jnp.isfinite(v_next))
        channel_valid = active & rho_valid & prediction_valid & jnp.isfinite(raw_td_errors)
        td_errors = jnp.where(channel_valid, raw_td_errors, 0.0)

        # Per-decision IS with the ratio composed into the trace:
        # z_d = rho_d * (gamma_d * lamda_d * z_d + x).
        decay = (self._gammas * self._lamdas)[:, None]  # (n_demons, 1)
        carried = jnp.where(decay == 0.0, jnp.zeros_like(state.traces), decay * state.traces)
        accumulated = carried + features[None, :]
        # A NaN cumulant withholds the current feature. The importance ratio
        # belongs to the question that was asked, so a quiet demon's trace
        # decays by gamma*lambda only (rho=0 must not wipe it).
        decayed_only = carried
        safe_rho = jnp.where(rho_valid, rho_vec, 0.0)
        proposed_traces = jnp.where(
            active[:, None],
            _skip_zero_scale(safe_rho[:, None], accumulated),
            decayed_only,
        )

        masked_delta = jnp.where(channel_valid, td_errors, 0.0)
        proposed_weights = state.weights + _finite_three_factor_step(
            cfg.step_size, masked_delta[:, None], proposed_traces
        )
        source_weights_finite = jnp.all(jnp.isfinite(state.weights))
        traces_needed = decay[:, 0] != 0.0
        traces_usable = (~traces_needed) | jnp.all(jnp.isfinite(state.traces), axis=1)
        shared_inputs_valid = (
            jnp.all(jnp.isfinite(features))
            & jnp.all(jnp.isfinite(next_features))
            & source_weights_finite
            & (state.step_count >= 0)
        )
        candidate_finite = jnp.all(jnp.isfinite(proposed_weights), axis=1) & jnp.all(
            jnp.isfinite(proposed_traces), axis=1
        )
        head_updates_applied = (
            shared_inputs_valid & channel_valid & candidate_finite & traces_usable
        )
        inactive_trace_applied = (
            shared_inputs_valid
            & ~requested
            & rho_valid
            & prediction_valid
            & candidate_finite
            & traces_usable
        )
        accepted_channels = head_updates_applied | inactive_trace_applied
        new_weights = jnp.where(head_updates_applied[:, None], proposed_weights, state.weights)
        new_traces = jnp.where(accepted_channels[:, None], proposed_traces, state.traces)
        update_applied = jnp.any(accepted_channels)
        proposed_state = StackedHordeState(
            weights=new_weights,
            traces=new_traces,
            step_count=_saturating_int32_increment(state.step_count),
        )
        new_state = jax.lax.cond(
            update_applied,
            lambda: proposed_state,
            lambda: state,
        )
        reported_td_errors = jnp.where(
            head_updates_applied,
            td_errors,
            jnp.where(
                requested,
                jnp.zeros_like(td_errors),
                jnp.full_like(td_errors, jnp.nan),
            ),
        )
        return StackedHordeUpdateResult(
            state=new_state,
            predictions=jnp.where(
                update_applied,
                jnp.where(
                    (requested & ~head_updates_applied) | ~prediction_valid,
                    jnp.zeros_like(v),
                    v,
                ),
                jnp.zeros_like(v),
            ),
            td_errors=reported_td_errors,
            head_updates_applied=head_updates_applied,
            update_applied=update_applied,
        )


def _has_trusted_array_type(value: object) -> bool:
    actual_type = type(value)
    return (
        actual_type is np.ndarray
        or issubclass(
            actual_type,
            (
                jax.Array,
                jax.core.Tracer,
                jax.ShapeDtypeStruct,
                jax.core.ShapedArray,
            ),
        )
    )


def _trusted_array(
    name: str,
    value: object,
    *,
    shape: tuple[int, ...],
    dtype: Any,
) -> Array:
    """Validate static array metadata without dispatching on hostile objects."""
    if not _has_trusted_array_type(value):
        raise TypeError(f"{name} must be a trusted array")
    trusted = cast(Array, value)
    try:
        actual_shape = tuple(trusted.shape)
        actual_dtype = np.dtype(trusted.dtype)
    except (AttributeError, TypeError, ValueError) as error:
        raise TypeError(f"{name} must expose trusted shape and dtype metadata") from error
    if actual_shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if actual_dtype != np.dtype(dtype):
        raise TypeError(f"{name} must have dtype {np.dtype(dtype)}")
    return trusted


def run_stacked_horde_scan(
    horde: StackedLinearHorde,
    state: StackedHordeState,
    features: Float[Array, "num_steps feature_dim"],
    cumulant_sources: Float[Array, "num_steps source_dim"],
    rhos: Float[Array, " num_steps"] | None = None,
) -> tuple[StackedHordeState, Float[Array, "num_steps n_demons"]]:
    """Scan the horde over transition arrays.

    ``features[t]`` and ``features[t+1]`` form each transition; the final
    row only provides a bootstrap target, so ``num_steps - 1`` updates run.

    Args:
        horde: The stacked horde.
        state: Initial state.
        features: Feature vectors per step.
        cumulant_sources: Cumulant-source vectors per transition (row ``t``
            is consumed by the ``t -> t+1`` update).
        rhos: Optional per-transition importance ratios (shared across
            demons); defaults to on-policy 1.0.

    Returns:
        ``(final_state, td_errors)`` with td_errors of shape
        ``(num_steps - 1, n_demons)``.
    """
    if type(horde) is not StackedLinearHorde:
        raise TypeError("horde must be an exact StackedLinearHorde")
    if type(state) is not StackedHordeState:
        raise TypeError("state must be an exact StackedHordeState")

    if not _has_trusted_array_type(features):
        raise TypeError("features must be a trusted array")
    try:
        features_shape = tuple(int(dim) for dim in features.shape)
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise TypeError("features must expose trusted shape metadata") from error
    if len(features_shape) != 2:
        raise ValueError("features must be rank-two")
    num_steps = features_shape[0]
    if not 2 <= num_steps <= _INT32_MAX:
        raise ValueError("features must contain between 2 and signed-int32 steps")
    _require_scan_result_resources(num_steps - 1, horde.config.n_demons)

    checked_features = _trusted_array(
        "features", features, shape=(num_steps, horde.config.feature_dim), dtype=jnp.float32
    )

    if not _has_trusted_array_type(cumulant_sources):
        raise TypeError("cumulant_sources must be a trusted array")
    try:
        sources_shape = tuple(int(dim) for dim in cumulant_sources.shape)
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise TypeError("cumulant_sources must expose trusted shape metadata") from error
    if len(sources_shape) != 2:
        raise ValueError(f"cumulant_sources must be rank-two, got shape {sources_shape}")
    if sources_shape[0] != num_steps:
        raise ValueError("features and cumulant_sources must have the same number of rows")
    max_index = max(horde.config.cumulant_indices)
    if sources_shape[-1] <= max_index:
        raise ValueError(
            f"cumulant_sources has {sources_shape[-1]} channels but "
            f"config.cumulant_indices requires index {max_index}"
        )
    checked_sources = _trusted_array(
        "cumulant_sources", cumulant_sources, shape=sources_shape, dtype=jnp.float32
    )

    if rhos is None:
        checked_rhos = jnp.ones((num_steps,), dtype=jnp.float32)
    else:
        try:
            checked_rhos = _trusted_array(
                "rhos", rhos, shape=(num_steps,), dtype=jnp.float32
            )
        except ValueError:
            raise ValueError("rhos must have shape (num_steps,)") from None

    def step_fn(
        carry: StackedHordeState,
        inputs: tuple[Array, Array, Array, Array],
    ) -> tuple[StackedHordeState, Array]:
        x, x_next, c, rho = inputs
        result = horde.update(carry, x, x_next, c, rho)
        return result.state, result.td_errors

    final_state, td_errors = jax.lax.scan(
        step_fn,
        state,
        (checked_features[:-1], checked_features[1:], checked_sources[:-1], checked_rhos[:-1]),
    )
    return final_state, td_errors
