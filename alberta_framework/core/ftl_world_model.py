# mypy: disable-error-code="call-arg"
"""Fixed-shape, lifetime-statistics world model for continual planning.

This module implements a one-dimensional LoSSE-style analogue of the sparse
online world model in Liu et al. (2025), *Continual Reinforcement Learning by
Planning with Online World Models*.  It models

``(observation_t, action_t) -> observation_{t+1} - observation_t``

with fixed random projections, soft-binned sparse features, and accumulated
ridge-regression sufficient statistics.  Each transition is predicted before
it is incorporated.  No replay buffer, task identifier, boundary signal, or
growing transition store is used.

The default ``statistics_decay=1`` retains sufficient statistics from the
entire experience stream and performs the paper's sparse active-block update.
It is not the exact global ridge minimizer at every step.  The paper's
no-regret theorem applies only without decay and under its stated assumptions.
A value below one is an explicitly forgetting, exponentially weighted variant
for genuinely changing dynamics, outside that guarantee.

The feature map has ``projection_dim * bins`` coordinates and stores exactly
``2 * projection_dim`` adjacent support slots per input.  At bin boundaries,
one slot per projection can have value zero, so there are *at most* that many
non-zero features.  The implementation stores a dense Gram matrix for clarity
and updates only the support block.  Its state shapes are fixed in time but
require quadratic memory in the configured feature dimension.  The float32
sufficient-statistic magnitudes are not bounded, so shape-bounded memory does
not by itself provide indefinite numerical precision.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import operator
from fractions import Fraction
from numbers import Real
from typing import Any, SupportsIndex, cast

import chex
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jaxtyping import Bool, Float, Int

from alberta_framework._float32 import round_real_to_float32
from alberta_framework.core._float32_scalars import validated_float32_scalar
from alberta_framework.core.update_safety import neutralize_array, select_transaction

_FLOAT32_TINY = 2.0**-126
_INT32_MAX = 2**31 - 1
_ACTUAL_INT_TYPES = frozenset(
    {
        int,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.longlong,
        np.ulonglong,
    }
)
_ACTUAL_REAL_TYPES: frozenset[type] = _ACTUAL_INT_TYPES | frozenset(
    {float, Fraction, *(np.dtype(code).type for code in ("e", "f", "d", "g"))}
)


def _has_exact_type(value: object, allowed: frozenset[type]) -> bool:
    """Match a concrete type without invoking an untrusted metaclass hook."""
    actual_type = type(value)
    return any(actual_type is allowed_type for allowed_type in allowed)


def _skip_zero_scale(scale: Array, value: Array) -> Array:
    """Skip ``0 * inf`` so a disabled error EMA replaces stale diagnostics."""
    return jnp.where(scale == 0.0, jnp.zeros_like(value), scale * value)


def _float32_array_without_complex(name: str, value: object) -> Array:
    """Narrow an array without silently discarding an imaginary component."""
    array = jnp.asarray(value)
    if jnp.issubdtype(array.dtype, jnp.complexfloating):
        raise ValueError(f"{name} must not have a complex dtype")
    return jnp.asarray(array, dtype=jnp.float32)


def _vector_without_complex(
    name: str,
    value: object,
    dim: int,
    *,
    allow_scalar: bool = False,
) -> Array:
    """Validate a 1D transition vector without silently flattening higher-rank arrays."""
    array = _float32_array_without_complex(name, value)
    if array.shape == (dim,):
        return array
    if allow_scalar and dim == 1 and array.shape == ():
        return array.reshape((1,))
    raise ValueError(f"{name} must have shape ({dim},)")


def _require_int32(name: str, value: object, *, minimum: int, maximum: int = _INT32_MAX) -> int:
    if not _has_exact_type(value, _ACTUAL_INT_TYPES):
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    canonical = operator.index(cast(SupportsIndex, value))
    if not minimum <= canonical <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return canonical


def _finite_positive_normal_float32(name: str, value: object) -> float:
    """Return a concrete real after validation in the model's execution dtype."""
    message = f"{name} must be a finite positive normal float32"
    actual_type = type(value)
    preserve_builtin_payload = actual_type is int or actual_type is float
    if actual_type is bool or not _has_exact_type(value, _ACTUAL_REAL_TYPES):
        raise ValueError(message)
    try:
        narrowed = round_real_to_float32(value)
    except Exception as exc:
        raise ValueError(message) from exc
    if not math.isfinite(narrowed) or narrowed < _FLOAT32_TINY:
        raise ValueError(message)
    if preserve_builtin_payload:
        concrete = float(cast(Real, value))
        if round_real_to_float32(cast(Real, concrete)) == narrowed:
            return concrete
    return narrowed


def _configured_state_nbytes(
    *,
    observation_dim: int,
    input_dim: int,
    projection_dim: int,
    feature_dim: int,
) -> int:
    """Return the exact persistent-array size without allocating it."""
    float_count = (
        projection_dim * input_dim
        + feature_dim * feature_dim
        + 2 * feature_dim * observation_dim
        + 1
    )
    # Every configured array is float32 except one int32 step counter.
    return 4 * (float_count + 1)


def _preflight_update_working_set(
    *,
    projection_dim: int,
    input_dim: int,
    feature_dim: int,
    observation_dim: int,
    action_dim: int,
) -> None:
    """Reject the complete named logical update buffers before allocation."""

    active_dim = 2 * projection_dim
    update_scalars = (
        projection_dim * input_dim  # fixed projection bank
        + 2 * feature_dim * feature_dim  # stored and proposed Grams
        + 4 * feature_dim * observation_dim  # stored/proposed cross and weights
        + feature_dim  # dense sparse-feature materialization
        # Sparse outer product, active Gram, ridge identity, and ridge system.
        + 4 * active_dim * active_dim
        # Prediction gather plus active cross, gathers/products, RHS, and solve.
        + 8 * active_dim * observation_dim
        + active_dim * feature_dim  # selected Gram rows used by the dense product
        + 2 * active_dim  # sparse indices and values
        + input_dim  # concatenated observation-action input
        # Projection, bin location/lower/fraction/offset/index, and complement
        # vectors retained while the final sparse indices and values form.
        + 8 * projection_dim
        + 6 * observation_dim  # observation/prediction/target/error vectors
        + action_dim
        + 8  # scalar statistics, counters, and update outputs
    )
    if 4 * update_scalars > _INT32_MAX:
        raise ValueError(
            "sparse FTL update working set byte count must fit signed int32"
        )


_SPARSE_FTL_CONFIG_FIELDS: frozenset[str] = frozenset(
    {
        "type",
        "observation_dim",
        "action_dim",
        "projection_dim",
        "bins",
        "ridge",
        "statistics_decay",
        "prediction_clip",
        "error_decay",
    }
)
_SPARSE_FTL_MODEL_FIELDS: frozenset[str] = frozenset({"type", "config"})


def _require_payload(
    payload: object,
    *,
    name: str,
    fields: frozenset[str],
) -> dict[str, Any]:
    if type(payload) is not dict:
        raise ValueError(f"{name} must be an exact dict")
    data = cast(dict[object, Any], payload)
    if any(type(key) is not str for key in data):
        raise ValueError(f"{name} keys must be exact strings")
    if set(data) != fields:
        raise ValueError(f"{name} fields do not match the serialized schema")
    return dict(cast(dict[str, Any], data))


@dataclasses.dataclass(frozen=True)
class SparseFTLWorldModelConfig:
    """Configuration for :class:`SparseFTLWorldModel`.

    Args:
        observation_dim: Flat state/observation dimension.
        action_dim: Flat action-vector dimension. Discrete callers should pass
            a one-hot action vector.
        projection_dim: Number of fixed random scalar projections.
        bins: Soft bins per projection; two adjacent support slots are stored.
        ridge: Positive diagonal ridge coefficient in each local solve.
        statistics_decay: Sufficient-statistic retention. ``1`` is the
            lifetime-statistics, no-decay active-block variant; values below
            one exponentially forget old dynamics.
        prediction_clip: Absolute bound on each predicted state delta.
        error_decay: EMA decay for prequential squared prediction error.
    """

    observation_dim: int
    action_dim: int
    projection_dim: int = 32
    bins: int = 7
    ridge: float = 0.01
    statistics_decay: float = 1.0
    prediction_clip: float = 10.0
    error_decay: float = 0.99

    def __post_init__(self) -> None:
        """Validate all static dimensions and numerical parameters."""
        observation_dim = _require_int32("observation_dim", self.observation_dim, minimum=1)
        action_dim = _require_int32("action_dim", self.action_dim, minimum=1)
        projection_dim = _require_int32("projection_dim", self.projection_dim, minimum=1)
        bins = _require_int32("bins", self.bins, minimum=2)
        input_dim = observation_dim + action_dim
        feature_dim = projection_dim * bins
        state_nbytes = _configured_state_nbytes(
            observation_dim=observation_dim,
            input_dim=input_dim,
            projection_dim=projection_dim,
            feature_dim=feature_dim,
        )
        derived_dimensions = (
            ("input_dim", input_dim),
            ("feature_dim", feature_dim),
            ("state_nbytes", state_nbytes),
        )
        for name, value in derived_dimensions:
            if value > _INT32_MAX:
                raise ValueError(f"derived {name} must be at most {_INT32_MAX}, got {value}")
        object.__setattr__(
            self,
            "observation_dim",
            observation_dim,
        )
        object.__setattr__(
            self,
            "action_dim",
            action_dim,
        )
        object.__setattr__(
            self,
            "projection_dim",
            projection_dim,
        )
        object.__setattr__(
            self,
            "bins",
            bins,
        )
        ridge = _finite_positive_normal_float32("ridge", self.ridge)
        statistics_decay = validated_float32_scalar(
            "statistics_decay",
            self.statistics_decay,
            positive=True,
            upper=1.0,
            upper_inclusive=True,
        )
        prediction_clip = _finite_positive_normal_float32(
            "prediction_clip",
            self.prediction_clip,
        )
        error_decay = validated_float32_scalar(
            "error_decay",
            self.error_decay,
            lower=0.0,
            upper=1.0,
            upper_inclusive=False,
        )
        object.__setattr__(self, "ridge", ridge)
        object.__setattr__(self, "statistics_decay", statistics_decay)
        object.__setattr__(self, "prediction_clip", prediction_clip)
        object.__setattr__(self, "error_decay", error_decay)

    @property
    def input_dim(self) -> int:
        """Concatenated observation-action dimension."""
        return self.observation_dim + self.action_dim

    @property
    def feature_dim(self) -> int:
        """Total soft-binned feature dimension."""
        return self.projection_dim * self.bins

    @property
    def active_feature_count(self) -> int:
        """Fixed support-block width; boundary entries can have value zero."""
        return 2 * self.projection_dim

    def to_config(self) -> dict[str, Any]:
        """Return a JSON-compatible configuration."""
        payload = dataclasses.asdict(self)
        payload["type"] = type(self).__name__
        return payload

    @classmethod
    def from_config(cls, config: object) -> SparseFTLWorldModelConfig:
        """Reconstruct a configuration from :meth:`to_config`."""
        payload = _require_payload(
            config,
            name="SparseFTLWorldModelConfig payload",
            fields=_SPARSE_FTL_CONFIG_FIELDS,
        )
        if type(payload["type"]) is not str or payload["type"] != "SparseFTLWorldModelConfig":
            raise ValueError(
                "SparseFTLWorldModelConfig payload type must be 'SparseFTLWorldModelConfig'"
            )
        payload.pop("type")
        return cls(**payload)


@chex.dataclass(frozen=True)
class SparseFeatures:
    """Sparse soft-binned feature representation of one input."""

    indices: Int[Array, " active_features"]
    values: Float[Array, " active_features"]
    dense: Float[Array, " feature_dim"]


@chex.dataclass(frozen=True)
class SparseFTLWorldModelState:
    """Fixed-size sufficient statistics and weights."""

    projection: Float[Array, "projection_dim input_dim"]
    gram: Float[Array, "feature_dim feature_dim"]
    cross: Float[Array, "feature_dim observation_dim"]
    weights: Float[Array, "feature_dim observation_dim"]
    prediction_error_ema: Float[Array, ""]
    step_count: Int[Array, ""]


@chex.dataclass(frozen=True)
class SparseFTLWorldModelPrediction:
    """One action-conditioned state prediction."""

    delta: Float[Array, " observation_dim"]
    next_observation: Float[Array, " observation_dim"]
    features: SparseFeatures


@chex.dataclass(frozen=True)
class SparseFTLWorldModelUpdateResult:
    """Predict-before-update diagnostics and updated state.

    ``update_applied`` is False when the transition was rejected: a
    non-finite observation, action, or next observation, or a source state
    whose sufficient statistics are already non-finite. In that case the
    returned state is the unchanged source state and every reported
    diagnostic is neutralized to zero.
    """

    state: SparseFTLWorldModelState
    prediction: SparseFTLWorldModelPrediction
    target_delta: Float[Array, " observation_dim"]
    error: Float[Array, " observation_dim"]
    squared_error: Float[Array, ""]
    update_applied: Bool[Array, ""]


@chex.dataclass(frozen=True)
class SparseFTLWorldModelLearningResult:
    """Outputs of an uninterrupted scan over transitions."""

    state: SparseFTLWorldModelState
    predicted_next_observations: Float[Array, "num_steps observation_dim"]
    target_deltas: Float[Array, "num_steps observation_dim"]
    errors: Float[Array, "num_steps observation_dim"]
    squared_errors: Float[Array, " num_steps"]


class SparseFTLWorldModel:
    """One-dimensional sparse active-block ridge model with lifetime statistics."""

    def __init__(self, config: SparseFTLWorldModelConfig):
        if type(config) is not SparseFTLWorldModelConfig:
            raise TypeError("config must be an exact SparseFTLWorldModelConfig")
        # Re-run the config contract on the stored fields: a frozen dataclass
        # can still be torn after construction (e.g. via
        # ``object.__setattr__``), and a sub-minimum bin count, a non-finite
        # ridge, or an out-of-domain decay must fail here by name instead of
        # sizing state or entering the local solves unchecked.  The rebuilt
        # config is also the canonicalized one this model retains.
        config = SparseFTLWorldModelConfig(
            observation_dim=config.observation_dim,
            action_dim=config.action_dim,
            projection_dim=config.projection_dim,
            bins=config.bins,
            ridge=config.ridge,
            statistics_decay=config.statistics_decay,
            prediction_clip=config.prediction_clip,
            error_decay=config.error_decay,
        )
        self._config = config

    @property
    def config(self) -> SparseFTLWorldModelConfig:
        """Static model configuration."""
        return self._config

    @property
    def state_nbytes(self) -> int:
        """Configured serialized array size, independent of lifetime."""
        cfg = self._config
        return _configured_state_nbytes(
            observation_dim=cfg.observation_dim,
            input_dim=cfg.input_dim,
            projection_dim=cfg.projection_dim,
            feature_dim=cfg.feature_dim,
        )

    def to_config(self) -> dict[str, Any]:
        """Serialize model type and static configuration."""
        return {
            "type": type(self).__name__,
            "config": self._config.to_config(),
        }

    @classmethod
    def from_config(cls, config: object) -> SparseFTLWorldModel:
        """Reconstruct from :meth:`to_config`."""
        payload = _require_payload(
            config,
            name="SparseFTLWorldModel payload",
            fields=_SPARSE_FTL_MODEL_FIELDS,
        )
        if type(payload["type"]) is not str or payload["type"] != "SparseFTLWorldModel":
            raise ValueError("SparseFTLWorldModel payload type must be 'SparseFTLWorldModel'")
        if type(payload["config"]) is not dict:
            raise ValueError("SparseFTLWorldModel config payload must be an exact dict")
        return cls(SparseFTLWorldModelConfig.from_config(payload["config"]))

    def init(self, key: Array) -> SparseFTLWorldModelState:
        """Initialize fixed projections and zero sufficient statistics."""
        cfg = self._config
        _preflight_update_working_set(
            projection_dim=cfg.projection_dim,
            input_dim=cfg.input_dim,
            feature_dim=cfg.feature_dim,
            observation_dim=cfg.observation_dim,
            action_dim=cfg.action_dim,
        )
        projection = jr.normal(
            key,
            (cfg.projection_dim, cfg.input_dim),
            dtype=jnp.float32,
        ) / jnp.sqrt(jnp.asarray(cfg.input_dim, dtype=jnp.float32))
        return SparseFTLWorldModelState(
            projection=projection,
            gram=jnp.zeros((cfg.feature_dim, cfg.feature_dim), dtype=jnp.float32),
            cross=jnp.zeros(
                (cfg.feature_dim, cfg.observation_dim),
                dtype=jnp.float32,
            ),
            weights=jnp.zeros(
                (cfg.feature_dim, cfg.observation_dim),
                dtype=jnp.float32,
            ),
            prediction_error_ema=jnp.array(0.0, dtype=jnp.float32),
            step_count=jnp.array(0, dtype=jnp.int32),
        )

    def _input(self, observation: Array, action: Array) -> Array:
        cfg = self._config
        obs = _vector_without_complex("observation", observation, cfg.observation_dim)
        act = _vector_without_complex(
            "action", action, cfg.action_dim, allow_scalar=True
        )
        return jnp.concatenate((obs, act))

    @functools.partial(jax.jit, static_argnums=(0,))
    def sparse_features(
        self,
        state: SparseFTLWorldModelState,
        observation: Array,
        action: Array,
    ) -> SparseFeatures:
        """Project and softly bin an observation-action pair."""
        cfg = self._config
        projected = jax.nn.sigmoid(state.projection @ self._input(observation, action))
        location = (cfg.bins - 1) * projected
        lower = jnp.clip(
            jnp.floor(location).astype(jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(cfg.bins - 2, dtype=jnp.int32),
        )
        fraction = location - lower.astype(jnp.float32)
        offsets = jnp.arange(cfg.projection_dim, dtype=jnp.int32) * cfg.bins
        lower_indices = offsets + lower
        upper_indices = lower_indices + 1
        indices = jnp.stack((lower_indices, upper_indices), axis=1).reshape((-1,))
        values = jnp.stack((1.0 - fraction, fraction), axis=1).reshape((-1,))
        dense = jnp.zeros((cfg.feature_dim,), dtype=jnp.float32).at[indices].add(values)
        return SparseFeatures(indices=indices, values=values, dense=dense)

    @functools.partial(jax.jit, static_argnums=(0,))
    def predict(
        self,
        state: SparseFTLWorldModelState,
        observation: Array,
        action: Array,
    ) -> SparseFTLWorldModelPrediction:
        """Predict the next observation without changing model state."""
        cfg = self._config
        obs = _vector_without_complex("observation", observation, cfg.observation_dim)
        features = self.sparse_features(state, obs, action)
        weighted_support = _skip_zero_scale(
            features.values[:, None],
            state.weights[features.indices],
        )
        delta = jnp.clip(
            jnp.sum(weighted_support, axis=0),
            -cfg.prediction_clip,
            cfg.prediction_clip,
        )
        return SparseFTLWorldModelPrediction(
            delta=delta,
            next_observation=obs + delta,
            features=features,
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def update(
        self,
        state: SparseFTLWorldModelState,
        observation: Array,
        action: Array,
        next_observation: Array,
    ) -> SparseFTLWorldModelUpdateResult:
        """Predict, then incorporate exactly one real transition.

        A non-finite observation, action, or next observation — or a source
        state whose sufficient statistics are already non-finite — rejects
        the transition: the state is returned unchanged, the reported
        diagnostics are neutralized to zero, and ``update_applied`` is
        False. The error EMA is a repairable diagnostic, so its own
        finiteness is not a rejection condition (``error_decay=0`` replaces
        an infinite prior EMA with the new squared error).
        """
        cfg = self._config
        obs = _vector_without_complex("observation", observation, cfg.observation_dim)
        act = _vector_without_complex(
            "action", action, cfg.action_dim, allow_scalar=True
        )
        next_obs = _vector_without_complex(
            "next_observation", next_observation, cfg.observation_dim
        )
        inputs_valid = (
            jnp.all(jnp.isfinite(obs))
            & jnp.all(jnp.isfinite(act))
            & jnp.all(jnp.isfinite(next_obs))
        )
        source_valid = (
            jnp.all(jnp.isfinite(state.projection))
            & jnp.all(jnp.isfinite(state.gram))
            & jnp.all(jnp.isfinite(state.cross))
            & jnp.all(jnp.isfinite(state.weights))
        )
        prediction = self.predict(state, obs, act)
        target_delta = next_obs - obs
        error = target_delta - prediction.delta
        squared_components = error**2
        squared_error = jnp.mean(squared_components)
        # Recover reduction or single-component square overflow when the mean fits float32.
        finite_components = jnp.all(jnp.isfinite(squared_components))
        bounded_mean = jnp.where(
            finite_components,
            jnp.sum(squared_components / cfg.observation_dim),
            jnp.sum(
                (
                    error
                    / jnp.sqrt(jnp.asarray(cfg.observation_dim, dtype=jnp.float32))
                )
                ** 2
            ),
        )
        recover = jnp.isinf(squared_error) & jnp.all(jnp.isfinite(error))
        squared_error = jnp.where(recover, bounded_mean, squared_error)

        decay = jnp.asarray(cfg.statistics_decay, dtype=jnp.float32)
        gram = decay * state.gram
        cross = decay * state.cross
        indices = prediction.features.indices
        values = prediction.features.values
        gram = gram.at[indices[:, None], indices[None, :]].add(values[:, None] * values[None, :])
        cross = cross.at[indices].add(
            _skip_zero_scale(values[:, None], target_delta[None, :])
        )

        # Exact minimizer for the active block with all inactive weights held
        # at their previous values:
        #   W_s = (A_ss + ridge I)^-1 (B_s - A_s,bar W_bar).
        active_gram = gram[indices[:, None], indices[None, :]]
        active_cross = cross[indices]
        all_contribution = gram[indices] @ state.weights
        inactive_contribution = all_contribution - active_gram @ state.weights[indices]
        system = active_gram + cfg.ridge * jnp.eye(
            cfg.active_feature_count,
            dtype=jnp.float32,
        )
        active_weights = jnp.linalg.solve(
            system,
            active_cross - inactive_contribution,
        )
        weights = state.weights.at[indices].set(active_weights)

        first = state.step_count == 0
        error_ema = jnp.where(
            first,
            squared_error,
            _skip_zero_scale(
                jnp.asarray(cfg.error_decay, dtype=jnp.float32),
                state.prediction_error_ema,
            )
            + (1.0 - cfg.error_decay) * squared_error,
        )
        max_step_count = jnp.array(2_147_483_647, dtype=jnp.int32)
        next_step_count = jnp.minimum(
            state.step_count, max_step_count - jnp.array(1, jnp.int32)
        ) + jnp.array(1, dtype=jnp.int32)
        new_state = SparseFTLWorldModelState(
            projection=state.projection,
            gram=gram,
            cross=cross,
            weights=weights,
            prediction_error_ema=error_ema,
            step_count=next_step_count,
        )
        update_applied = inputs_valid & source_valid
        return SparseFTLWorldModelUpdateResult(
            state=select_transaction(update_applied, new_state, state),
            prediction=jax.tree.map(
                lambda leaf: neutralize_array(update_applied, leaf),
                prediction,
            ),
            target_delta=neutralize_array(update_applied, target_delta),
            error=neutralize_array(update_applied, error),
            squared_error=neutralize_array(update_applied, squared_error),
            update_applied=update_applied,
        )


def _require_scan_array_metadata(name: str, array: object) -> tuple[int, ...]:
    actual_type = type(array)
    if not (
        actual_type is np.ndarray
        or issubclass(actual_type, jax.Array)
        or issubclass(actual_type, jax.core.Tracer)
    ):
        raise TypeError(f"{name} must be a trusted array")
    try:
        shape = tuple(int(dim) for dim in array.shape)  # type: ignore[attr-defined]
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise TypeError(f"{name} must expose trusted shape metadata") from error
    return shape


def _require_scan_resource(num_steps: int, observation_dim: int) -> None:
    output_scalars = num_steps * (3 * observation_dim + 1)
    if output_scalars > _INT32_MAX or 4 * output_scalars > _INT32_MAX:
        raise ValueError("sparse FTL world model scan result bytes must fit signed int32")


def run_sparse_ftl_world_model(
    model: SparseFTLWorldModel,
    state: SparseFTLWorldModelState,
    observations: Array,
    actions: Array,
    next_observations: Array,
) -> SparseFTLWorldModelLearningResult:
    """Run one uninterrupted, predict-before-update transition stream."""
    if type(model) is not SparseFTLWorldModel:
        raise TypeError("model must be an exact SparseFTLWorldModel")
    if type(state) is not SparseFTLWorldModelState:
        raise TypeError("state must be an exact SparseFTLWorldModelState")

    obs_shape = _require_scan_array_metadata("observations", observations)
    if len(obs_shape) != 2 or obs_shape[1] != model.config.observation_dim:
        raise ValueError(
            f"observations must have shape (num_steps, {model.config.observation_dim})"
        )
    num_steps = _require_int32("scan sequence length", obs_shape[0], minimum=1)

    next_obs_shape = _require_scan_array_metadata("next_observations", next_observations)
    if next_obs_shape != (num_steps, model.config.observation_dim):
        raise ValueError(
            f"next_observations must have shape ({num_steps}, {model.config.observation_dim})"
        )

    act_shape = _require_scan_array_metadata("actions", actions)
    expected_act_shape = (
        (num_steps,)
        if model.config.action_dim == 1 and len(act_shape) == 1
        else (num_steps, model.config.action_dim)
    )
    if act_shape != expected_act_shape:
        raise ValueError(
            f"actions must have shape ({num_steps},) or ({num_steps}, {model.config.action_dim})"
        )

    _require_scan_resource(num_steps, model.config.observation_dim)

    obs_array = _float32_array_without_complex("observations", observations)
    next_obs_array = _float32_array_without_complex("next_observations", next_observations)
    act_array = _float32_array_without_complex("actions", actions)

    def step_fn(
        carry: SparseFTLWorldModelState,
        transition: tuple[Array, Array, Array],
    ) -> tuple[SparseFTLWorldModelState, tuple[Array, ...]]:
        observation, action, next_observation = transition
        result = model.update(carry, observation, action, next_observation)
        return result.state, (
            result.prediction.next_observation,
            result.target_delta,
            result.error,
            result.squared_error,
        )

    final_state, outputs = jax.lax.scan(
        step_fn,
        state,
        (obs_array, act_array, next_obs_array),
    )
    predictions, targets, errors, squared_errors = outputs
    return SparseFTLWorldModelLearningResult(
        state=final_state,
        predicted_next_observations=predictions,
        target_deltas=targets,
        errors=errors,
        squared_errors=squared_errors,
    )


__all__ = [
    "SparseFTLWorldModel",
    "SparseFTLWorldModelConfig",
    "SparseFTLWorldModelLearningResult",
    "SparseFTLWorldModelPrediction",
    "SparseFTLWorldModelState",
    "SparseFTLWorldModelUpdateResult",
    "SparseFeatures",
    "run_sparse_ftl_world_model",
]
