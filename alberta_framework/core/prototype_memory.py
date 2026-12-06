# mypy: disable-error-code="call-arg,name-defined"
"""Fixed-budget JAX prototype memory for Step 2 retention.

An online nearest-prototype classifier (cf. learning vector quantization,
Kohonen 1990; nearest-class-mean classification, Mensink et al. 2013): each
class owns a fixed number of prototype slots, a matched prototype is
EMA-updated toward the observation, and a sufficiently novel observation
claims an empty slot or recycles the least-used/oldest one (a fixed-budget,
distance-only variant of the allocation rule in Platt 1991).  Prediction is a
softmax over nearest-prototype class logits.

The budget is static, every step can update the memory, and the state is a
JAX PyTree, so the learner runs under ``jax.lax.scan``.  It is the core of
the packaged Step 2 retained-view memory
(:func:`alberta_framework.steps.step2.make_step2_memory_learner`).
"""

from __future__ import annotations

import functools
import operator
from collections.abc import Mapping
from typing import Any, SupportsIndex, cast

import chex
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import Bool, Float, Int

from alberta_framework.core._float32_scalars import validated_float32_scalar
from alberta_framework.core.update_safety import (
    floating_tree_is_finite,
    neutralize_array,
    select_transaction,
)

_INT32_MAX: int = 2**31 - 1
_FLOAT32_MIN_NORMAL: float = float.fromhex("0x1.0p-126")
_ACTUAL_INT_TYPES: tuple[type, ...] = (int, *(np.dtype(code).type for code in "bBhHiIlLqQpP"))


def _require_unit_interval(name: str, value: object) -> float:
    return validated_float32_scalar(name, value, lower=0.0, upper=1.0)


def _require_half_open_unit_interval(name: str, value: object) -> float:
    return validated_float32_scalar(
        name,
        value,
        positive=True,
        upper=1.0,
    )


def _require_nonnegative_real(name: str, value: object) -> float:
    return validated_float32_scalar(name, value, lower=0.0)


def _require_positive_normal_real(name: str, value: object) -> float:
    return validated_float32_scalar(name, value, lower=_FLOAT32_MIN_NORMAL)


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
            raise ValueError(f"{name} must be positive")
        if minimum == 0:
            raise ValueError(f"{name} must be non-negative")
        raise ValueError(f"{name} must be >= {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return number


def _require_float32_resource(
    name: str,
    *,
    vector_scalars: int,
    fixed_scalars: int = 0,
) -> None:
    total_scalars = vector_scalars + fixed_scalars
    if total_scalars > _INT32_MAX:
        raise ValueError(f"{name} scalar count must fit signed int32")
    if 4 * total_scalars > _INT32_MAX:
        raise ValueError(f"{name} byte count must fit signed int32")


def _require_sequence_resource(
    name: str,
    *,
    float32_scalars: int,
    bool_scalars: int,
) -> None:
    if float32_scalars + bool_scalars > _INT32_MAX:
        raise ValueError(f"{name} scalar count must fit signed int32")
    if 4 * float32_scalars + bool_scalars > _INT32_MAX:
        raise ValueError(f"{name} byte count must fit signed int32")


def _prototype_resource_counts(
    feature_dim: int,
    n_classes: int,
    slots_per_class: int,
) -> tuple[int, int, int]:
    """Return backend-independent logical state/query/update scalar bounds.

    Operands and results are counted separately instead of relying on XLA
    fusion or donation.  Every value is a four-byte float32/int32-equivalent.
    """
    slots = n_classes * slots_per_class
    means = slots * feature_dim
    state = means + 2 * slots + 1
    query = state + feature_dim + 2 * means + 3 * slots + 6 * n_classes + 2
    update = (
        query
        + 2 * state
        + 3 * n_classes
        + 2 * slots_per_class * feature_dim
        + 6 * slots_per_class
        + 3 * feature_dim
        + 38
    )
    return state, query, update


def _require_array(
    value: Any,
    *,
    name: str,
    shape: tuple[int, ...],
    dtype: Any,
) -> None:
    try:
        actual_shape = tuple(value.shape)
        actual_dtype = jnp.dtype(value.dtype)
    except Exception as error:
        raise TypeError(f"{name} must be an array with shape and dtype metadata") from error

    if actual_shape != shape:
        raise ValueError(f"{name} has an invalid shape")
    expected_dtype = jnp.dtype(dtype)
    if actual_dtype != expected_dtype:
        raise TypeError(f"{name} has an invalid dtype")


def _read_mapping(name: str, value: object) -> dict[str, Any]:
    """Read a genuine Mapping while normalizing hostile implementation hooks."""
    if not issubclass(type(value), Mapping):
        raise ValueError(f"{name} must be a mapping")
    try:
        return dict(cast(Mapping[str, Any], value))
    except Exception as error:
        raise ValueError(f"{name} mapping could not be read") from error


def _saturating_increment(value: Array) -> Array:
    one = jnp.asarray(1, dtype=jnp.int32)
    return jnp.minimum(value, jnp.asarray(_INT32_MAX - 1, dtype=jnp.int32)) + one


@chex.dataclass(frozen=True)
class PrototypeMemoryConfig:
    """Configuration for :class:`PrototypeMemoryLearner`.

    Args:
        feature_dim: Observation dimensionality.
        n_classes: Number of one-hot classes.
        slots_per_class: Fixed prototype budget for each class.
        update_rate: EMA rate for updating a matched prototype.
        novelty_threshold: Mean-squared-distance threshold for allocating a
            new prototype instead of updating the nearest existing one.
        bandwidth: Distance-to-logit bandwidth for softmax prediction.

    ``novelty_threshold`` and ``bandwidth`` are both in units of *mean
    per-dimension* squared distance, so they are insensitive to
    ``feature_dim`` but scale with the square of the input magnitude. The
    defaults are the development-selected Step 2 MNIST-pixel calibration
    (:class:`~alberta_framework.steps.step2.Step2MemoryConfig` uses the same
    values); retune them for features on a different scale.
    """

    feature_dim: int
    n_classes: int
    slots_per_class: int = 20
    update_rate: float = 0.3
    novelty_threshold: float = 0.08
    bandwidth: float = 0.01

    def __post_init__(self) -> None:
        """Validate and canonicalize configuration."""
        _validate_config(self)

    def to_config(self) -> dict[str, Any]:
        """Serialize to a plain dictionary."""
        return {
            "type": "PrototypeMemoryConfig",
            "feature_dim": self.feature_dim,
            "n_classes": self.n_classes,
            "slots_per_class": self.slots_per_class,
            "update_rate": self.update_rate,
            "novelty_threshold": self.novelty_threshold,
            "bandwidth": self.bandwidth,
        }

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> PrototypeMemoryConfig:
        """Reconstruct from :meth:`to_config` output."""
        payload = _read_mapping("PrototypeMemoryConfig payload", config)
        payload.pop("type", None)
        try:
            return cls(**payload)
        except ValueError:
            raise
        except Exception as error:
            raise ValueError("serialized PrototypeMemoryConfig is invalid") from error


@chex.dataclass(frozen=True)
class PrototypeMemoryState:
    """State for :class:`PrototypeMemoryLearner`."""

    means: Float[Array, "n_classes slots_per_class feature_dim"]
    counts: Int[Array, "n_classes slots_per_class"]
    last_update: Array
    step_count: Array


@chex.dataclass(frozen=True)
class PrototypeMemoryUpdateResult:
    """Result of one prototype-memory update."""

    state: PrototypeMemoryState
    predictions: Float[Array, " n_classes"]
    errors: Float[Array, " n_classes"]
    metrics: Float[Array, " 6"]
    update_applied: Bool[Array, ""]


@chex.dataclass(frozen=True)
class PrototypeMemoryLearningResult:
    """Result from :func:`run_prototype_memory_arrays`."""

    state: PrototypeMemoryState
    predictions: Float[Array, "steps n_classes"]
    metrics: Float[Array, "steps 6"]
    updates_applied: Bool[Array, " steps"]


def _validate_config(config: PrototypeMemoryConfig) -> None:
    feature_dim = _require_int(
        "feature_dim", config.feature_dim, minimum=1, maximum=_INT32_MAX
    )
    n_classes = _require_int(
        "n_classes", config.n_classes, minimum=2, maximum=_INT32_MAX
    )
    slots_per_class = _require_int(
        "slots_per_class", config.slots_per_class, minimum=1, maximum=_INT32_MAX
    )
    update_rate = _require_half_open_unit_interval("update_rate", config.update_rate)
    novelty_threshold = _require_nonnegative_real(
        "novelty_threshold", config.novelty_threshold
    )
    bandwidth = _require_positive_normal_real("bandwidth", config.bandwidth)
    object.__setattr__(config, "feature_dim", feature_dim)
    object.__setattr__(config, "n_classes", n_classes)
    object.__setattr__(config, "slots_per_class", slots_per_class)
    object.__setattr__(config, "update_rate", update_rate)
    object.__setattr__(config, "novelty_threshold", novelty_threshold)
    object.__setattr__(config, "bandwidth", bandwidth)
    if n_classes * slots_per_class > _INT32_MAX:
        raise ValueError("PrototypeMemoryConfig dimensions must fit signed int32")
    if n_classes * slots_per_class * feature_dim > _INT32_MAX:
        raise ValueError("PrototypeMemoryConfig dimensions must fit signed int32")
    state_scalars, query_scalars, update_scalars = _prototype_resource_counts(
        feature_dim, n_classes, slots_per_class
    )
    _require_float32_resource("PrototypeMemoryConfig state", vector_scalars=state_scalars)
    _require_float32_resource("PrototypeMemoryConfig query", vector_scalars=query_scalars)
    _require_float32_resource("PrototypeMemoryConfig update", vector_scalars=update_scalars)


def _softmax(logits: Array) -> Array:
    shifted = logits - jnp.max(logits)
    exp = jnp.exp(shifted)
    return exp / jnp.maximum(jnp.sum(exp), 1e-12)


def _weighted_square(scale: Array, value: Array) -> Array:
    """Return ``scale * value**2`` when the weighted square is representable.

    A finite square keeps the direct product. The mantissa split applies the
    scale before the overflowed square, and only replaces that product.
    """
    direct = scale * (value * value)
    value_mantissa, value_exponent = jnp.frexp(value)
    scale_mantissa, scale_exponent = jnp.frexp(scale)
    recovered = jnp.ldexp(
        scale_mantissa * (value_mantissa * value_mantissa),
        scale_exponent + value_exponent + value_exponent,
    )
    return jnp.where(jnp.isfinite(direct) | ~jnp.isfinite(recovered), direct, recovered)


def _mean_squared_distance(diffs: Array, feature_dim: int) -> Array:
    """Mean of squared components, including a representable scaled sum.

    Finite squares keep ``jnp.mean``. A finite-component reduction that
    overflows is divided by ``feature_dim`` first, as before. A component
    square that overflows is scaled by ``1 / feature_dim`` on its mantissa
    and replaces the mean only when that sum is finite.
    """
    squared = diffs * diffs
    ordinary = jnp.mean(squared, axis=-1)
    components_finite = jnp.all(jnp.isfinite(squared), axis=-1)
    divided = jnp.sum(squared / feature_dim, axis=-1)
    ordinary = jnp.where(components_finite & ~jnp.isfinite(ordinary), divided, ordinary)
    scale = jnp.asarray(1.0, dtype=jnp.float32) / jnp.asarray(feature_dim, dtype=jnp.float32)
    recovered = jnp.sum(_weighted_square(scale, diffs), axis=-1)
    return jnp.where(jnp.isfinite(ordinary) | ~jnp.isfinite(recovered), ordinary, recovered)


class PrototypeMemoryLearner:
    """Fixed-budget multi-prototype classifier.

    The learner assumes one-hot classification targets.  Non-finite or
    non-simplex targets are ignored by the memory update but still produce a
    prediction and metrics.  This keeps the learner safe in mixed-head streams.
    """

    def __init__(self, config: PrototypeMemoryConfig):
        _validate_config(config)
        self._config = config

    @property
    def config(self) -> PrototypeMemoryConfig:
        """Learner configuration."""
        return self._config

    def to_config(self) -> dict[str, Any]:
        """Serialize the learner configuration."""
        return {
            "type": "PrototypeMemoryLearner",
            "config": self._config.to_config(),
        }

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> PrototypeMemoryLearner:
        """Reconstruct a learner from :meth:`to_config` output."""
        payload = _read_mapping("PrototypeMemoryLearner payload", config)
        inner = payload.get("config")
        if not issubclass(type(inner), Mapping):
            raise ValueError("PrototypeMemoryLearner config must be a mapping")
        return cls(PrototypeMemoryConfig.from_config(cast(Mapping[str, Any], inner)))

    def _validate_state_static_contract(self, state: PrototypeMemoryState) -> None:
        """Reject malformed adopted state before any traced computation."""
        if type(state) is not PrototypeMemoryState:
            raise TypeError("state must be a PrototypeMemoryState")
        cfg = self._config
        slot_shape = (cfg.n_classes, cfg.slots_per_class)
        _require_array(
            state.means,
            name="state.means",
            shape=(*slot_shape, cfg.feature_dim),
            dtype=jnp.float32,
        )
        _require_array(
            state.counts,
            name="state.counts",
            shape=slot_shape,
            dtype=jnp.int32,
        )
        _require_array(
            state.last_update,
            name="state.last_update",
            shape=slot_shape,
            dtype=jnp.int32,
        )
        _require_array(
            state.step_count,
            name="state.step_count",
            shape=(),
            dtype=jnp.int32,
        )

    @staticmethod
    def _state_is_valid(state: PrototypeMemoryState) -> Bool[Array, ""]:
        return (
            floating_tree_is_finite(state)
            & jnp.all(state.counts >= 0.0)
            & jnp.all(state.last_update >= 0)
            & (state.step_count >= 0)
            & jnp.all(state.last_update <= state.step_count)
        )

    def init(self) -> PrototypeMemoryState:
        """Create an empty fixed-budget memory."""
        c = self._config
        return PrototypeMemoryState(
            means=jnp.zeros(
                (c.n_classes, c.slots_per_class, c.feature_dim),
                dtype=jnp.float32,
            ),
            counts=jnp.zeros((c.n_classes, c.slots_per_class), dtype=jnp.int32),
            last_update=jnp.zeros((c.n_classes, c.slots_per_class), dtype=jnp.int32),
            step_count=jnp.array(0, dtype=jnp.int32),
        )

    def class_logits(
        self,
        state: PrototypeMemoryState,
        observation: Float[Array, " feature_dim"],
    ) -> Float[Array, " n_classes"]:
        """Return class logits from nearest active prototype distances."""
        self._validate_state_static_contract(state)
        _require_array(
            observation,
            name="observation",
            shape=(self._config.feature_dim,),
            dtype=jnp.float32,
        )
        return cast(Array, self._class_logits_jit(state, observation))

    @functools.partial(jax.jit, static_argnums=(0,))
    def _class_logits_jit(
        self,
        state: PrototypeMemoryState,
        observation: Float[Array, " feature_dim"],
    ) -> Float[Array, " n_classes"]:
        x = jnp.asarray(observation)
        diffs = state.means - x[None, None, :]
        distances = _mean_squared_distance(diffs, self._config.feature_dim)
        slot_logits = -distances / jnp.asarray(self._config.bandwidth, dtype=jnp.float32)
        slot_logits = jnp.where(state.counts > 0.0, slot_logits, -jnp.inf)
        logits = jnp.max(slot_logits, axis=1)
        any_active = jnp.any(state.counts > 0.0, axis=1)
        # Inactive classes keep -inf; only an all-empty bank becomes zeros.
        logits = jnp.where(jnp.any(any_active), logits, jnp.zeros_like(logits))
        inputs_valid = self._state_is_valid(state) & jnp.all(jnp.isfinite(x))
        return jnp.where(inputs_valid, logits, jnp.full_like(logits, jnp.nan))

    def predict(
        self,
        state: PrototypeMemoryState,
        observation: Float[Array, " feature_dim"],
    ) -> Float[Array, " n_classes"]:
        """Return class probabilities for one observation."""
        self._validate_state_static_contract(state)
        _require_array(
            observation,
            name="observation",
            shape=(self._config.feature_dim,),
            dtype=jnp.float32,
        )
        return cast(Array, self._predict_jit(state, observation))

    @functools.partial(jax.jit, static_argnums=(0,))
    def _predict_jit(
        self,
        state: PrototypeMemoryState,
        observation: Float[Array, " feature_dim"],
    ) -> Float[Array, " n_classes"]:
        logits = self._class_logits_jit(state, observation)
        ordinary = _softmax(logits)
        x = jnp.asarray(observation)
        inputs_valid = self._state_is_valid(state) & jnp.all(jnp.isfinite(x))
        used = state.counts > 0
        any_active = jnp.any(used)
        raw_distances = _mean_squared_distance(
            state.means - x[None, None, :],
            self._config.feature_dim,
        )
        # The saturated fallback also covers distances that overflowed to
        # +inf: every occupied prototype is then equally (infinitely) far,
        # so the nearest-class distribution is uniform over the tied classes
        # instead of a NaN softmax. Winners are masked by per-class
        # occupancy: an empty class has class_dist +inf only because it has
        # no prototype, so it must never tie for the minimum and receive
        # saturated mass (that would contradict _class_logits_jit's
        # "inactive classes keep -inf"). The update path keeps its own
        # explicit rejection for unrepresentable distances (see
        # _update_with_novelty_threshold_jit), so this only changes what
        # predict() reports, never what the learner commits.
        all_logits_neg_inf = (
            inputs_valid & any_active & ~jnp.any(jnp.isfinite(logits))
        )
        class_dist = jnp.min(jnp.where(used, raw_distances, jnp.inf), axis=1)
        min_class_dist = jnp.min(class_dist)
        occupied = jnp.any(used, axis=1)
        winners = ((class_dist == min_class_dist) & occupied).astype(jnp.float32)
        saturated = winners / jnp.maximum(
            jnp.sum(winners), jnp.asarray(1.0, dtype=jnp.float32)
        )
        return jnp.where(all_logits_neg_inf, saturated, ordinary)

    @staticmethod
    def valid_one_hot_target(target: Array) -> Array:
        """Return whether ``target`` is a finite one-hot/simplex target."""
        finite = jnp.all(jnp.isfinite(target))
        target_sum = jnp.sum(target)
        max_target = jnp.max(target)
        non_negative = jnp.all(target >= -1e-6)
        return finite & non_negative & (jnp.abs(target_sum - 1.0) <= 1e-5) & (
            max_target >= 0.999
        )

    def _replacement_slot(self, state: PrototypeMemoryState, head: Array) -> Array:
        """Choose least-used, then oldest, slot for a full class budget."""
        class_counts = state.counts[head]
        class_last_update = state.last_update[head]
        min_count = jnp.min(class_counts)
        tied = class_counts == min_count
        oldest_among_tied = jnp.where(
            tied,
            class_last_update,
            jnp.array(2_147_483_647, dtype=class_last_update.dtype),
        )
        return jnp.argmin(oldest_among_tied)

    def update_with_novelty_threshold(
        self,
        state: PrototypeMemoryState,
        observation: Float[Array, " feature_dim"],
        target: Float[Array, " n_classes"],
        novelty_threshold: Float[Array, ""],
    ) -> PrototypeMemoryUpdateResult:
        """Perform one causal update with a runtime novelty threshold."""
        self._validate_state_static_contract(state)
        _require_array(
            observation,
            name="observation",
            shape=(self._config.feature_dim,),
            dtype=jnp.float32,
        )
        _require_array(
            target,
            name="target",
            shape=(self._config.n_classes,),
            dtype=jnp.float32,
        )
        _require_array(
            novelty_threshold,
            name="novelty_threshold",
            shape=(),
            dtype=jnp.float32,
        )
        return cast(
            PrototypeMemoryUpdateResult,
            self._update_with_novelty_threshold_jit(
                state, observation, target, novelty_threshold
            ),
        )

    @functools.partial(jax.jit, static_argnums=(0,))
    def _update_with_novelty_threshold_jit(
        self,
        state: PrototypeMemoryState,
        observation: Float[Array, " feature_dim"],
        target: Float[Array, " n_classes"],
        novelty_threshold: Float[Array, ""],
    ) -> PrototypeMemoryUpdateResult:
        observation_arr = jnp.asarray(observation)
        target_arr = jnp.asarray(target)
        threshold_arr = jnp.asarray(novelty_threshold)
        inputs_valid = (
            jnp.all(jnp.isfinite(observation_arr))
            & jnp.isfinite(threshold_arr)
            & (threshold_arr >= 0.0)
        )
        safe_observation = jnp.where(
            inputs_valid, observation_arr, jnp.zeros_like(observation_arr)
        )
        prediction = self._predict_jit(state, safe_observation)
        valid_target = self.valid_one_hot_target(target_arr)
        safe_target = jnp.where(jnp.isfinite(target_arr), target_arr, 0.0)
        errors = prediction - safe_target
        mse = jnp.mean(errors * errors)
        confidence = jnp.max(prediction)
        correct = jnp.where(
            valid_target,
            (jnp.argmax(prediction) == jnp.argmax(safe_target)).astype(jnp.float32),
            jnp.array(0.0, dtype=jnp.float32),
        )

        def do_update(current: PrototypeMemoryState) -> tuple[PrototypeMemoryState, Array]:
            head = jnp.argmax(safe_target)
            used = current.counts[head] > 0.0
            has_used = jnp.any(used)
            has_empty = jnp.any(~used)
            distances = _mean_squared_distance(
                current.means[head] - safe_observation[None, :],
                self._config.feature_dim,
            )
            used_distances = jnp.where(used, distances, jnp.inf)
            nearest_slot = jnp.argmin(used_distances)
            nearest_distance = used_distances[nearest_slot]
            empty_slot = jnp.argmax((~used).astype(jnp.int32))
            replacement_slot = self._replacement_slot(current, head)
            novel = (~has_used) | (nearest_distance > threshold_arr)
            slot = jnp.where(
                ~has_used,
                jnp.array(0, dtype=nearest_slot.dtype),
                jnp.where(
                    novel & has_empty,
                    empty_slot,
                    jnp.where(novel, replacement_slot, nearest_slot),
                ),
            )
            old_mean = current.means[head, slot]
            eta = jnp.asarray(self._config.update_rate, dtype=jnp.float32)
            raw_diff = safe_observation - old_mean
            ema_mean = jnp.where(
                jnp.isfinite(raw_diff),
                old_mean + eta * raw_diff,
                (jnp.asarray(1.0, dtype=jnp.float32) - eta) * old_mean
                + eta * safe_observation,
            )
            new_mean = jnp.where(
                novel,
                safe_observation,
                ema_mean,
            )
            new_count = jnp.where(
                novel,
                jnp.asarray(1, dtype=jnp.int32),
                _saturating_increment(current.counts[head, slot]),
            )
            next_step = _saturating_increment(current.step_count)
            next_state = PrototypeMemoryState(
                means=current.means.at[head, slot].set(new_mean),
                counts=current.counts.at[head, slot].set(new_count),
                last_update=current.last_update.at[head, slot].set(next_step),
                step_count=next_step,
            )
            return next_state, novel.astype(jnp.float32)

        def skip_update(current: PrototypeMemoryState) -> tuple[PrototypeMemoryState, Array]:
            next_step = _saturating_increment(current.step_count)
            return (
                PrototypeMemoryState(
                    means=current.means,
                    counts=current.counts,
                    last_update=current.last_update,
                    step_count=next_step,
                ),
                jnp.array(0.0, dtype=jnp.float32),
            )

        candidate_state, allocated = jax.lax.cond(
            valid_target, do_update, skip_update, state
        )
        # predict() now returns a saturated distribution instead of NaN when
        # every occupied prototype sits at an unrepresentable distance, so
        # prediction finiteness no longer rejects that case. Preserve the
        # pinned rejection explicitly: the old prediction was finite exactly
        # when the bank was empty, some class logit was finite, or every
        # active distance was finite.
        used_slots = state.counts > 0
        any_active_slot = jnp.any(used_slots)
        head_distances = _mean_squared_distance(
            state.means - safe_observation[None, None, :],
            self._config.feature_dim,
        )
        active_distances_finite = jnp.all(
            jnp.where(used_slots, jnp.isfinite(head_distances), True)
        )
        head_logits = self._class_logits_jit(state, safe_observation)
        prediction_usable = (
            (~any_active_slot)
            | jnp.any(jnp.isfinite(head_logits))
            | active_distances_finite
        )
        active = jnp.sum(candidate_state.counts > 0.0).astype(jnp.float32)
        metrics = jnp.asarray(
            [
                mse,
                correct,
                confidence,
                active,
                valid_target.astype(jnp.float32),
                allocated,
            ],
            dtype=jnp.float32,
        )
        update_applied = (
            inputs_valid
            & self._state_is_valid(state)
            & self._state_is_valid(candidate_state)
            & prediction_usable
            & jnp.all(jnp.isfinite(prediction))
            & jnp.all(jnp.isfinite(errors))
            & jnp.all(jnp.isfinite(metrics))
        )
        return PrototypeMemoryUpdateResult(
            state=select_transaction(update_applied, candidate_state, state),
            predictions=neutralize_array(update_applied, prediction),
            errors=neutralize_array(update_applied, errors),
            metrics=neutralize_array(update_applied, metrics),
            update_applied=update_applied,
        )

    def update(
        self,
        state: PrototypeMemoryState,
        observation: Float[Array, " feature_dim"],
        target: Float[Array, " n_classes"],
    ) -> PrototypeMemoryUpdateResult:
        """Perform one causal online memory update."""
        self._validate_state_static_contract(state)
        _require_array(
            observation,
            name="observation",
            shape=(self._config.feature_dim,),
            dtype=jnp.float32,
        )
        _require_array(
            target,
            name="target",
            shape=(self._config.n_classes,),
            dtype=jnp.float32,
        )
        return cast(
            PrototypeMemoryUpdateResult,
            self._update_with_novelty_threshold_jit(
                state,
                observation,
                target,
                jnp.asarray(self._config.novelty_threshold, dtype=jnp.float32),
            ),
        )


def run_prototype_memory_arrays(
    learner: PrototypeMemoryLearner,
    observations: Float[Array, "steps feature_dim"],
    targets: Float[Array, "steps n_classes"],
    *,
    state: PrototypeMemoryState | None = None,
) -> PrototypeMemoryLearningResult:
    """Run the prototype memory over arrays with ``jax.lax.scan``.

    Metric columns are ``mse, correct, confidence, active_prototypes,
    valid_update, allocated``.
    """
    if type(learner) is not PrototypeMemoryLearner:
        raise TypeError("learner must be an actual PrototypeMemoryLearner")
    if state is not None and type(state) is not PrototypeMemoryState:
        raise TypeError("state must be an actual PrototypeMemoryState")
    actual_obs_type = type(cast(object, observations))
    if not (
        actual_obs_type is np.ndarray
        or isinstance(observations, (jax.Array, jax.core.Tracer))
        or actual_obs_type is jax.ShapeDtypeStruct
        or issubclass(actual_obs_type, jax.core.ShapedArray)
        or (hasattr(observations, "shape") and hasattr(observations, "dtype"))
    ):
        raise TypeError("observations must be a trusted array")
    actual_tgt_type = type(cast(object, targets))
    if not (
        actual_tgt_type is np.ndarray
        or isinstance(targets, (jax.Array, jax.core.Tracer))
        or actual_tgt_type is jax.ShapeDtypeStruct
        or issubclass(actual_tgt_type, jax.core.ShapedArray)
        or (hasattr(targets, "shape") and hasattr(targets, "dtype"))
    ):
        raise TypeError("targets must be a trusted array")
    if getattr(observations, "ndim", len(getattr(observations, "shape", ()))) != 2:
        raise ValueError("observations must be 2-dimensional (steps, feature_dim)")
    if getattr(targets, "ndim", len(getattr(targets, "shape", ()))) != 2:
        raise ValueError("targets must be 2-dimensional (steps, n_classes)")
    try:
        steps = int(observations.shape[0])
        feature_dim = int(observations.shape[1])
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise TypeError("observations must expose trusted shape metadata") from error
    try:
        target_steps = int(targets.shape[0])
        n_classes = int(targets.shape[1])
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise TypeError("targets must expose trusted shape metadata") from error
    if not 1 <= steps <= _INT32_MAX:
        raise ValueError("prototype memory step count must be between 1 and signed-int32 steps")
    if feature_dim != learner.config.feature_dim:
        raise ValueError(
            f"observations feature_dim ({feature_dim}) must match "
            f"config feature_dim ({learner.config.feature_dim})"
        )
    if target_steps != steps:
        raise ValueError("observations and targets must have the same step count")
    if n_classes != learner.config.n_classes:
        raise ValueError(
            f"targets n_classes ({n_classes}) must match "
            f"config n_classes ({learner.config.n_classes})"
        )
    _require_sequence_resource(
        "prototype memory scan outputs",
        float32_scalars=steps * (learner.config.n_classes + 6),
        bool_scalars=steps,
    )
    _require_array(
        observations,
        name="observations",
        shape=(steps, learner.config.feature_dim),
        dtype=jnp.float32,
    )
    _require_array(
        targets,
        name="targets",
        shape=(steps, learner.config.n_classes),
        dtype=jnp.float32,
    )
    observation_array = jnp.asarray(observations)
    target_array = jnp.asarray(targets)
    if state is None:
        state = learner.init()
    learner._validate_state_static_contract(state)

    def step_fn(
        carry: PrototypeMemoryState,
        batch: tuple[Array, Array],
    ) -> tuple[PrototypeMemoryState, tuple[Array, Array, Array]]:
        observation, target = batch
        result = learner.update(carry, observation, target)
        return result.state, (
            result.predictions,
            result.metrics,
            result.update_applied,
        )

    final_state, (predictions, metrics, updates_applied) = jax.lax.scan(
        step_fn,
        state,
        (observation_array, target_array),
    )
    return PrototypeMemoryLearningResult(
        state=final_state,
        predictions=predictions,
        metrics=metrics,
        updates_applied=updates_applied,
    )
