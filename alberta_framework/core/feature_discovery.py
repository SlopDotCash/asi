"""Fixed-budget feature discovery for Alberta Plan Step 2.

The classes in this module make feature lifecycle explicit.  A learner keeps a
bounded bank of nonlinear features, assigns utility to each feature from online
prediction experience, and periodically replaces or promotes features according
to that utility.

This is intentionally narrower than a general MLP.  The point is to expose the
scientific variables called out in Step 2: construction, testing, ranking, and
discarding of features under a resource budget.

The lifecycle is a generate-and-test loop (Mahmood & Sutton 2013): generators
propose candidate features, online utility estimates test them, and the
lowest-utility features are discarded and regenerated.  Utility-gated
replacement of low-value units is also the core mechanism of continual
backprop (Dohare et al. 2024).

References:
    Sutton, Bowling, & Pilarski (2022). "The Alberta Plan for AI Research."
    Mahmood & Sutton (2013). "Representation Search through Generate and Test."
    Dohare et al. (2024). "Loss of Plasticity in Deep Continual Learning."
"""

import functools
import operator
import time
from collections.abc import Mapping
from typing import Any, SupportsIndex, cast

import chex
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jaxtyping import Bool, Float, Int, PRNGKeyArray

from alberta_framework._scan_resources import ScanBudget, require_scan_steps
from alberta_framework.core._float32_scalars import validated_float32_scalar_with_ratio
from alberta_framework.core.future_utility import (
    bias_correct_future_utility,
    canonical_float32_ema_decay,
    contribution_trace_output_loss_reduction,
    normalize_future_utility_signal,
    one_step_output_loss_reduction,
    trace_output_loss_reduction,
)
from alberta_framework.core.update_safety import (
    floating_tree_is_finite,
    neutralize_array,
    select_transaction,
)

_INT32_MAX = 2**31 - 1
_UINT32_MAX = 2**32 - 1
_MAX_STATE_NBYTES = 256 * 1024 * 1024
# README / package-init public scan last-fit. Origin handed ``10**12`` to
# ``jnp.arange`` with no reject — hang/OOM, not an INT32 leftover.
_FEATURE_DISCOVERY_LOOP_MAX_STEPS = 10_000
_FEATURE_DISCOVERY_LOOP_BUDGET = ScanBudget(
    "feature-discovery learning-loop", _FEATURE_DISCOVERY_LOOP_MAX_STEPS
)
_ACTUAL_INT_TYPES = frozenset({int, *(np.dtype(code).type for code in "bBhHiIlLqQpP")})


def _require_int32(name: str, value: object, *, minimum: int) -> int:
    """Validate one concrete host integer without invoking hostile hooks."""
    if type(value) not in _ACTUAL_INT_TYPES:
        raise ValueError(f"{name} must be an integer in [{minimum}, {_INT32_MAX}]")
    canonical = operator.index(cast(SupportsIndex, value))
    if not minimum <= canonical <= _INT32_MAX:
        raise ValueError(f"{name} must be an integer in [{minimum}, {_INT32_MAX}]")
    return canonical


def _require_feature_discovery_loop_steps(name: str, value: object) -> int:
    """Reject scan lengths above the public last-fit before ``jnp.arange``."""
    return require_scan_steps(name, value, _FEATURE_DISCOVERY_LOOP_BUDGET)


def _saturating_int32_increment(value: Array) -> Array:
    cap = jnp.asarray(_INT32_MAX, dtype=jnp.int32)
    return jnp.where(value < cap, value + jnp.asarray(1, dtype=jnp.int32), cap)


def validated_float32_scalar(name: str, value: object, **domain: Any) -> float:
    """Validate a float32 sink and reject values that collapse to an endpoint."""
    stored, numerator, denominator = validated_float32_scalar_with_ratio(
        name, value, **domain
    )
    if numerator != 0 and float(np.float32(stored)) == 0.0:
        raise ValueError(f"{name} must remain nonzero once narrowed to float32")
    if (
        domain.get("upper") == 1.0
        and domain.get("upper_inclusive", True)
        and numerator < denominator
        and (denominator - numerator) * (1 << 25) <= denominator
    ):
        # A unit-interval scalar strictly below one but within half a
        # float32 ulp of it narrows to exactly 1.0 at its float32 sink,
        # silently turning a partial blend/mix/discount into a full one.
        # Exact 1.0 stays legal; half-open fields already reject this via
        # the exclusive upper bound.
        raise ValueError(f"{name} must remain below one once narrowed to float32")
    return stored


def _skip_zero_scale(scale: float, value: Array) -> Array:
    """Keep finite multiplication exact while repairing zero-scaled poison."""
    product = scale * value
    if scale != 0.0:
        return product
    return jnp.where(jnp.isfinite(value), product, jnp.zeros_like(value))


def _recover_nonfinite_at_zero_scale(scale: float, value: Array) -> Array:
    """Repair only non-finite history that a zero scale is configured to forget."""
    if scale != 0.0:
        return value
    return jnp.where(
        ~jnp.isfinite(value),
        jnp.zeros_like(value),
        value,
    )


GENERATOR_RANDOM = 0
GENERATOR_MUTATE_PARENT = 1
GENERATOR_IMPRINT = 2


@chex.dataclass(frozen=True)
class FeatureDiscoveryState:
    """State for ``FixedBudgetFeatureLearner``.

    Active features contribute to prediction.  Candidate features are trained
    against residual error but do not affect prediction until promoted.
    """

    key: PRNGKeyArray
    feature_weights: Float[Array, "n_features feature_dim"]
    feature_biases: Float[Array, " n_features"]
    output_weights: Float[Array, "n_tasks n_features"]
    output_biases: Float[Array, " n_tasks"]
    utilities: Float[Array, " n_features"]
    utility_contribution_trace: Float[Array, "n_tasks n_features"]
    utility_error_trace: Float[Array, " n_tasks"]
    utility_feature_trace: Float[Array, " n_features"]
    utility_feature_energy_trace: Float[Array, " n_features"]
    utility_signal_second_moment: Float[Array, " n_features"]
    task_activity_ema: Float[Array, " n_tasks"]
    ages: Int[Array, " n_features"]
    candidate_weights: Float[Array, "n_candidates feature_dim"]
    candidate_biases: Float[Array, " n_candidates"]
    candidate_output_weights: Float[Array, "n_tasks n_candidates"]
    candidate_utilities: Float[Array, " n_candidates"]
    candidate_utility_contribution_trace: Float[Array, "n_tasks n_candidates"]
    candidate_utility_feature_trace: Float[Array, " n_candidates"]
    candidate_utility_feature_energy_trace: Float[Array, " n_candidates"]
    candidate_utility_signal_second_moment: Float[Array, " n_candidates"]
    candidate_ages: Int[Array, " n_candidates"]
    feature_parent_a: Int[Array, " n_features"]
    feature_parent_b: Int[Array, " n_features"]
    feature_generator: Int[Array, " n_features"]
    candidate_parent_a: Int[Array, " n_candidates"]
    candidate_parent_b: Int[Array, " n_candidates"]
    candidate_generator: Int[Array, " n_candidates"]
    generator_log_weights: Float[Array, " 3"]
    generator_utility_ema: Float[Array, " 3"]
    plasticity_log_weights: Float[Array, " 3"]
    plasticity_signal_ema: Float[Array, " 3"]
    replacement_accumulator: Float[Array, ""]
    step_count: Int[Array, ""]
    birth_timestamp: float = 0.0
    uptime_s: float = 0.0


@chex.dataclass(frozen=True)
class FeatureDiscoveryUpdateResult:
    """Result of one feature-discovery update."""

    state: FeatureDiscoveryState
    predictions: Float[Array, " n_tasks"]
    errors: Float[Array, " n_tasks"]
    metrics: Float[Array, " 7"]
    replaced_slot: Int[Array, ""]
    promoted_candidate: Int[Array, ""]
    update_applied: Bool[Array, ""]


@chex.dataclass(frozen=True)
class FeatureDiscoveryLearningResult:
    """Result from a scan-based feature-discovery run."""

    state: FeatureDiscoveryState
    metrics: Float[Array, "num_steps 7"]
    updates_applied: Bool[Array, " num_steps"]


class FixedBudgetFeatureLearner:
    """One-hidden-layer feature bank with utility-based replacement.

    The model predicts vector targets with:

    ``h_t = tanh(A_t x_t + b_t)``
    ``y_t = W_t h_t + c_t``

    The number of active features is fixed.  Optional shadow candidates learn
    on the residual error and can be promoted into active slots if their utility
    exceeds the worst active feature.
    """

    def __init__(
        self,
        n_features: int,
        n_tasks: int,
        step_size_output: float = 0.03,
        step_size_feature: float = 0.003,
        utility_decay: float = 0.995,
        replacement_interval: int = 200,
        min_feature_age: int = 100,
        candidate_count: int = 0,
        candidate_min_age: int = 50,
        promotion_margin: float = 1.05,
        promotion_blend: float = 0.5,
        generator_mix: tuple[float, float, float] = (1.0, 0.0, 0.0),
        utility_aggregation: str = "mean",
        utility_top_k: int = 1,
        utility_task_balancing: str = "none",
        task_activity_decay: float = 0.995,
        future_utility_mix: float = 0.0,
        future_utility_trace_decay: float = 0.0,
        future_utility_trace_mode: str = "marginal",
        future_utility_normalization: str = "none",
        future_utility_normalization_decay: float = 0.99,
        future_utility_rare_task_power: float = 0.0,
        utility_retention_decay: float | None = None,
        init_scale: float = 1.0,
        mutation_scale: float = 0.1,
        use_obgd: bool = True,
        obgd_kappa: float = 2.0,
        learn_feature_resources: bool = False,
        resource_learning_rate: float = 1.0,
        resource_discount: float = 0.995,
        resource_exploration: float = 0.01,
        resource_advantage_clip: float = 10.0,
        plasticity_replacement_multipliers: tuple[float, float, float] = (
            0.5,
            1.0,
            2.0,
        ),
        plasticity_promotion_margin_multipliers: tuple[float, float, float] = (
            1.25,
            1.0,
            0.8,
        ),
    ):
        """Initialize the fixed-budget learner.

        Args:
            n_features: Number of active nonlinear features.
            n_tasks: Number of supervised output heads.
            step_size_output: LMS step-size for output weights.
            step_size_feature: LMS step-size for feature-constructor weights.
            utility_decay: EMA decay for feature utility estimates.
            replacement_interval: Steps between utility-based replacement
                attempts.  Set to ``0`` to disable replacement.  Exactly one
                slot is replaced (or one candidate promoted) per replacement
                event; the removed ``replace_fraction`` knob was never read
                by the update path and is silently dropped by
                :meth:`from_config` for old serialized configurations.
            min_feature_age: Minimum active age before a feature can be
                discarded.
            candidate_count: Number of shadow candidate features to train.
            candidate_min_age: Minimum candidate age before promotion.
            promotion_margin: Candidate utility must exceed
                ``promotion_margin * worst_active_utility``.
            promotion_blend: Fraction of candidate output weights copied on
                promotion.  ``0`` is safest for interim performance; ``1`` is
                fastest if candidate testing is reliable.
            generator_mix: Probabilities for random, parent-mutation, and
                imprint generators.
            utility_aggregation: How task utility signals are aggregated:
                ``"mean"``, ``"max"``, or ``"topk"``.
            utility_top_k: Number of task heads used by ``"topk"`` aggregation.
            utility_task_balancing: Optional active-head task balancing:
                ``"none"``, ``"active"``, or ``"active_inverse_frequency"``.
            task_activity_decay: EMA decay for task activity estimates used by
                inverse-frequency utility balancing.
            future_utility_mix: Mixture weight for the one-step counterfactual
                output-loss-reduction signal. ``0`` uses only the
                backward-looking utility EMA; ``1`` uses only predicted future
                loss reduction.
            future_utility_trace_decay: Discount for temporally extended
                future-utility traces. ``0`` recovers the one-step
                counterfactual. Use ``trace_decay_from_half_life`` to sweep
                eligibility half-lives.
            future_utility_trace_mode: ``"contribution"`` traces
                ``error * feature`` directly; ``"marginal"`` approximates it
                with the product of separate residual and feature traces
                (retained as an ablation baseline).
            future_utility_normalization: Optional normalization for the
                future term: ``"none"``, ``"age"``, ``"uncertainty"``, or
                ``"uncertainty_age"``.
            future_utility_normalization_decay: EMA decay for the future-signal
                second moment used by uncertainty normalization.
            future_utility_rare_task_power: Extra inverse-frequency weighting
                applied only to future-utility task credit. ``0`` disables it.
            utility_retention_decay: Optional slower decay floor for utilities,
                useful when recurrent contexts go inactive for many steps.
            init_scale: Scale of newly generated random weights.
            mutation_scale: Scale of parent-mutation and imprint noise.
            use_obgd: Whether to bound effective online updates.
            obgd_kappa: ObGD-style bounding sensitivity.
            learn_feature_resources: If true, learn generator allocation and
                plasticity aggressiveness inside this feature-construction
                learner instead of relying only on fixed constructor knobs.
            resource_learning_rate: Learning rate for generator/plasticity
                preference updates.
            resource_discount: Preference decay for the learned managers.
            resource_exploration: Uniform allocation floor for resource
                decisions.
            resource_advantage_clip: Absolute clip on utility advantages.
            plasticity_replacement_multipliers: Multipliers on the base
                replacement rate for the learned plasticity manager's
                conservative, nominal, and aggressive actions.  The effective
                rate is the manager's softmax-weighted mix of the three, so
                the defaults ``(0.5, 1.0, 2.0)`` span half to double the
                configured rate.
            plasticity_promotion_margin_multipliers: The same three actions
                applied to the promotion margin.  The defaults
                ``(1.25, 1.0, 0.8)`` tighten or loosen promotion roughly
                symmetrically on a log scale (``1.25 = 1 / 0.8``).
        """
        n_features = _require_int32("n_features", n_features, minimum=1)
        n_tasks = _require_int32("n_tasks", n_tasks, minimum=1)
        candidate_count = _require_int32("candidate_count", candidate_count, minimum=0)
        replacement_interval = _require_int32(
            "replacement_interval", replacement_interval, minimum=0
        )
        min_feature_age = _require_int32("min_feature_age", min_feature_age, minimum=0)
        candidate_min_age = _require_int32("candidate_min_age", candidate_min_age, minimum=0)
        utility_top_k = _require_int32("utility_top_k", utility_top_k, minimum=1)
        if type(use_obgd) is not bool:
            raise ValueError("use_obgd must be a boolean")
        if type(learn_feature_resources) is not bool:
            raise ValueError("learn_feature_resources must be a boolean")
        step_size_output = validated_float32_scalar("step_size_output", step_size_output, lower=0.0)
        step_size_feature = validated_float32_scalar(
            "step_size_feature", step_size_feature, lower=0.0
        )
        utility_decay_input = utility_decay
        utility_decay = canonical_float32_ema_decay(
            "utility_decay",
            utility_decay,
        )
        utility_decay_config = (
            utility_decay_input if type(utility_decay_input) is float else utility_decay
        )
        promotion_margin = validated_float32_scalar(
            "promotion_margin", promotion_margin, positive=True
        )
        promotion_blend = validated_float32_scalar(
            "promotion_blend", promotion_blend, lower=0.0, upper=1.0
        )
        if type(utility_aggregation) is not str or utility_aggregation not in {
            "mean",
            "max",
            "topk",
        }:
            raise ValueError("utility_aggregation must be 'mean', 'max', or 'topk'")
        if type(utility_task_balancing) is not str or utility_task_balancing not in {
            "none",
            "active",
            "active_inverse_frequency",
        }:
            raise ValueError(
                "utility_task_balancing must be 'none', 'active', or 'active_inverse_frequency'"
            )
        task_activity_decay = validated_float32_scalar(
            "task_activity_decay",
            task_activity_decay,
            lower=0.0,
            upper=1.0,
            upper_inclusive=False,
        )
        future_utility_mix = validated_float32_scalar(
            "future_utility_mix", future_utility_mix, lower=0.0, upper=1.0
        )
        future_utility_trace_decay = validated_float32_scalar(
            "future_utility_trace_decay",
            future_utility_trace_decay,
            lower=0.0,
            upper=1.0,
            upper_inclusive=False,
        )
        if type(future_utility_trace_mode) is not str or future_utility_trace_mode not in {
            "contribution",
            "marginal",
        }:
            raise ValueError("future_utility_trace_mode must be 'contribution' or 'marginal'")
        if type(future_utility_normalization) is not str or future_utility_normalization not in {
            "none",
            "age",
            "uncertainty",
            "uncertainty_age",
        }:
            raise ValueError(
                "future_utility_normalization must be one of "
                "'none', 'age', 'uncertainty', or 'uncertainty_age'"
            )
        future_utility_normalization_decay = validated_float32_scalar(
            "future_utility_normalization_decay",
            future_utility_normalization_decay,
            lower=0.0,
            upper=1.0,
            upper_inclusive=False,
        )
        future_utility_rare_task_power = validated_float32_scalar(
            "future_utility_rare_task_power", future_utility_rare_task_power, lower=0.0
        )
        if utility_retention_decay is not None:
            utility_retention_decay_input = utility_retention_decay
            utility_retention_decay = canonical_float32_ema_decay(
                "utility_retention_decay",
                utility_retention_decay,
            )
            if utility_retention_decay < utility_decay:
                raise ValueError("utility_retention_decay must be in [utility_decay, 1) when set")
            utility_retention_decay_config = (
                utility_retention_decay_input
                if type(utility_retention_decay_input) is float
                else utility_retention_decay
            )
        else:
            utility_retention_decay_config = None

        if type(generator_mix) is not tuple or len(generator_mix) != 3:
            raise ValueError("generator_mix must have three entries")
        validated_generator_mix = tuple(
            validated_float32_scalar(f"generator_mix[{index}]", value, lower=0.0)
            for index, value in enumerate(generator_mix)
        )
        generator_mix = (
            validated_generator_mix[0],
            validated_generator_mix[1],
            validated_generator_mix[2],
        )
        mix_sum = sum(generator_mix)
        if mix_sum <= 0.0:
            raise ValueError("generator_mix must contain positive mass")
        resource_learning_rate = validated_float32_scalar(
            "resource_learning_rate", resource_learning_rate, lower=0.0
        )
        resource_discount = validated_float32_scalar(
            "resource_discount", resource_discount, lower=0.0, upper=1.0
        )
        resource_exploration = validated_float32_scalar(
            "resource_exploration",
            resource_exploration,
            lower=0.0,
            upper=1.0,
            upper_inclusive=False,
        )
        resource_advantage_clip = validated_float32_scalar(
            "resource_advantage_clip", resource_advantage_clip, positive=True
        )
        init_scale = validated_float32_scalar("init_scale", init_scale, lower=0.0)
        mutation_scale = validated_float32_scalar("mutation_scale", mutation_scale, lower=0.0)
        obgd_kappa = validated_float32_scalar("obgd_kappa", obgd_kappa, positive=True)
        if (
            type(plasticity_replacement_multipliers) is not tuple
            or len(plasticity_replacement_multipliers) != 3
        ):
            raise ValueError("plasticity_replacement_multipliers must have length 3")
        if (
            type(plasticity_promotion_margin_multipliers) is not tuple
            or len(plasticity_promotion_margin_multipliers) != 3
        ):
            raise ValueError("plasticity_promotion_margin_multipliers must have length 3")
        validated_replacement_multipliers = tuple(
            validated_float32_scalar(
                f"plasticity_replacement_multipliers[{index}]", value, positive=True
            )
            for index, value in enumerate(plasticity_replacement_multipliers)
        )
        plasticity_replacement_multipliers = (
            validated_replacement_multipliers[0],
            validated_replacement_multipliers[1],
            validated_replacement_multipliers[2],
        )
        validated_promotion_multipliers = tuple(
            validated_float32_scalar(
                f"plasticity_promotion_margin_multipliers[{index}]", value, positive=True
            )
            for index, value in enumerate(plasticity_promotion_margin_multipliers)
        )
        plasticity_promotion_margin_multipliers = (
            validated_promotion_multipliers[0],
            validated_promotion_multipliers[1],
            validated_promotion_multipliers[2],
        )

        self._n_features = n_features
        self._n_tasks = n_tasks
        self._step_size_output = step_size_output
        self._step_size_feature = step_size_feature
        self._utility_decay = utility_decay
        self._utility_decay_config = utility_decay_config
        self._replacement_interval = replacement_interval
        self._min_feature_age = min_feature_age
        self._candidate_count = candidate_count
        self._candidate_min_age = candidate_min_age
        self._promotion_margin = promotion_margin
        self._promotion_blend = promotion_blend
        self._generator_mix = tuple(float(v) / mix_sum for v in generator_mix)
        self._utility_aggregation = utility_aggregation
        self._utility_top_k = utility_top_k
        self._utility_task_balancing = utility_task_balancing
        self._task_activity_decay = task_activity_decay
        self._future_utility_mix = future_utility_mix
        self._future_utility_trace_decay = future_utility_trace_decay
        self._future_utility_trace_mode = future_utility_trace_mode
        self._future_utility_normalization = future_utility_normalization
        self._future_utility_normalization_decay = future_utility_normalization_decay
        self._future_utility_rare_task_power = future_utility_rare_task_power
        self._utility_retention_decay = utility_retention_decay
        self._utility_retention_decay_config = utility_retention_decay_config
        self._init_scale = init_scale
        self._mutation_scale = mutation_scale
        self._use_obgd = use_obgd
        self._obgd_kappa = obgd_kappa
        self._learn_feature_resources = learn_feature_resources
        self._resource_learning_rate = resource_learning_rate
        self._resource_discount = resource_discount
        self._resource_exploration = resource_exploration
        self._resource_advantage_clip = resource_advantage_clip
        self._plasticity_replacement_multipliers = plasticity_replacement_multipliers
        self._plasticity_promotion_margin_multipliers = plasticity_promotion_margin_multipliers

    @property
    def n_features(self) -> int:
        """Number of active features."""
        return self._n_features

    @property
    def n_tasks(self) -> int:
        """Number of output tasks."""
        return self._n_tasks

    def _configured_state_nbytes(self, feature_dim: int) -> int:
        bank_width = self._n_features + self._candidate_count
        scalars = (
            bank_width * feature_dim + (2 * self._n_tasks + 9) * bank_width + 3 * self._n_tasks + 16
        )
        if scalars > _INT32_MAX:
            raise ValueError("feature-discovery state exceeds int32 scalar accounting")
        state_nbytes = 4 * scalars
        if state_nbytes > _UINT32_MAX:
            raise ValueError("feature-discovery state exceeds uint32 byte accounting")
        if state_nbytes > _MAX_STATE_NBYTES:
            raise ValueError(
                f"feature-discovery state requires {state_nbytes} bytes; "
                f"the limit is {_MAX_STATE_NBYTES}"
            )
        return state_nbytes

    def to_config(self) -> dict[str, Any]:
        """Serialize learner configuration."""
        return {
            "type": "FixedBudgetFeatureLearner",
            "n_features": self._n_features,
            "n_tasks": self._n_tasks,
            "step_size_output": self._step_size_output,
            "step_size_feature": self._step_size_feature,
            "utility_decay": self._utility_decay_config,
            "replacement_interval": self._replacement_interval,
            "min_feature_age": self._min_feature_age,
            "candidate_count": self._candidate_count,
            "candidate_min_age": self._candidate_min_age,
            "promotion_margin": self._promotion_margin,
            "promotion_blend": self._promotion_blend,
            "generator_mix": list(self._generator_mix),
            "utility_aggregation": self._utility_aggregation,
            "utility_top_k": self._utility_top_k,
            "utility_task_balancing": self._utility_task_balancing,
            "task_activity_decay": self._task_activity_decay,
            "future_utility_mix": self._future_utility_mix,
            "future_utility_trace_decay": self._future_utility_trace_decay,
            "future_utility_trace_mode": self._future_utility_trace_mode,
            "future_utility_normalization": self._future_utility_normalization,
            "future_utility_normalization_decay": (self._future_utility_normalization_decay),
            "future_utility_rare_task_power": self._future_utility_rare_task_power,
            "utility_retention_decay": self._utility_retention_decay_config,
            "init_scale": self._init_scale,
            "mutation_scale": self._mutation_scale,
            "use_obgd": self._use_obgd,
            "obgd_kappa": self._obgd_kappa,
            "learn_feature_resources": self._learn_feature_resources,
            "resource_learning_rate": self._resource_learning_rate,
            "resource_discount": self._resource_discount,
            "resource_exploration": self._resource_exploration,
            "resource_advantage_clip": self._resource_advantage_clip,
            "plasticity_replacement_multipliers": list(self._plasticity_replacement_multipliers),
            "plasticity_promotion_margin_multipliers": list(
                self._plasticity_promotion_margin_multipliers
            ),
        }

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "FixedBudgetFeatureLearner":
        """Reconstruct learner from ``to_config`` output."""
        if not isinstance(config, Mapping):
            raise ValueError("config must be a mapping")
        try:
            config = dict(config)
        except Exception as error:
            raise ValueError("config must be a readable mapping") from error
        if any(type(key) is not str for key in config):
            raise ValueError("config keys must be strings")
        marker = config.pop("type", None)
        if marker is not None and (
            type(marker) is not str or marker != "FixedBudgetFeatureLearner"
        ):
            raise ValueError("config type is unsupported")
        # replace_fraction was serialized by older versions but never read by
        # the update path; drop it so old configs keep loading.
        config.pop("replace_fraction", None)
        generator_mix = config.pop("generator_mix", [1.0, 0.0, 0.0])
        replacement_multipliers = config.pop(
            "plasticity_replacement_multipliers",
            [0.5, 1.0, 2.0],
        )
        promotion_multipliers = config.pop(
            "plasticity_promotion_margin_multipliers",
            [1.25, 1.0, 0.8],
        )
        triples = {
            "generator_mix": generator_mix,
            "plasticity_replacement_multipliers": replacement_multipliers,
            "plasticity_promotion_margin_multipliers": promotion_multipliers,
        }
        canonical_triples: dict[str, tuple[Any, Any, Any]] = {}
        for name, values in triples.items():
            if type(values) not in {list, tuple} or len(values) != 3:
                raise ValueError(f"{name} must be a list or tuple with length 3")
            canonical_triples[name] = (values[0], values[1], values[2])
        try:
            return cls(
                generator_mix=canonical_triples["generator_mix"],
                plasticity_replacement_multipliers=canonical_triples[
                    "plasticity_replacement_multipliers"
                ],
                plasticity_promotion_margin_multipliers=canonical_triples[
                    "plasticity_promotion_margin_multipliers"
                ],
                **config,
            )
        except TypeError as error:
            raise ValueError("config has missing or unsupported fields") from error

    def init(self, feature_dim: int, key: Array) -> FeatureDiscoveryState:
        """Initialize active and candidate feature banks."""
        feature_dim = _require_int32("feature_dim", feature_dim, minimum=1)
        self._configured_state_nbytes(feature_dim)
        key, k_active, k_candidate = jr.split(key, 3)
        scale = self._init_scale / jnp.sqrt(float(feature_dim))
        feature_weights = scale * jr.normal(
            k_active, (self._n_features, feature_dim), dtype=jnp.float32
        )
        feature_biases = jnp.zeros(self._n_features, dtype=jnp.float32)

        candidate_weights = scale * jr.normal(
            k_candidate, (self._candidate_count, feature_dim), dtype=jnp.float32
        )
        candidate_biases = jnp.zeros(self._candidate_count, dtype=jnp.float32)

        return FeatureDiscoveryState(
            key=key,
            feature_weights=feature_weights,
            feature_biases=feature_biases,
            output_weights=jnp.zeros((self._n_tasks, self._n_features), dtype=jnp.float32),
            output_biases=jnp.zeros(self._n_tasks, dtype=jnp.float32),
            utilities=jnp.zeros(self._n_features, dtype=jnp.float32),
            utility_contribution_trace=jnp.zeros(
                (self._n_tasks, self._n_features), dtype=jnp.float32
            ),
            utility_error_trace=jnp.zeros(self._n_tasks, dtype=jnp.float32),
            utility_feature_trace=jnp.zeros(self._n_features, dtype=jnp.float32),
            utility_feature_energy_trace=jnp.zeros(self._n_features, dtype=jnp.float32),
            utility_signal_second_moment=jnp.zeros(self._n_features, dtype=jnp.float32),
            task_activity_ema=jnp.zeros(self._n_tasks, dtype=jnp.float32),
            ages=jnp.zeros(self._n_features, dtype=jnp.int32),
            candidate_weights=candidate_weights,
            candidate_biases=candidate_biases,
            candidate_output_weights=jnp.zeros(
                (self._n_tasks, self._candidate_count), dtype=jnp.float32
            ),
            candidate_utilities=jnp.zeros(self._candidate_count, dtype=jnp.float32),
            candidate_utility_contribution_trace=jnp.zeros(
                (self._n_tasks, self._candidate_count), dtype=jnp.float32
            ),
            candidate_utility_feature_trace=jnp.zeros(self._candidate_count, dtype=jnp.float32),
            candidate_utility_feature_energy_trace=jnp.zeros(
                self._candidate_count, dtype=jnp.float32
            ),
            candidate_utility_signal_second_moment=jnp.zeros(
                self._candidate_count, dtype=jnp.float32
            ),
            candidate_ages=jnp.zeros(self._candidate_count, dtype=jnp.int32),
            feature_parent_a=jnp.full(self._n_features, -1, dtype=jnp.int32),
            feature_parent_b=jnp.full(self._n_features, -1, dtype=jnp.int32),
            feature_generator=jnp.full(self._n_features, GENERATOR_RANDOM, dtype=jnp.int32),
            candidate_parent_a=jnp.full(self._candidate_count, -1, dtype=jnp.int32),
            candidate_parent_b=jnp.full(self._candidate_count, -1, dtype=jnp.int32),
            candidate_generator=jnp.full(self._candidate_count, GENERATOR_RANDOM, dtype=jnp.int32),
            generator_log_weights=(
                jnp.log(jnp.asarray(self._generator_mix, dtype=jnp.float32) + 1e-8)
                - jnp.mean(jnp.log(jnp.asarray(self._generator_mix, dtype=jnp.float32) + 1e-8))
            ),
            generator_utility_ema=jnp.zeros(3, dtype=jnp.float32),
            plasticity_log_weights=jnp.zeros(3, dtype=jnp.float32),
            plasticity_signal_ema=jnp.zeros(3, dtype=jnp.float32),
            replacement_accumulator=jnp.array(0.0, dtype=jnp.float32),
            step_count=jnp.array(0, dtype=jnp.int32),
            birth_timestamp=time.time(),
            uptime_s=0.0,
        )

    @staticmethod
    def _features(weights: Array, biases: Array, observation: Array) -> tuple[Array, Array]:
        pre = weights @ observation + biases
        values = jnp.tanh(pre)
        return values, 1.0 - values**2

    def _validate_static_contract(
        self,
        state: FeatureDiscoveryState,
        observation: Array,
        targets: Array | None = None,
    ) -> None:
        """Fail while tracing before broadcasting or dtype promotion can occur."""
        if state.feature_weights.ndim != 2:
            raise ValueError("state.feature_weights must be a rank-2 array")
        feature_dim = state.feature_weights.shape[1]
        float_shapes = {
            "feature_weights": (self._n_features, feature_dim),
            "feature_biases": (self._n_features,),
            "output_weights": (self._n_tasks, self._n_features),
            "output_biases": (self._n_tasks,),
            "utilities": (self._n_features,),
            "utility_contribution_trace": (self._n_tasks, self._n_features),
            "utility_error_trace": (self._n_tasks,),
            "utility_feature_trace": (self._n_features,),
            "utility_feature_energy_trace": (self._n_features,),
            "utility_signal_second_moment": (self._n_features,),
            "candidate_weights": (self._candidate_count, feature_dim),
            "candidate_biases": (self._candidate_count,),
            "candidate_output_weights": (self._n_tasks, self._candidate_count),
            "candidate_utilities": (self._candidate_count,),
            "candidate_utility_contribution_trace": (
                self._n_tasks,
                self._candidate_count,
            ),
            "candidate_utility_feature_trace": (self._candidate_count,),
            "candidate_utility_feature_energy_trace": (self._candidate_count,),
            "candidate_utility_signal_second_moment": (self._candidate_count,),
            "task_activity_ema": (self._n_tasks,),
            "generator_log_weights": (3,),
            "generator_utility_ema": (3,),
            "plasticity_log_weights": (3,),
            "plasticity_signal_ema": (3,),
            "replacement_accumulator": (),
        }
        for name, shape in float_shapes.items():
            value = getattr(state, name)
            if value.shape != shape or value.dtype != jnp.float32:
                raise ValueError(f"state.{name} must have shape {shape} and dtype float32")
        int_shapes = {
            "ages": (self._n_features,),
            "candidate_ages": (self._candidate_count,),
            "feature_parent_a": (self._n_features,),
            "feature_parent_b": (self._n_features,),
            "feature_generator": (self._n_features,),
            "candidate_parent_a": (self._candidate_count,),
            "candidate_parent_b": (self._candidate_count,),
            "candidate_generator": (self._candidate_count,),
            "step_count": (),
        }
        for name, shape in int_shapes.items():
            value = getattr(state, name)
            if value.shape != shape or value.dtype != jnp.int32:
                raise ValueError(f"state.{name} must have shape {shape} and dtype int32")
        if observation.shape != (feature_dim,) or observation.dtype != jnp.float32:
            raise ValueError(
                f"observation must have shape {(feature_dim,)} and dtype float32"
            )
        if targets is not None and (
            targets.shape != (self._n_tasks,) or targets.dtype != jnp.float32
        ):
            raise ValueError(f"targets must have shape {(self._n_tasks,)} and dtype float32")

    def _task_activity_update(
        self,
        old_activity: Array,
        active_mask: Array,
    ) -> Array:
        """Track active target heads for opt-in task-balanced utility."""
        return _skip_zero_scale(self._task_activity_decay, old_activity) + (
            1.0 - self._task_activity_decay
        ) * active_mask.astype(jnp.float32)

    def _output_utility_signal(
        self,
        output_weights: Array,
        features: Array,
        active_mask: Array,
        task_activity_ema: Array,
    ) -> Array:
        """Aggregate outgoing-weight utility across tasks."""
        weighted_activity = jnp.abs(output_weights) * jnp.abs(features)[None, :]
        if self._utility_task_balancing != "none":
            active = active_mask.astype(jnp.float32)
            if self._utility_task_balancing == "active_inverse_frequency":
                frequency_floor = jnp.array(1.0 - self._task_activity_decay, dtype=jnp.float32)
                task_weights = active / jnp.maximum(task_activity_ema, frequency_floor)
            else:
                task_weights = active
            weighted_activity = weighted_activity * task_weights[:, None]

        if self._utility_aggregation == "max":
            return jnp.max(weighted_activity, axis=0)
        if self._utility_aggregation == "topk":
            return self._active_topk_mean(weighted_activity, active_mask)
        if self._utility_task_balancing in {"active", "active_inverse_frequency"}:
            active_count = jnp.maximum(jnp.sum(active_mask.astype(jnp.float32)), 1.0)
            return jnp.sum(weighted_activity, axis=0) / active_count
        return jnp.mean(weighted_activity, axis=0)

    def _active_topk_mean(self, weighted: Array, active_mask: Array) -> Array:
        """Mean of the top-k per-task rows; under task balancing only active rows compete."""
        k = min(self._utility_top_k, self._n_tasks)
        if self._utility_task_balancing == "none":
            return jnp.mean(jnp.sort(weighted, axis=0)[-k:, :], axis=0)
        scores = jnp.where(active_mask[:, None], weighted, -jnp.inf)
        selected, _ = jax.lax.top_k(jnp.swapaxes(scores, 0, 1), k)
        selected_count = jnp.minimum(jnp.sum(active_mask.astype(jnp.int32)), k)
        selected_mask = jnp.arange(k) < selected_count
        selected_sum = jnp.sum(jnp.where(selected_mask[None, :], selected, 0.0), axis=1)
        safe_count = jnp.maximum(selected_count, 1)
        return jnp.where(selected_count > 0, selected_sum / safe_count, 0.0)

    def _aggregate_task_feature_signal(
        self,
        task_feature_signal: Array,
        active_mask: Array,
        task_activity_ema: Array,
    ) -> Array:
        """Aggregate a per-task/per-feature signal using utility knobs."""
        weighted_signal = task_feature_signal
        if self._utility_task_balancing != "none":
            active = active_mask.astype(jnp.float32)
            if self._utility_task_balancing == "active_inverse_frequency":
                frequency_floor = jnp.array(1.0 - self._task_activity_decay, dtype=jnp.float32)
                task_weights = active / jnp.maximum(task_activity_ema, frequency_floor)
            else:
                task_weights = active
            weighted_signal = weighted_signal * task_weights[:, None]

        if self._utility_aggregation == "max":
            return jnp.max(weighted_signal, axis=0)
        if self._utility_aggregation == "topk":
            return self._active_topk_mean(weighted_signal, active_mask)
        if self._utility_task_balancing in {"active", "active_inverse_frequency"}:
            active_count = jnp.maximum(jnp.sum(active_mask.astype(jnp.float32)), 1.0)
            return jnp.sum(weighted_signal, axis=0) / active_count
        return jnp.mean(weighted_signal, axis=0)

    def _future_utility_signal(
        self,
        errors: Array,
        features: Array,
        active_mask: Array,
        task_activity_ema: Array,
        active_count: Array,
        contribution_trace: Array,
        error_trace: Array,
        feature_trace: Array,
        feature_energy_trace: Array,
    ) -> tuple[Array, Array, Array, Array, Array]:
        """Predict causal output-loss reduction for each feature."""
        if self._future_utility_trace_decay == 0.0:
            reductions = one_step_output_loss_reduction(
                errors,
                features,
                active_mask,
                self._step_size_output,
                active_count,
            )
            new_contribution_trace = contribution_trace
            new_error_trace = error_trace
            new_feature_trace = feature_trace
            new_feature_energy_trace = feature_energy_trace
        elif self._future_utility_trace_mode == "marginal":
            (
                reductions,
                new_error_trace,
                new_feature_trace,
                new_feature_energy_trace,
            ) = trace_output_loss_reduction(
                errors,
                features,
                active_mask,
                self._step_size_output,
                active_count,
                error_trace,
                feature_trace,
                feature_energy_trace,
                self._future_utility_trace_decay,
            )
            new_contribution_trace = contribution_trace
        else:
            reductions, new_contribution_trace, new_feature_energy_trace = (
                contribution_trace_output_loss_reduction(
                    errors,
                    features,
                    active_mask,
                    self._step_size_output,
                    active_count,
                    contribution_trace,
                    feature_energy_trace,
                    self._future_utility_trace_decay,
                )
            )
            new_error_trace = error_trace
            new_feature_trace = feature_trace

        if self._future_utility_rare_task_power > 0.0:
            frequency_floor = jnp.array(1.0 - self._task_activity_decay, dtype=jnp.float32)
            rare_weights = jnp.power(
                1.0 / jnp.maximum(task_activity_ema, frequency_floor),
                self._future_utility_rare_task_power,
            )
            reductions = reductions * rare_weights[:, None]
        return (
            self._aggregate_task_feature_signal(
                reductions,
                active_mask,
                task_activity_ema,
            ),
            new_contribution_trace,
            new_error_trace,
            new_feature_trace,
            new_feature_energy_trace,
        )

    def _mixed_utility_signal(
        self,
        current_signal: Array,
        errors: Array,
        features: Array,
        active_mask: Array,
        task_activity_ema: Array,
        active_count: Array,
        contribution_trace: Array,
        error_trace: Array,
        feature_trace: Array,
        feature_energy_trace: Array,
    ) -> tuple[Array, Array, Array, Array, Array]:
        """Blend historical utility with causal predicted future utility."""
        if self._future_utility_mix == 0.0:
            return (
                current_signal,
                contribution_trace,
                error_trace,
                feature_trace,
                feature_energy_trace,
            )
        (
            future_signal,
            new_contribution_trace,
            new_error_trace,
            new_feature_trace,
            new_feature_energy_trace,
        ) = self._future_utility_signal(
            errors,
            features,
            active_mask,
            task_activity_ema,
            active_count,
            contribution_trace,
            error_trace,
            feature_trace,
            feature_energy_trace,
        )
        return (
            (1.0 - self._future_utility_mix) * current_signal
            + self._future_utility_mix * future_signal,
            new_contribution_trace,
            new_error_trace,
            new_feature_trace,
            new_feature_energy_trace,
        )

    def _utility_update(self, old_utilities: Array, utility_signal: Array) -> Array:
        """Update utility, optionally retaining recurrent-context peaks longer."""
        decay = jnp.asarray(self._utility_decay, dtype=jnp.float32)
        ema = (
            _skip_zero_scale(self._utility_decay, old_utilities)
            + (jnp.asarray(1.0, dtype=jnp.float32) - decay) * utility_signal
        )
        if self._utility_retention_decay is None:
            return ema
        retained = _skip_zero_scale(self._utility_retention_decay, old_utilities)
        return jnp.maximum(ema, retained)

    def _resource_weights(self, log_weights: Array) -> Array:
        """Return a soft resource allocation with optional exploration."""
        log_weights = _recover_nonfinite_at_zero_scale(
            self._resource_discount,
            log_weights,
        )
        weights = jax.nn.softmax(log_weights)
        if self._resource_exploration > 0.0:
            uniform = jnp.full_like(weights, 1.0 / weights.shape[0])
            weights = (
                1.0 - self._resource_exploration
            ) * weights + self._resource_exploration * uniform
        return weights

    def _resource_log_weight_update(
        self,
        log_weights: Array,
        allocation: Array,
        scores: Array,
        finite: Array,
    ) -> Array:
        """Exponentiated-gradient preference update for utility scores."""
        masked = jnp.where(finite, allocation, 0.0)
        max_val = jnp.max(masked)
        _, exp_val = jnp.frexp(max_val)
        scaled = jnp.ldexp(masked, -exp_val)
        scaled_sum = jnp.sum(scaled)
        positive = (max_val > 0.0) & (scaled_sum > 0.0) & jnp.isfinite(scaled_sum)
        normalized = scaled / jnp.where(positive, scaled_sum, 1.0)
        valid_count = jnp.maximum(jnp.sum(finite.astype(jnp.float32)), 1.0)
        uniform = jnp.where(finite, 1.0 / valid_count, 0.0)
        masked_allocation = jnp.where(positive, normalized, uniform)
        baseline = jnp.sum(masked_allocation * jnp.where(finite, scores, 0.0))
        advantages = jnp.where(finite, scores - baseline, 0.0)
        advantages = jnp.clip(
            advantages,
            -self._resource_advantage_clip,
            self._resource_advantage_clip,
        )
        new_log_weights = (
            _skip_zero_scale(self._resource_discount, log_weights)
            + self._resource_learning_rate * advantages
        )
        return new_log_weights - jnp.mean(new_log_weights)

    def _generator_scores(
        self,
        utilities: Array,
        feature_generator: Array,
        candidate_utilities: Array,
        candidate_generator: Array,
    ) -> tuple[Array, Array]:
        """Return mean utility and availability mask per generator action."""
        generator_ids = jnp.arange(3, dtype=jnp.int32)
        active_matches = feature_generator[None, :] == generator_ids[:, None]
        active_sums = jnp.sum(
            jnp.where(active_matches, utilities[None, :], 0.0),
            axis=1,
        )
        active_counts = jnp.sum(active_matches.astype(jnp.float32), axis=1)
        candidate_matches = candidate_generator[None, :] == generator_ids[:, None]
        candidate_sums = jnp.sum(
            jnp.where(candidate_matches, candidate_utilities[None, :], 0.0),
            axis=1,
        )
        candidate_counts = jnp.sum(candidate_matches.astype(jnp.float32), axis=1)
        counts = active_counts + candidate_counts
        scores = (active_sums + candidate_sums) / jnp.maximum(counts, 1.0)
        return scores, counts > 0.0

    def _generate_one(
        self,
        key: Array,
        observation: Array,
        active_weights: Array,
        active_biases: Array,
        utilities: Array,
        generator_mix: Array | None = None,
    ) -> tuple[Array, Array, Array, Array, Array]:
        """Generate one new feature constructor."""
        feature_dim = observation.shape[0]
        key_kind, key_noise, key_parent = jr.split(key, 3)
        mix = (
            jnp.array(self._generator_mix, dtype=jnp.float32)
            if generator_mix is None
            else jnp.asarray(generator_mix, dtype=jnp.float32)
        )
        generator = jr.categorical(key_kind, jnp.log(mix + 1e-8))
        noise = jr.normal(key_noise, (feature_dim,), dtype=jnp.float32)
        dim_scale = jnp.sqrt(jnp.array(feature_dim, dtype=jnp.float32))
        random_w = self._init_scale * noise / dim_scale
        random_b = jnp.array(0.0, dtype=jnp.float32)

        # Utilities are a non-negative EMA on the public path, but a restored
        # or hand-built state can carry negative values; log() of those is
        # NaN and categorical sampling over NaN logits silently collapses
        # to slot 0 for every key. Clamp first, matching the compositional
        # learner's log(maximum(utility_scores, 1e-6)) parent logits.
        parent_logits = jnp.log(jnp.maximum(utilities, 0.0) + 1e-3)
        parent_idx = jr.categorical(key_parent, parent_logits).astype(jnp.int32)
        parent_w = active_weights[parent_idx]
        parent_b = active_biases[parent_idx]
        mutate_w = parent_w + self._mutation_scale * noise / dim_scale
        mutate_b = parent_b

        obs_norm = jnp.linalg.norm(observation) + 1e-6
        _, observation_exponent = jnp.frexp(jnp.max(jnp.abs(observation)))
        scaled_observation = jnp.ldexp(observation, -observation_exponent)
        scaled_norm = jnp.linalg.norm(scaled_observation)
        stable_imprint = scaled_observation / jnp.where(scaled_norm > 0.0, scaled_norm, 1.0)
        normalized_observation = jnp.where(
            jnp.isfinite(obs_norm),
            observation / obs_norm,
            stable_imprint,
        )
        imprint_w = normalized_observation + self._mutation_scale * noise / dim_scale
        imprint_b = -0.5 * jnp.dot(imprint_w, observation)

        def random_branch() -> tuple[Array, Array, Array, Array, Array]:
            return (
                random_w,
                random_b,
                jnp.array(-1, dtype=jnp.int32),
                jnp.array(-1, dtype=jnp.int32),
                jnp.array(GENERATOR_RANDOM, dtype=jnp.int32),
            )

        def mutate_branch() -> tuple[Array, Array, Array, Array, Array]:
            return (
                mutate_w,
                mutate_b,
                parent_idx,
                jnp.array(-1, dtype=jnp.int32),
                jnp.array(GENERATOR_MUTATE_PARENT, dtype=jnp.int32),
            )

        def imprint_branch() -> tuple[Array, Array, Array, Array, Array]:
            return (
                imprint_w,
                imprint_b,
                jnp.array(-1, dtype=jnp.int32),
                jnp.array(-1, dtype=jnp.int32),
                jnp.array(GENERATOR_IMPRINT, dtype=jnp.int32),
            )

        return jax.lax.switch(generator, (random_branch, mutate_branch, imprint_branch))

    @functools.partial(jax.jit, static_argnums=(0,))
    def constructed_features(
        self,
        state: FeatureDiscoveryState,
        observation: Array,
    ) -> Array:
        """Return active constructed nonlinear features for ``observation``.

        This is the representation handoff needed by later Alberta Plan steps:
        once Step 2 has found useful features, downstream predictors such as
        Horde/GVF learners can treat these values as given features.
        """
        self._validate_static_contract(state, observation)
        features, _ = self._features(state.feature_weights, state.feature_biases, observation)
        return jnp.where(jnp.all(jnp.isfinite(observation)), features, jnp.nan)

    @functools.partial(jax.jit, static_argnums=(0,))
    def augmented_observation(
        self,
        state: FeatureDiscoveryState,
        observation: Array,
    ) -> Array:
        """Concatenate raw observation with active constructed features."""
        return jnp.concatenate([observation, self.constructed_features(state, observation)])

    @functools.partial(jax.jit, static_argnums=(0,))
    def predict(self, state: FeatureDiscoveryState, observation: Array) -> Array:
        """Predict all tasks from active features."""
        features = self.constructed_features(state, observation)
        return state.output_weights @ features + state.output_biases

    def update(
        self,
        state: FeatureDiscoveryState,
        observation: Array,
        targets: Array,
    ) -> FeatureDiscoveryUpdateResult:
        """Perform one temporally-uniform feature-discovery update."""
        result = self._update_compiled(state, observation, targets)
        if not isinstance(result.state.step_count, jax.core.Tracer):
            result = result.replace(
                state=result.state.replace(
                    birth_timestamp=state.birth_timestamp,
                    uptime_s=state.uptime_s,
                ),
            )
        return cast(FeatureDiscoveryUpdateResult, result)

    @functools.partial(jax.jit, static_argnums=(0,))
    def _update_compiled(
        self,
        state: FeatureDiscoveryState,
        observation: Array,
        targets: Array,
    ) -> FeatureDiscoveryUpdateResult:
        self._validate_static_contract(state, observation, targets)
        previous_checked = state
        utility_history_discarded = self._utility_decay == 0.0 and (
            self._utility_retention_decay is None or self._utility_retention_decay == 0.0
        )
        if utility_history_discarded:
            previous_checked = previous_checked.replace(  # type: ignore[attr-defined]
                utilities=jnp.zeros_like(state.utilities),
                candidate_utilities=jnp.zeros_like(state.candidate_utilities),
            )
        if self._task_activity_decay == 0.0:
            previous_checked = previous_checked.replace(  # type: ignore[attr-defined]
                task_activity_ema=jnp.zeros_like(state.task_activity_ema),
            )
        if self._learn_feature_resources and self._resource_discount == 0.0:
            previous_checked = previous_checked.replace(  # type: ignore[attr-defined]
                generator_log_weights=jnp.zeros_like(state.generator_log_weights),
                generator_utility_ema=jnp.zeros_like(state.generator_utility_ema),
                plasticity_log_weights=jnp.zeros_like(state.plasticity_log_weights),
                plasticity_signal_ema=jnp.zeros_like(state.plasticity_signal_ema),
            )
        source_state_finite = floating_tree_is_finite(previous_checked)
        inputs_valid = jnp.all(jnp.isfinite(observation)) & jnp.all(
            jnp.isfinite(targets) | jnp.isnan(targets)
        )
        active_mask = ~jnp.isnan(targets)
        safe_targets = jnp.where(active_mask, targets, 0.0)
        active_count = jnp.maximum(jnp.sum(active_mask.astype(jnp.float32)), 1.0)
        task_activity_ema = self._task_activity_update(state.task_activity_ema, active_mask)
        generator_mix = jnp.asarray(self._generator_mix, dtype=jnp.float32)
        future_utility_ranking_mode = (
            self._future_utility_normalization if self._future_utility_mix > 0.0 else "none"
        )
        plasticity_weights = jnp.array([0.0, 1.0, 0.0], dtype=jnp.float32)
        if self._learn_feature_resources:
            generator_mix = self._resource_weights(state.generator_log_weights)
            plasticity_weights = self._resource_weights(state.plasticity_log_weights)
        promotion_margin = jnp.asarray(self._promotion_margin, dtype=jnp.float32)
        if self._learn_feature_resources:
            margin_multipliers = jnp.asarray(
                self._plasticity_promotion_margin_multipliers,
                dtype=jnp.float32,
            )
            promotion_margin = promotion_margin * jnp.sum(plasticity_weights * margin_multipliers)

        features, feature_derivs = self._features(
            state.feature_weights, state.feature_biases, observation
        )
        predictions = state.output_weights @ features + state.output_biases
        errors = jnp.where(active_mask, safe_targets - predictions, 0.0)
        reported_errors = jnp.where(active_mask, errors, jnp.nan)

        output_delta = self._step_size_output * errors[:, None] * features[None, :] / active_count
        output_bias_delta = self._step_size_output * errors / active_count

        feature_credit = (errors @ state.output_weights) * feature_derivs / active_count
        feature_weight_delta = (
            self._step_size_feature * feature_credit[:, None] * observation[None, :]
        )
        feature_bias_delta = self._step_size_feature * feature_credit

        output_utility_signal = self._output_utility_signal(
            state.output_weights,
            features,
            active_mask,
            task_activity_ema,
        )
        current_utility_signal = 0.5 * output_utility_signal + 0.5 * jnp.abs(feature_credit)
        (
            utility_signal,
            utility_contribution_trace,
            utility_error_trace,
            utility_feature_trace,
            utility_feature_energy_trace,
        ) = self._mixed_utility_signal(
            current_utility_signal,
            errors,
            features,
            active_mask,
            task_activity_ema,
            active_count,
            state.utility_contribution_trace,
            state.utility_error_trace,
            state.utility_feature_trace,
            state.utility_feature_energy_trace,
        )
        utility_signal_second_moment = state.utility_signal_second_moment
        if self._future_utility_mix > 0.0 and self._future_utility_normalization != "none":
            utility_signal, utility_signal_second_moment = normalize_future_utility_signal(
                utility_signal,
                state.ages,
                state.utility_signal_second_moment,
                self._future_utility_normalization_decay,
                self._utility_decay,
                self._future_utility_normalization,
            )
        new_utilities = self._utility_update(
            state.utilities,
            utility_signal,
        )

        candidate_output_delta = jnp.zeros_like(state.candidate_output_weights)
        candidate_weight_delta = jnp.zeros_like(state.candidate_weights)
        candidate_bias_delta = jnp.zeros_like(state.candidate_biases)
        new_candidate_utilities = state.candidate_utilities
        candidate_utility_contribution_trace = state.candidate_utility_contribution_trace
        candidate_utility_feature_trace = state.candidate_utility_feature_trace
        candidate_utility_feature_energy_trace = state.candidate_utility_feature_energy_trace
        candidate_utility_signal_second_moment = state.candidate_utility_signal_second_moment
        if self._candidate_count > 0:
            candidate_features, candidate_derivs = self._features(
                state.candidate_weights, state.candidate_biases, observation
            )
            candidate_output_delta = (
                self._step_size_output
                * errors[:, None]
                * candidate_features[None, :]
                / active_count
            )
            candidate_credit = (
                (errors @ state.candidate_output_weights) * candidate_derivs / active_count
            )
            candidate_weight_delta = (
                self._step_size_feature * candidate_credit[:, None] * observation[None, :]
            )
            candidate_bias_delta = self._step_size_feature * candidate_credit
            candidate_output_signal = self._output_utility_signal(
                state.candidate_output_weights,
                candidate_features,
                active_mask,
                task_activity_ema,
            )
            candidate_signal = 0.5 * candidate_output_signal + 0.5 * jnp.abs(candidate_credit)
            (
                candidate_signal,
                candidate_utility_contribution_trace,
                _candidate_error_trace,
                candidate_utility_feature_trace,
                candidate_utility_feature_energy_trace,
            ) = self._mixed_utility_signal(
                candidate_signal,
                errors,
                candidate_features,
                active_mask,
                task_activity_ema,
                active_count,
                state.candidate_utility_contribution_trace,
                state.utility_error_trace,
                state.candidate_utility_feature_trace,
                state.candidate_utility_feature_energy_trace,
            )
            del _candidate_error_trace
            if self._future_utility_mix > 0.0 and self._future_utility_normalization != "none":
                candidate_signal, candidate_utility_signal_second_moment = (
                    normalize_future_utility_signal(
                        candidate_signal,
                        state.candidate_ages,
                        state.candidate_utility_signal_second_moment,
                        self._future_utility_normalization_decay,
                        self._utility_decay,
                        self._future_utility_normalization,
                    )
                )
            new_candidate_utilities = self._utility_update(
                state.candidate_utilities,
                candidate_signal,
            )

        bounding_scale = jnp.array(1.0, dtype=jnp.float32)
        if self._use_obgd:
            total_step = (
                jnp.sum(jnp.abs(output_delta))
                + jnp.sum(jnp.abs(output_bias_delta))
                + jnp.sum(jnp.abs(feature_weight_delta))
                + jnp.sum(jnp.abs(feature_bias_delta))
                + jnp.sum(jnp.abs(candidate_output_delta))
                + jnp.sum(jnp.abs(candidate_weight_delta))
                + jnp.sum(jnp.abs(candidate_bias_delta))
            )
            err_norm = jnp.linalg.norm(errors)
            bound_magnitude = self._obgd_kappa * jnp.maximum(err_norm, 1.0) * total_step
            bounding_scale = 1.0 / jnp.maximum(bound_magnitude, 1.0)
            output_delta = bounding_scale * output_delta
            output_bias_delta = bounding_scale * output_bias_delta
            feature_weight_delta = bounding_scale * feature_weight_delta
            feature_bias_delta = bounding_scale * feature_bias_delta
            candidate_output_delta = bounding_scale * candidate_output_delta
            candidate_weight_delta = bounding_scale * candidate_weight_delta
            candidate_bias_delta = bounding_scale * candidate_bias_delta

        feature_weights = state.feature_weights + feature_weight_delta
        feature_biases = state.feature_biases + feature_bias_delta
        output_weights = state.output_weights + output_delta
        output_biases = state.output_biases + output_bias_delta
        candidate_weights = state.candidate_weights + candidate_weight_delta
        candidate_biases = state.candidate_biases + candidate_bias_delta
        candidate_output_weights = state.candidate_output_weights + candidate_output_delta
        ages = _saturating_int32_increment(state.ages)
        candidate_ages = _saturating_int32_increment(state.candidate_ages)
        ranking_utilities = bias_correct_future_utility(
            new_utilities,
            ages,
            self._utility_decay,
            future_utility_ranking_mode,
        )
        ranking_candidate_utilities = bias_correct_future_utility(
            new_candidate_utilities,
            candidate_ages,
            self._utility_decay,
            future_utility_ranking_mode,
        )
        step_count = _saturating_int32_increment(state.step_count)
        key, replacement_key = jr.split(state.key)

        replaced_slot = jnp.array(-1, dtype=jnp.int32)
        promoted_candidate = jnp.array(-1, dtype=jnp.int32)

        replacement_accumulator = state.replacement_accumulator
        if self._learn_feature_resources and self._replacement_interval > 0:
            replacement_multipliers = jnp.asarray(
                self._plasticity_replacement_multipliers,
                dtype=jnp.float32,
            )
            replacement_rate = jnp.sum(plasticity_weights * replacement_multipliers) / float(
                self._replacement_interval
            )
            replacement_accumulator = replacement_accumulator + replacement_rate
            should_try_replace = replacement_accumulator >= 1.0
            replacement_accumulator = jnp.where(
                should_try_replace,
                replacement_accumulator - 1.0,
                replacement_accumulator,
            )
        else:
            should_try_replace = (self._replacement_interval > 0) & (
                step_count % jnp.array(max(self._replacement_interval, 1)) == 0
            )

        eligible_active = ages >= self._min_feature_age
        active_scores = jnp.where(eligible_active, ranking_utilities, jnp.inf)
        worst_active = jnp.argmin(active_scores).astype(jnp.int32)
        has_active_slot = jnp.any(eligible_active)

        if self._candidate_count > 0:
            eligible_candidates = candidate_ages >= self._candidate_min_age
            candidate_scores = jnp.where(eligible_candidates, ranking_candidate_utilities, -jnp.inf)
            best_candidate = jnp.argmax(candidate_scores).astype(jnp.int32)
            worst_candidate = jnp.argmin(ranking_candidate_utilities).astype(jnp.int32)
            has_candidate = jnp.any(eligible_candidates)
            should_promote = (
                should_try_replace
                & has_active_slot
                & has_candidate
                & (
                    ranking_candidate_utilities[best_candidate]
                    > promotion_margin * ranking_utilities[worst_active]
                )
            )

            def promote_branch(
                args: tuple[
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                ],
            ) -> tuple[
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
            ]:
                (
                    fw,
                    fb,
                    ow,
                    util,
                    age,
                    cw,
                    cb,
                    cow,
                    cutil,
                    cage,
                    fpa,
                    fpb,
                    fg,
                    cpa,
                    cpb,
                    cg,
                ) = args
                gen_key = replacement_key
                parent_utilities = bias_correct_future_utility(
                    util,
                    age,
                    self._utility_decay,
                    future_utility_ranking_mode,
                )
                new_cw, new_cb, new_pa, new_pb, new_gen = self._generate_one(
                    gen_key,
                    observation,
                    fw,
                    fb,
                    parent_utilities,
                    generator_mix,
                )
                fw = fw.at[worst_active].set(cw[best_candidate])
                fb = fb.at[worst_active].set(cb[best_candidate])
                ow = ow.at[:, worst_active].set(self._promotion_blend * cow[:, best_candidate])
                # Active age tracks this new lifecycle, so the raw EMA must
                # restart with it.  Inheriting a mature candidate EMA at age
                # zero would apply the warm-up correction twice.
                promoted_utility = (
                    jnp.array(0.0, dtype=jnp.float32)
                    if future_utility_ranking_mode in {"age", "uncertainty_age"}
                    else cutil[best_candidate]
                )
                util = util.at[worst_active].set(promoted_utility)
                age = age.at[worst_active].set(0)
                fpa = fpa.at[worst_active].set(cpa[best_candidate])
                fpb = fpb.at[worst_active].set(cpb[best_candidate])
                fg = fg.at[worst_active].set(cg[best_candidate])

                cw = cw.at[best_candidate].set(new_cw)
                cb = cb.at[best_candidate].set(new_cb)
                cow = cow.at[:, best_candidate].set(0.0)
                cutil = cutil.at[best_candidate].set(0.0)
                cage = cage.at[best_candidate].set(0)
                cpa = cpa.at[best_candidate].set(new_pa)
                cpb = cpb.at[best_candidate].set(new_pb)
                cg = cg.at[best_candidate].set(new_gen)
                return (
                    fw,
                    fb,
                    ow,
                    util,
                    age,
                    cw,
                    cb,
                    cow,
                    cutil,
                    cage,
                    fpa,
                    fpb,
                    fg,
                    cpa,
                    cpb,
                    cg,
                )

            def refresh_candidate_branch(
                args: tuple[
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                    Array,
                ],
            ) -> tuple[
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
            ]:
                (
                    fw,
                    fb,
                    ow,
                    util,
                    age,
                    cw,
                    cb,
                    cow,
                    cutil,
                    cage,
                    fpa,
                    fpb,
                    fg,
                    cpa,
                    cpb,
                    cg,
                ) = args
                gen_key = replacement_key
                parent_utilities = bias_correct_future_utility(
                    util,
                    age,
                    self._utility_decay,
                    future_utility_ranking_mode,
                )
                new_cw, new_cb, new_pa, new_pb, new_gen = self._generate_one(
                    gen_key,
                    observation,
                    fw,
                    fb,
                    parent_utilities,
                    generator_mix,
                )
                do_refresh = should_try_replace
                cw = jax.lax.select(do_refresh, cw.at[worst_candidate].set(new_cw), cw)
                cb = jax.lax.select(do_refresh, cb.at[worst_candidate].set(new_cb), cb)
                cow = jax.lax.select(do_refresh, cow.at[:, worst_candidate].set(0.0), cow)
                cutil = jax.lax.select(do_refresh, cutil.at[worst_candidate].set(0.0), cutil)
                cage = jax.lax.select(do_refresh, cage.at[worst_candidate].set(0), cage)
                cpa = jax.lax.select(do_refresh, cpa.at[worst_candidate].set(new_pa), cpa)
                cpb = jax.lax.select(do_refresh, cpb.at[worst_candidate].set(new_pb), cpb)
                cg = jax.lax.select(do_refresh, cg.at[worst_candidate].set(new_gen), cg)
                return (
                    fw,
                    fb,
                    ow,
                    util,
                    age,
                    cw,
                    cb,
                    cow,
                    cutil,
                    cage,
                    fpa,
                    fpb,
                    fg,
                    cpa,
                    cpb,
                    cg,
                )

            carry = (
                feature_weights,
                feature_biases,
                output_weights,
                new_utilities,
                ages,
                candidate_weights,
                candidate_biases,
                candidate_output_weights,
                new_candidate_utilities,
                candidate_ages,
                state.feature_parent_a,
                state.feature_parent_b,
                state.feature_generator,
                state.candidate_parent_a,
                state.candidate_parent_b,
                state.candidate_generator,
            )
            (
                feature_weights,
                feature_biases,
                output_weights,
                new_utilities,
                ages,
                candidate_weights,
                candidate_biases,
                candidate_output_weights,
                new_candidate_utilities,
                candidate_ages,
                feature_parent_a,
                feature_parent_b,
                feature_generator,
                candidate_parent_a,
                candidate_parent_b,
                candidate_generator,
            ) = jax.lax.cond(should_promote, promote_branch, refresh_candidate_branch, carry)
            replaced_slot = jnp.where(should_promote, worst_active, replaced_slot)
            promoted_candidate = jnp.where(should_promote, best_candidate, promoted_candidate)
        else:

            def replace_active_branch(
                args: tuple[Array, Array, Array, Array, Array, Array, Array, Array],
            ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
                fw, fb, ow, util, age, fpa, fpb, fg = args
                parent_utilities = bias_correct_future_utility(
                    util,
                    age,
                    self._utility_decay,
                    future_utility_ranking_mode,
                )
                new_w, new_b, new_pa, new_pb, new_gen = self._generate_one(
                    replacement_key,
                    observation,
                    fw,
                    fb,
                    parent_utilities,
                    generator_mix,
                )
                fw = fw.at[worst_active].set(new_w)
                fb = fb.at[worst_active].set(new_b)
                ow = ow.at[:, worst_active].set(0.0)
                util = util.at[worst_active].set(0.0)
                age = age.at[worst_active].set(0)
                fpa = fpa.at[worst_active].set(new_pa)
                fpb = fpb.at[worst_active].set(new_pb)
                fg = fg.at[worst_active].set(new_gen)
                return fw, fb, ow, util, age, fpa, fpb, fg

            def keep_active_branch(
                args: tuple[Array, Array, Array, Array, Array, Array, Array, Array],
            ) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
                return args

            do_replace = should_try_replace & has_active_slot
            (
                feature_weights,
                feature_biases,
                output_weights,
                new_utilities,
                ages,
                feature_parent_a,
                feature_parent_b,
                feature_generator,
            ) = jax.lax.cond(
                do_replace,
                replace_active_branch,
                keep_active_branch,
                (
                    feature_weights,
                    feature_biases,
                    output_weights,
                    new_utilities,
                    ages,
                    state.feature_parent_a,
                    state.feature_parent_b,
                    state.feature_generator,
                ),
            )
            replaced_slot = jnp.where(do_replace, worst_active, replaced_slot)
            candidate_parent_a = state.candidate_parent_a
            candidate_parent_b = state.candidate_parent_b
            candidate_generator = state.candidate_generator

        generator_log_weights = state.generator_log_weights
        generator_utility_ema = state.generator_utility_ema
        plasticity_log_weights = state.plasticity_log_weights
        plasticity_signal_ema = state.plasticity_signal_ema
        if self._learn_feature_resources:
            ranking_utilities = bias_correct_future_utility(
                new_utilities,
                ages,
                self._utility_decay,
                future_utility_ranking_mode,
            )
            ranking_candidate_utilities = bias_correct_future_utility(
                new_candidate_utilities,
                candidate_ages,
                self._utility_decay,
                future_utility_ranking_mode,
            )
            generator_scores, generator_finite = self._generator_scores(
                ranking_utilities,
                feature_generator,
                ranking_candidate_utilities,
                candidate_generator,
            )
            generator_utility_ema = _recover_nonfinite_at_zero_scale(
                self._resource_discount,
                generator_utility_ema,
            )
            generator_utility_ema = jnp.where(
                generator_finite,
                _skip_zero_scale(self._resource_discount, generator_utility_ema)
                + (1.0 - self._resource_discount) * generator_scores,
                generator_utility_ema,
            )
            generator_log_weights = self._resource_log_weight_update(
                generator_log_weights,
                generator_mix,
                generator_scores,
                generator_finite,
            )

            if self._candidate_count > 0:
                # Measure pressure on the curated bank: a promotion has just
                # refilled the pre-curation worst slot with an age-0 feature.
                eligible_active_for_pressure = ages >= self._min_feature_age
                worst_active_for_pressure = jnp.argmin(
                    jnp.where(eligible_active_for_pressure, ranking_utilities, jnp.inf)
                ).astype(jnp.int32)
                eligible_candidates_for_pressure = candidate_ages >= self._candidate_min_age
                candidate_pressure_scores = jnp.where(
                    eligible_candidates_for_pressure,
                    ranking_candidate_utilities,
                    -jnp.inf,
                )
                best_candidate_for_pressure = jnp.argmax(candidate_pressure_scores).astype(
                    jnp.int32
                )
                has_candidate_for_pressure = jnp.any(eligible_candidates_for_pressure)
                worst_active_utility = ranking_utilities[worst_active_for_pressure]
                best_candidate_utility = ranking_candidate_utilities[best_candidate_for_pressure]
                pressure_raw = (
                    best_candidate_utility - promotion_margin * worst_active_utility
                ) / (jnp.abs(worst_active_utility) + 1e-6)
                pressure = jnp.where(
                    jnp.any(eligible_active_for_pressure) & has_candidate_for_pressure,
                    jnp.tanh(pressure_raw),
                    jnp.array(0.0, dtype=jnp.float32),
                )
            else:
                pressure = jnp.array(0.0, dtype=jnp.float32)
            plasticity_scores = jnp.stack([-pressure, jnp.array(0.0, dtype=jnp.float32), pressure])
            plasticity_signal_ema = (
                _skip_zero_scale(self._resource_discount, plasticity_signal_ema)
                + (1.0 - self._resource_discount) * plasticity_scores
            )
            plasticity_log_weights = self._resource_log_weight_update(
                plasticity_log_weights,
                plasticity_weights,
                plasticity_scores,
                jnp.ones(3, dtype=jnp.bool_),
            )

        reset_active_traces = ages == 0
        utility_contribution_trace = jnp.where(
            reset_active_traces[None, :], 0.0, utility_contribution_trace
        )
        utility_feature_trace = jnp.where(reset_active_traces, 0.0, utility_feature_trace)
        utility_feature_energy_trace = jnp.where(
            reset_active_traces, 0.0, utility_feature_energy_trace
        )
        utility_signal_second_moment = jnp.where(
            reset_active_traces, 0.0, utility_signal_second_moment
        )
        reset_candidate_traces = candidate_ages == 0
        candidate_utility_contribution_trace = jnp.where(
            reset_candidate_traces[None, :],
            0.0,
            candidate_utility_contribution_trace,
        )
        candidate_utility_feature_trace = jnp.where(
            reset_candidate_traces, 0.0, candidate_utility_feature_trace
        )
        candidate_utility_feature_energy_trace = jnp.where(
            reset_candidate_traces, 0.0, candidate_utility_feature_energy_trace
        )
        candidate_utility_signal_second_moment = jnp.where(
            reset_candidate_traces, 0.0, candidate_utility_signal_second_moment
        )

        # Report the same bias-corrected scores used at the curation boundary,
        # while retaining only the standard raw EMA in serializable state.
        ranking_utilities = bias_correct_future_utility(
            new_utilities,
            ages,
            self._utility_decay,
            future_utility_ranking_mode,
        )
        ranking_candidate_utilities = bias_correct_future_utility(
            new_candidate_utilities,
            candidate_ages,
            self._utility_decay,
            future_utility_ranking_mode,
        )

        candidate_state = FeatureDiscoveryState(
            key=key,
            feature_weights=feature_weights,
            feature_biases=feature_biases,
            output_weights=output_weights,
            output_biases=output_biases,
            utilities=new_utilities,
            utility_contribution_trace=utility_contribution_trace,
            utility_error_trace=utility_error_trace,
            utility_feature_trace=utility_feature_trace,
            utility_feature_energy_trace=utility_feature_energy_trace,
            utility_signal_second_moment=utility_signal_second_moment,
            task_activity_ema=task_activity_ema,
            ages=ages,
            candidate_weights=candidate_weights,
            candidate_biases=candidate_biases,
            candidate_output_weights=candidate_output_weights,
            candidate_utilities=new_candidate_utilities,
            candidate_utility_contribution_trace=candidate_utility_contribution_trace,
            candidate_utility_feature_trace=candidate_utility_feature_trace,
            candidate_utility_feature_energy_trace=(candidate_utility_feature_energy_trace),
            candidate_utility_signal_second_moment=(candidate_utility_signal_second_moment),
            candidate_ages=candidate_ages,
            feature_parent_a=feature_parent_a,
            feature_parent_b=feature_parent_b,
            feature_generator=feature_generator,
            candidate_parent_a=candidate_parent_a,
            candidate_parent_b=candidate_parent_b,
            candidate_generator=candidate_generator,
            generator_log_weights=generator_log_weights,
            generator_utility_ema=generator_utility_ema,
            plasticity_log_weights=plasticity_log_weights,
            plasticity_signal_ema=plasticity_signal_ema,
            replacement_accumulator=replacement_accumulator,
            step_count=step_count,
            birth_timestamp=state.birth_timestamp,
            uptime_s=state.uptime_s,
        )

        squared_errors = errors**2
        loss = jnp.sum(squared_errors) / active_count
        # Recover reduction overflow only when each squared error is finite.
        recover = jnp.isinf(loss) & jnp.all(jnp.isfinite(squared_errors))
        loss = jnp.where(recover, jnp.sum(squared_errors / active_count), loss)
        mean_abs_error = jnp.sum(jnp.abs(errors)) / active_count
        max_candidate_utility = (
            jnp.max(ranking_candidate_utilities)
            if self._candidate_count > 0
            else jnp.array(0.0, dtype=jnp.float32)
        )
        replacement_flag = (replaced_slot >= 0).astype(jnp.float32)
        metrics = jnp.array(
            [
                loss,
                mean_abs_error,
                jnp.mean(ranking_utilities),
                jnp.min(ranking_utilities),
                max_candidate_utility,
                replacement_flag,
                bounding_scale,
            ],
            dtype=jnp.float32,
        )

        update_applied = (
            source_state_finite
            & inputs_valid
            & floating_tree_is_finite(candidate_state)
            & jnp.all(jnp.isfinite(predictions))
            & jnp.all(jnp.isfinite(reported_errors) | jnp.isnan(reported_errors))
            & jnp.all(jnp.isfinite(metrics))
        )
        new_state = select_transaction(update_applied, candidate_state, state)
        neutral_slot = jnp.asarray(-1, dtype=jnp.int32)

        return FeatureDiscoveryUpdateResult(
            state=new_state,
            predictions=neutralize_array(update_applied, predictions),
            errors=neutralize_array(update_applied, reported_errors),
            metrics=neutralize_array(update_applied, metrics),
            replaced_slot=jnp.where(update_applied, replaced_slot, neutral_slot),
            promoted_candidate=jnp.where(
                update_applied,
                promoted_candidate,
                neutral_slot,
            ),
            update_applied=update_applied,
        )


def run_feature_discovery_arrays(
    learner: FixedBudgetFeatureLearner,
    state: FeatureDiscoveryState,
    observations: Array,
    targets: Array,
) -> FeatureDiscoveryLearningResult:
    """Run a feature-discovery learner over pre-collected stream arrays."""

    def step_fn(
        carry: FeatureDiscoveryState,
        inputs: tuple[Array, Array],
    ) -> tuple[FeatureDiscoveryState, tuple[Array, Array]]:
        observation, target = inputs
        result = learner.update(carry, observation, target)
        return result.state, (result.metrics, result.update_applied)

    t0 = time.time()
    final_state, (metrics, updates_applied) = jax.lax.scan(step_fn, state, (observations, targets))
    if not isinstance(metrics, jax.core.Tracer):
        metrics.block_until_ready()
    elapsed = time.time() - t0
    # The scan carries host clocks through the traced update and narrows them
    # to float32. Restore the incoming Python values and add this scan's time
    # to the host uptime base.
    final_state = final_state.replace(  # type: ignore[attr-defined]
        birth_timestamp=state.birth_timestamp,
        uptime_s=state.uptime_s + elapsed,
    )
    return FeatureDiscoveryLearningResult(
        state=final_state,
        metrics=metrics,
        updates_applied=updates_applied,
    )


def run_feature_discovery_loop(
    learner: FixedBudgetFeatureLearner,
    stream: Any,
    num_steps: int,
    key: Array,
    learner_state: FeatureDiscoveryState | None = None,
) -> FeatureDiscoveryLearningResult:
    """Run feature discovery directly from a scan-compatible stream."""
    num_steps = _require_feature_discovery_loop_steps("num_steps", num_steps)
    stream_key, learner_key = jr.split(key)
    stream_state = stream.init(stream_key)
    if learner_state is None:
        learner_state = learner.init(stream.feature_dim, learner_key)

    def step_fn(
        carry: tuple[FeatureDiscoveryState, Any],
        idx: Array,
    ) -> tuple[tuple[FeatureDiscoveryState, Any], tuple[Array, Array]]:
        l_state, s_state = carry
        timestep, new_s_state = stream.step(s_state, idx)
        result = learner.update(l_state, timestep.observation, timestep.target)
        return (
            result.state,
            new_s_state,
        ), (result.metrics, result.update_applied)

    t0 = time.time()
    (final_state, _), (metrics, updates_applied) = jax.lax.scan(
        step_fn, (learner_state, stream_state), jnp.arange(num_steps)
    )
    if not isinstance(metrics, jax.core.Tracer):
        metrics.block_until_ready()
    elapsed = time.time() - t0
    # Restore the incoming host clocks narrowed by the scan, as in
    # run_feature_discovery_arrays.
    final_state = final_state.replace(  # type: ignore[attr-defined]
        birth_timestamp=learner_state.birth_timestamp,
        uptime_s=learner_state.uptime_s + elapsed,
    )
    return FeatureDiscoveryLearningResult(
        state=final_state,
        metrics=metrics,
        updates_applied=updates_applied,
    )
