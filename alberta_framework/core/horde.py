"""Horde learner: GVF demons sharing a trunk (Sutton et al. 2011).

Wraps ``MultiHeadMLPLearner`` to add:
- Per-demon gamma/lambda via ``HordeSpec``
- TD target computation for temporal demons (gamma > 0)
- GVF metadata and typed update results

Architecture decision: the trunk has no temporal trace decay (gamma=0).
Per-demon gamma/lambda applies only to heads. This avoids the
trace-error coupling problem: ``MultiHeadMLPLearner``'s VJP backward
pass folds per-head errors into the trunk cotangent *before* trace
accumulation, so trunk traces accumulate error-weighted gradients.
With trunk gamma=0, traces reset each step and this is correct.
If trunk gamma*lamda > 0, traces would carry biased error-gradient
products across steps, violating forward-view equivalence (Sutton &
Barto Ch. 12). This also avoids O(n_heads x trunk_params) memory
for per-demon trunk traces.

Reference: Sutton et al. 2011, "Horde: A Scalable Real-time Architecture
for Learning Knowledge from Unsupervised Sensorimotor Interaction"
"""

import functools
import time
from typing import Any, cast

import chex
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jaxtyping import Bool, Float

from alberta_framework.core._float32_scalars import validated_float32_scalar
from alberta_framework.core.multi_head_learner import (
    MULTI_HEAD_MLP_STATE_SCHEMA,
    AnyOptimizer,
    MultiHeadMLPLearner,
    MultiHeadMLPState,
)
from alberta_framework.core.normalizers import (
    EMANormalizerState,
    Normalizer,
    WelfordNormalizerState,
    _saturating_int32_counter_increment,
)
from alberta_framework.core.optimizers import Bounder
from alberta_framework.core.types import HordeSpec, TraceMode

_ACTUAL_INT_TYPES = frozenset({int, *(np.dtype(code).type for code in "bBhHiIlLqQpP")})
_ACTUAL_REAL_TYPES = _ACTUAL_INT_TYPES | frozenset(
    {float, *(np.dtype(code).type for code in "efdg")}
)
# Matches the documented learning-loop step ceiling established for
# scan-driven array loops elsewhere in the codebase (see
# ``learners._LEARNING_LOOP_MAX_STEPS`` and ``sarsa._SARSA_SEQUENCE_MAX_STEPS``).
# The Horde learning loops below hand caller-supplied ``observations``,
# ``cumulants``, and ``next_observations`` straight to ``jax.lax.scan`` with
# no other cap on the scanned sequence length.
_HORDE_SEQUENCE_MAX_STEPS = 10_000


def _require_float32(
    name: str,
    value: object,
    *,
    lower: float | None = None,
    upper: float | None = None,
) -> float:
    if type(value) not in _ACTUAL_REAL_TYPES:
        raise ValueError(f"{name} must be a finite real number")
    return validated_float32_scalar(name, value, lower=lower, upper=upper)


def _require_exact_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be an exact bool")
    return value


def _require_horde_sequence_length(name: str, value: object) -> int:
    """Reject an oversized or malformed leading axis before it drives a scan.

    ``run_horde_learning_loop``, ``run_mixed_horde_learning_loop``, and
    ``run_horde_learning_loop_final_state`` hand their step arrays straight to
    ``jax.lax.scan`` with no bound on the leading (step) dimension. A hostile
    or mistaken caller supplying a huge array can force JAX to trace/compile a
    scan of that length, hanging the process well before any step executes.
    """
    if not isinstance(value, jax.Array):
        raise TypeError(f"{name} must be a JAX array")
    if value.ndim < 1:
        raise ValueError(f"{name} must have a leading step axis")
    length = int(value.shape[0])
    if length < 1 or length > _HORDE_SEQUENCE_MAX_STEPS:
        raise ValueError(
            f"{name} length must be an integer in [1, {_HORDE_SEQUENCE_MAX_STEPS}]"
        )
    return length


def _require_horde_matching_length(name: str, value: object, *, expected: int) -> None:
    if not isinstance(value, jax.Array):
        raise TypeError(f"{name} must be a JAX array")
    if value.ndim < 1 or int(value.shape[0]) != expected:
        raise ValueError(f"{name} must share the same leading length as observations")


def _require_exact_str(name: object, value: object) -> str:
    if type(name) is not str:
        raise ValueError("name must be an exact string")
    if type(value) is not str:
        raise ValueError(f"{name} must be an exact string")
    return value


def _canonical_horde_host_scalars(
    step_size: object,
    sparsity: object,
    leaky_relu_slope: object,
    use_layer_norm: object,
) -> tuple[float, float, float, bool]:
    """Reject bool/non-real/non-finite host identities before they reach kernels."""
    return (
        _require_float32("step_size", step_size, lower=0.0),
        _require_float32("sparsity", sparsity, lower=0.0, upper=1.0),
        _require_float32("leaky_relu_slope", leaky_relu_slope, lower=0.0),
        _require_exact_bool("use_layer_norm", use_layer_norm),
    )

# =============================================================================
# Types
# =============================================================================


@chex.dataclass(frozen=True)
class HordeUpdateResult:
    """Result of a single Horde update step.

    Attributes:
        state: Updated multi-head MLP learner state
        predictions: Predictions from all demons, shape ``(n_demons,)``
        td_errors: TD errors (target - prediction), shape ``(n_demons,)``.
            NaN for inactive demons.
        td_targets: Computed TD targets
            ``r + gamma * V(s') + (1 - gamma) * z``,
            shape ``(n_demons,)``. NaN for inactive demons.
        per_demon_metrics: Per-demon metrics, shape ``(n_demons, 3)``.
            Columns: ``[squared_error, raw_error, mean_step_size]``.
            NaN for inactive demons.
        trunk_bounding_metric: Scalar trunk bounding metric
        head_updates_applied: Per-demon commit mask, shape ``(n_demons,)``.
            ``False`` for inactive (``NaN``) or rejected demons.
        update_applied: Step-level commit flag. ``True`` when at least one
            requested demon commits (or all demons are inactive ``NaN`` and
            every routed learner accepts the no-op); individual demons or
            routed ``MixedHorde`` partitions may still reject, retain their
            own ``step_count`` / ``step_words``, and report ``False`` in
            ``head_updates_applied``.
    """

    state: MultiHeadMLPState
    predictions: Float[Array, " n_demons"]
    td_errors: Float[Array, " n_demons"]
    td_targets: Float[Array, " n_demons"]
    per_demon_metrics: Float[Array, "n_demons 3"]
    trunk_bounding_metric: Float[Array, ""]
    head_updates_applied: Bool[Array, " n_demons"]
    update_applied: Bool[Array, ""]


@chex.dataclass(frozen=True)
class HordeLearningResult:
    """Result from a Horde scan-based learning loop.

    Attributes:
        state: Final multi-head MLP learner state
        per_demon_metrics: Per-demon metrics over time,
            shape ``(num_steps, n_demons, 3)``
        td_errors: TD errors over time, shape ``(num_steps, n_demons)``
    """

    state: MultiHeadMLPState
    per_demon_metrics: Float[Array, "num_steps n_demons 3"]
    td_errors: Float[Array, "num_steps n_demons"]
    head_updates_applied: Bool[Array, "num_steps n_demons"]
    updates_applied: Bool[Array, " num_steps"]


def _report_head_values(
    values: Array,
    requested: Array,
    updates_applied: Array,
) -> Array:
    """Keep inactive NaN sentinels while neutralizing rejected heads."""
    mask_shape = (requested.shape[0],) + (1,) * (values.ndim - 1)
    requested_mask = jnp.reshape(requested, mask_shape)
    applied_mask = jnp.reshape(updates_applied, mask_shape)
    return jnp.where(
        applied_mask,
        values,
        jnp.where(
            requested_mask,
            jnp.zeros_like(values),
            jnp.full_like(values, jnp.nan),
        ),
    )


@chex.dataclass(frozen=True)
class BatchedHordeResult:
    """Result from batched Horde learning loop.

    Attributes:
        states: Batched multi-head MLP learner states
        per_demon_metrics: Per-demon metrics,
            shape ``(n_seeds, num_steps, n_demons, 3)``
        td_errors: TD errors, shape ``(n_seeds, num_steps, n_demons)``
    """

    states: MultiHeadMLPState
    per_demon_metrics: Float[Array, "n_seeds num_steps n_demons 3"]
    td_errors: Float[Array, "n_seeds num_steps n_demons"]
    head_updates_applied: Bool[Array, "n_seeds num_steps n_demons"]
    updates_applied: Bool[Array, "n_seeds num_steps"]


@chex.dataclass(frozen=True)
class MixedHordeState:
    """State for a mixed shared/independent Horde.

    Attributes:
        shared_state: State for ``gamma * lambda == 0`` demons, or ``None``.
        independent_state: State for ``gamma * lambda != 0`` demons, or ``None``.
        step_count: Mixed transition counter; advances on partial-commit steps
            and can therefore lead a rejecting partition's ``step_count`` and
            ``step_words``.
        birth_timestamp: Host initialization wall-clock timestamp (seconds).
        uptime_s: Aggregate host loop wall-clock time (seconds); nested
            ``shared_state``, ``independent_state``, and ``demon_states`` keep
            their incoming ``uptime_s`` unchanged.
    """

    shared_state: MultiHeadMLPState | None
    independent_state: Any | None
    step_count: Array = None  # type: ignore[assignment]
    birth_timestamp: float = 0.0
    uptime_s: float = 0.0


@chex.dataclass(frozen=True)
class MixedHordeLearningResult:
    """Result from a mixed Horde scan-based learning loop.

    Attributes:
        state: Final ``MixedHordeState`` with restored Python-``float`` clocks.
        per_demon_metrics: Per-demon ``[squared_error, raw_error, mean_step_size]``
            over time, shape ``(num_steps, n_demons, 3)``.
        td_errors: Per-demon TD errors, shape ``(num_steps, n_demons)``.
        head_updates_applied: Per-step, per-demon commit mask,
            shape ``(num_steps, n_demons)``. Inspect this mask to detect
            dropped demons or partitions on partial-commit steps.
        updates_applied: Step-level commit mask, shape ``(num_steps,)``.
            ``True`` whenever at least one requested demon commits (or all
            demons are inactive ``NaN`` and every routed partition accepts
            the no-op).
    """

    state: MixedHordeState
    per_demon_metrics: Float[Array, "num_steps n_demons 3"]
    td_errors: Float[Array, "num_steps n_demons"]
    head_updates_applied: Bool[Array, "num_steps n_demons"]
    updates_applied: Bool[Array, " num_steps"]


def _restore_horde_host_clocks(
    result: HordeUpdateResult,
    state: MultiHeadMLPState,
) -> HordeUpdateResult:
    """Preserve incoming Python-float lifecycle clocks on host update calls."""
    if isinstance(result.state.step_count, jax.core.Tracer):
        return result
    return cast(
        HordeUpdateResult,
        result.replace(  # type: ignore[attr-defined]
            state=result.state.replace(  # type: ignore[attr-defined]
                birth_timestamp=state.birth_timestamp,
                uptime_s=state.uptime_s,
            ),
        ),
    )


def _restore_mixed_horde_host_clocks(
    state: MixedHordeState,
    reference_state: MixedHordeState,
    *,
    elapsed: float = 0.0,
) -> MixedHordeState:
    """Restore mixed and nested learner host clocks narrowed by JAX tracing.

    Nested ``shared_state``, ``independent_state``, and ``demon_states`` keep
    their incoming Python-``float`` clocks unchanged; only the top-level
    ``MixedHordeState.uptime_s`` advances by ``elapsed`` because the mixed scan
    fuses both partitions into one device execution window.
    """
    if isinstance(state.step_count, jax.core.Tracer):
        return state
    shared_state = state.shared_state
    original_shared = reference_state.shared_state
    if original_shared is not None and shared_state is not None:
        shared_state = shared_state.replace(  # type: ignore[attr-defined]
            birth_timestamp=original_shared.birth_timestamp,
            uptime_s=original_shared.uptime_s,
        )
    independent_state = state.independent_state
    original_independent = reference_state.independent_state
    if original_independent is not None and independent_state is not None:
        demon_states = tuple(
            demon.replace(  # type: ignore[attr-defined]
                birth_timestamp=original.birth_timestamp,
                uptime_s=original.uptime_s,
            )
            for demon, original in zip(
                independent_state.demon_states,
                original_independent.demon_states,
            )
        )
        independent_state = independent_state.replace(  # type: ignore[attr-defined]
            birth_timestamp=original_independent.birth_timestamp,
            uptime_s=original_independent.uptime_s,
            demon_states=demon_states,
        )
    return cast(
        MixedHordeState,
        state.replace(  # type: ignore[attr-defined]
            birth_timestamp=reference_state.birth_timestamp,
            uptime_s=reference_state.uptime_s + elapsed,
            shared_state=shared_state,
            independent_state=independent_state,
        ),
    )


# =============================================================================
# HordeLearner
# =============================================================================


class HordeLearner:
    """Horde: GVF demons sharing a trunk (Sutton et al. 2011).

    Wraps ``MultiHeadMLPLearner``. Adds:
    - Per-demon gamma/lambda from ``HordeSpec``
    - TD target computation for temporal demons (gamma > 0)
    - GVF metadata

    The trunk uses gamma=0, lamda=0 (no temporal trace decay on shared
    features). Each head uses its own ``gamma * lambda`` product for
    trace decay, set via ``per_head_gamma_lamda`` on the inner learner.

    For all-gamma=0 Hordes (e.g. rlsecd's 5 prediction heads), this
    produces identical results to ``MultiHeadMLPLearner`` since the
    TD target reduces to just the cumulant.

    Single-Step (Daemon) Usage
    --------------------------
    Both ``predict()`` and ``update()`` work with single unbatched
    observations (1D arrays). JIT-compiled automatically.

    Attributes:
        horde_spec: The HordeSpec defining all demons
        n_demons: Number of demons (heads)
    """

    def __init__(
        self,
        horde_spec: HordeSpec,
        hidden_sizes: tuple[int, ...] = (128, 128),
        optimizer: AnyOptimizer | None = None,
        step_size: float = 1.0,
        bounder: Bounder | None = None,
        normalizer: (
            Normalizer[EMANormalizerState] | Normalizer[WelfordNormalizerState] | None
        ) = None,
        sparsity: float = 0.9,
        leaky_relu_slope: float = 0.01,
        use_layer_norm: bool = True,
        head_optimizer: AnyOptimizer | None = None,
        trace_mode: TraceMode = TraceMode.ACCUMULATING,
        utility_decay: float = 0.99,
    ):
        """Initialize the Horde learner.

        Args:
            horde_spec: Specification of all GVF demons
            hidden_sizes: Tuple of hidden layer sizes (default: two layers of 128)
            optimizer: Optimizer for weight updates. Defaults to LMS(step_size).
            step_size: Base learning rate (used only when optimizer is None)
            bounder: Optional update bounder (e.g. ObGDBounding)
            normalizer: Optional feature normalizer
            sparsity: Fraction of weights zeroed out per neuron (default: 0.9)
            leaky_relu_slope: Negative slope for LeakyReLU (default: 0.01)
            use_layer_norm: Whether to apply parameterless layer normalization
            head_optimizer: Optional separate optimizer for heads
            trace_mode: Eligibility trace mode (ACCUMULATING or REPLACING)
            utility_decay: EMA decay for hidden-unit utility diagnostics.
        """
        step_size, sparsity, leaky_relu_slope, use_layer_norm = _canonical_horde_host_scalars(
            step_size, sparsity, leaky_relu_slope, use_layer_norm
        )
        self._horde_spec = horde_spec
        self._terminal_rewards = jnp.array(
            [demon.terminal_reward for demon in horde_spec.demons], dtype=jnp.float32
        )
        self._hidden_sizes = hidden_sizes
        self._step_size = step_size
        self._sparsity = sparsity
        self._leaky_relu_slope = leaky_relu_slope
        self._use_layer_norm = use_layer_norm
        self._trace_mode = trace_mode
        self._utility_decay = utility_decay

        # Compute per-head gamma*lambda products
        # The per-demon product of two legal float32 probabilities can
        # underflow the float32 sink; flush it through float32 here so the
        # learner's exact-nonzero guard sees the value that will actually
        # be used (0.0 trace decay), not an unrepresentable exact product.
        per_head_gl = tuple(
            float(np.float32(d.gamma) * np.float32(d.lamda))
            for d in horde_spec.demons
        )
        self._per_head_trace_decay = per_head_gl

        self._learner = MultiHeadMLPLearner(
            n_heads=len(horde_spec.demons),
            hidden_sizes=hidden_sizes,
            optimizer=optimizer,
            step_size=step_size,
            bounder=bounder,
            gamma=0.0,  # trunk: no trace decay
            lamda=0.0,
            normalizer=normalizer,
            sparsity=sparsity,
            leaky_relu_slope=leaky_relu_slope,
            use_layer_norm=use_layer_norm,
            head_optimizer=head_optimizer,
            per_head_gamma_lamda=per_head_gl,
            trace_mode=trace_mode,
            utility_decay=utility_decay,
        )

    @property
    def horde_spec(self) -> HordeSpec:
        """The HordeSpec defining all demons."""
        return self._horde_spec

    @property
    def n_demons(self) -> int:
        """Number of demons (heads)."""
        return len(self._horde_spec.demons)

    @property
    def learner(self) -> MultiHeadMLPLearner:
        """The underlying MultiHeadMLPLearner."""
        return self._learner

    def to_config(self) -> dict[str, Any]:
        """Serialize learner configuration to dict.

        Returns:
            Dict with horde_spec and all MultiHeadMLPLearner constructor args.
        """
        learner_config = self._learner.to_config()
        # Remove fields managed by HordeLearner
        learner_config.pop("type", None)
        learner_config.pop("n_heads", None)
        learner_config.pop("gamma", None)
        learner_config.pop("lamda", None)
        learner_config.pop("per_head_gamma_lamda", None)
        # trace_mode is managed by HordeLearner, already in learner_config

        return {
            "type": "HordeLearner",
            "horde_spec": self._horde_spec.to_config(),
            **learner_config,
        }

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "HordeLearner":
        """Reconstruct from config dict.

        Args:
            config: Dict as produced by ``to_config()``

        Returns:
            Reconstructed HordeLearner
        """
        from alberta_framework.core.normalizers import normalizer_from_config
        from alberta_framework.core.optimizers import (
            bounder_from_config,
            optimizer_from_config,
        )

        if type(config) is not dict:
            raise ValueError("HordeLearner config must be an actual dict")
        config = dict(config)
        allowed = {
            "type",
            "state_schema",
            "horde_spec",
            "hidden_sizes",
            "optimizer",
            "bounder",
            "normalizer",
            "head_optimizer",
            "trace_mode",
            "step_size",
            "sparsity",
            "leaky_relu_slope",
            "use_layer_norm",
            "utility_decay",
        }
        required = {"type", "horde_spec", "hidden_sizes", "optimizer"}
        if not required <= set(config) or set(config) - allowed:
            raise ValueError("HordeLearner config fields do not match its schema")
        if type(config["type"]) is not str or config["type"] != "HordeLearner":
            raise ValueError("HordeLearner config type is invalid")
        config.pop("type", None)
        state_schema = config.pop("state_schema", MULTI_HEAD_MLP_STATE_SCHEMA)
        host_state_schema = _require_exact_str("state_schema", state_schema)
        if host_state_schema != MULTI_HEAD_MLP_STATE_SCHEMA:
            raise ValueError(
                f"unsupported Horde state schema: '{MULTI_HEAD_MLP_STATE_SCHEMA}'"
            )

        horde_spec = HordeSpec.from_config(config.pop("horde_spec"))
        optimizer = optimizer_from_config(config.pop("optimizer"))
        bounder_cfg = config.pop("bounder", None)
        bounder = bounder_from_config(bounder_cfg) if bounder_cfg is not None else None
        normalizer_cfg = config.pop("normalizer", None)
        normalizer = (
            normalizer_from_config(normalizer_cfg) if normalizer_cfg is not None else None
        )
        head_opt_cfg = config.pop("head_optimizer", None)
        head_optimizer = (
            optimizer_from_config(head_opt_cfg) if head_opt_cfg is not None else None
        )

        trace_mode_str = config.pop("trace_mode", None)
        trace_mode = (
            TraceMode(trace_mode_str) if trace_mode_str is not None else TraceMode.ACCUMULATING
        )

        return cls(
            horde_spec=horde_spec,
            hidden_sizes=tuple(config.pop("hidden_sizes")),
            optimizer=optimizer,
            bounder=bounder,
            normalizer=normalizer,
            head_optimizer=head_optimizer,
            trace_mode=trace_mode,
            **config,
        )

    def init(self, feature_dim: int, key: Array) -> MultiHeadMLPState:
        """Initialize Horde learner state.

        Args:
            feature_dim: Dimension of the input feature vector
            key: JAX random key for weight initialization

        Returns:
            Initial MultiHeadMLPState
        """
        return self._learner.init(feature_dim, key)

    @functools.partial(jax.jit, static_argnums=(0,))
    def predict(self, state: MultiHeadMLPState, observation: Array) -> Array:
        """Compute predictions from all demons.

        Args:
            state: Current learner state
            observation: Input feature vector

        Returns:
            Array of shape ``(n_demons,)`` with one prediction per demon
        """
        return self._learner.predict(state, observation)  # type: ignore[no-any-return]

    def update(
        self,
        state: MultiHeadMLPState,
        observation: Array,
        cumulants: Array,
        next_observation: Array,
    ) -> HordeUpdateResult:
        """Update Horde given observation, cumulants, and next observation.

        Computes TD targets ``r + gamma * V(s') + (1 - gamma) * z`` for each
        demon, where ``z`` is the demon's ``terminal_reward``, then delegates
        to ``MultiHeadMLPLearner.update()``. For gamma=0 demons, the target
        equals the cumulant plus ``z``.

        Args:
            state: Current state
            observation: Input feature vector, shape ``(feature_dim,)``
            cumulants: Per-demon pseudo-rewards, shape ``(n_demons,)``.
                NaN = inactive demon.
            next_observation: Next feature vector, shape ``(feature_dim,)``.
                Used for V(s') bootstrapping. For all-gamma=0 Hordes,
                this is required but doesn't affect results.

        Returns:
            HordeUpdateResult with updated state, predictions, TD errors,
            TD targets, and per-demon metrics
        """
        result = self._update_compiled(
            state,
            observation,
            cumulants,
            next_observation,
        )
        return _restore_horde_host_clocks(result, state)

    @functools.partial(jax.jit, static_argnums=(0,))
    def _update_compiled(
        self,
        state: MultiHeadMLPState,
        observation: Array,
        cumulants: Array,
        next_observation: Array,
    ) -> HordeUpdateResult:
        """Update Horde given observation, cumulants, and next observation.

        Computes TD targets ``r + gamma * V(s') + (1 - gamma) * z`` for each
        demon, where ``z`` is the demon's ``terminal_reward``, then delegates
        to ``MultiHeadMLPLearner.update()``. For gamma=0 demons, the target
        equals the cumulant plus ``z``.

        Args:
            state: Current state
            observation: Input feature vector, shape ``(feature_dim,)``
            cumulants: Per-demon pseudo-rewards, shape ``(n_demons,)``.
                NaN = inactive demon.
            next_observation: Next feature vector, shape ``(feature_dim,)``.
                Used for V(s') bootstrapping. For all-gamma=0 Hordes,
                this is required but doesn't affect results.

        Returns:
            HordeUpdateResult with updated state, predictions, TD errors,
            TD targets, and per-demon metrics
        """
        cumulants = jnp.asarray(cumulants)
        expected_shape = (self.n_demons,)
        if cumulants.shape != expected_shape:
            raise ValueError(
                f"cumulants must have shape {expected_shape}, got {cumulants.shape}"
            )

        # 1. Compute V(s') for bootstrapping
        next_preds = self._learner.predict(state, next_observation)

        # 2. TD targets: r + gamma * V(s') + (1 - gamma) * z, where z is the
        # demon's terminal pseudo-reward (Sutton et al. 2011).
        # For gamma=0 demons: target = cumulant + z (single-step prediction)
        # NaN cumulants stay NaN (inactive demons)
        gammas = self._horde_spec.gammas
        bootstrap = jnp.where(gammas == 0.0, 0.0, gammas * next_preds)
        targets = cumulants + bootstrap + (1.0 - gammas) * self._terminal_rewards
        requested = ~jnp.isnan(cumulants)
        head_inputs_valid = requested & jnp.isfinite(cumulants) & jnp.isfinite(targets)
        safe_targets = jnp.where(head_inputs_valid, targets, jnp.nan)

        # 3. Delegate to MultiHeadMLPLearner
        result = self._learner.update(state, observation, safe_targets)
        update_applied = (
            jnp.all(jnp.isfinite(observation))
            & result.update_applied
            & (jnp.any(head_inputs_valid) | jnp.all(~requested))
        )
        head_updates_applied = head_inputs_valid & update_applied

        return HordeUpdateResult(  # type: ignore[call-arg]
            state=jax.lax.cond(update_applied, lambda: result.state, lambda: state),
            predictions=jnp.where(
                update_applied,
                jnp.where(
                    requested & ~head_updates_applied,
                    jnp.zeros_like(result.predictions),
                    result.predictions,
                ),
                jnp.zeros_like(result.predictions),
            ),
            td_errors=_report_head_values(
                result.errors, requested, head_updates_applied
            ),
            td_targets=_report_head_values(targets, requested, head_updates_applied),
            per_demon_metrics=_report_head_values(
                result.per_head_metrics, requested, head_updates_applied
            ),
            trunk_bounding_metric=jnp.where(
                update_applied,
                result.trunk_bounding_metric,
                jnp.asarray(0.0, dtype=jnp.float32),
            ),
            head_updates_applied=head_updates_applied,
            update_applied=update_applied,
        )

    def update_with_discounts(
        self,
        state: MultiHeadMLPState,
        observation: Array,
        cumulants: Array,
        next_observation: Array,
        discounts: Array,
    ) -> HordeUpdateResult:
        """Update Horde with explicit per-demon transition discounts.

        This is the same TD update as :meth:`update`, except callers supply the
        effective discount vector for this transition. It lets control adapters
        zero the value head at episode boundaries while keeping the Horde's
        fixed GVF metadata and per-head trace decay intact.

        Args:
            state: Current state.
            observation: Input feature vector, shape ``(feature_dim,)``.
            cumulants: Per-demon pseudo-rewards, shape ``(n_demons,)``.
                NaN = inactive demon.
            next_observation: Next feature vector, shape ``(feature_dim,)``.
            discounts: Effective per-demon discounts for this transition,
                shape ``(n_demons,)``.

        Returns:
            HordeUpdateResult with updated state and TD metrics.
        """
        result = self._update_with_discounts_compiled(
            state,
            observation,
            cumulants,
            next_observation,
            discounts,
        )
        return _restore_horde_host_clocks(result, state)

    @functools.partial(jax.jit, static_argnums=(0,))
    def _update_with_discounts_compiled(
        self,
        state: MultiHeadMLPState,
        observation: Array,
        cumulants: Array,
        next_observation: Array,
        discounts: Array,
    ) -> HordeUpdateResult:
        """Update Horde with explicit per-demon transition discounts.

        This is the same TD update as :meth:`update`, except callers supply the
        effective discount vector for this transition. It lets control adapters
        zero the value head at episode boundaries while keeping the Horde's
        fixed GVF metadata and per-head trace decay intact.

        Args:
            state: Current state.
            observation: Input feature vector, shape ``(feature_dim,)``.
            cumulants: Per-demon pseudo-rewards, shape ``(n_demons,)``.
                NaN = inactive demon.
            next_observation: Next feature vector, shape ``(feature_dim,)``.
            discounts: Effective per-demon discounts for this transition,
                shape ``(n_demons,)``.

        Returns:
            HordeUpdateResult with updated state and TD metrics.
        """
        cumulants = jnp.asarray(cumulants)
        discounts = jnp.asarray(discounts, dtype=jnp.float32)
        expected_shape = (self.n_demons,)
        if cumulants.shape != expected_shape:
            raise ValueError(
                f"cumulants must have shape {expected_shape}, got {cumulants.shape}"
            )
        if discounts.shape != expected_shape:
            raise ValueError(
                f"discounts must have shape {expected_shape}, got {discounts.shape}"
            )

        next_preds = self._learner.predict(state, next_observation)
        bootstrap = jnp.where(discounts == 0.0, 0.0, discounts * next_preds)
        targets = cumulants + bootstrap + (1.0 - discounts) * self._terminal_rewards
        requested = ~jnp.isnan(cumulants)
        head_inputs_valid = (
            requested
            & jnp.isfinite(cumulants)
            & jnp.isfinite(discounts)
            & (discounts >= 0.0)
            & (discounts <= 1.0)
            & jnp.isfinite(targets)
        )
        result = self._learner.update(
            state,
            observation,
            jnp.where(head_inputs_valid, targets, jnp.nan),
        )
        update_applied = (
            jnp.all(jnp.isfinite(observation))
            & result.update_applied
            & (jnp.any(head_inputs_valid) | jnp.all(~requested))
        )
        head_updates_applied = head_inputs_valid & update_applied

        return HordeUpdateResult(  # type: ignore[call-arg]
            state=jax.lax.cond(update_applied, lambda: result.state, lambda: state),
            predictions=jnp.where(
                update_applied,
                jnp.where(
                    requested & ~head_updates_applied,
                    jnp.zeros_like(result.predictions),
                    result.predictions,
                ),
                jnp.zeros_like(result.predictions),
            ),
            td_errors=_report_head_values(
                result.errors, requested, head_updates_applied
            ),
            td_targets=_report_head_values(targets, requested, head_updates_applied),
            per_demon_metrics=_report_head_values(
                result.per_head_metrics, requested, head_updates_applied
            ),
            trunk_bounding_metric=jnp.where(
                update_applied,
                result.trunk_bounding_metric,
                jnp.asarray(0.0, dtype=jnp.float32),
            ),
            head_updates_applied=head_updates_applied,
            update_applied=update_applied,
        )

    def drop_eligibility_after_zero_discount(
        self,
        state: MultiHeadMLPState,
        discounts: Array,
        update_applied: Array,
    ) -> MultiHeadMLPState:
        """Clear stored head traces after a genuine zero continuation.

        ``update_with_discounts`` keeps each demon's configured
        ``gamma * lambda``. Control adapters rely on that: they zero the
        bootstrap discount because the target already contains it, and the
        trace must still decay by the demon's own horizon. A transition
        discount of zero is different. The terminating step has already
        applied the trace it carried in. The next state's trace is
        ``e = (gamma * lambda) * e_prev + grad``, so leaving the terminal
        trace in place credits the following episode with the previous one.
        Demons whose configured trace decay is zero replace their trace on
        every step and are left unchanged.
        """

        applied = jnp.asarray(update_applied, dtype=jnp.bool_)
        discount_vector = jnp.asarray(discounts, dtype=jnp.float32)
        new_traces = []
        for index, (weight_trace, bias_trace) in enumerate(state.head_traces):
            if self._per_head_trace_decay[index] == 0.0:
                new_traces.append((weight_trace, bias_trace))
                continue
            clear = applied & (discount_vector[index] == 0.0)
            new_traces.append(
                (
                    jnp.where(clear, jnp.zeros_like(weight_trace), weight_trace),
                    jnp.where(clear, jnp.zeros_like(bias_trace), bias_trace),
                )
            )
        return cast(
            MultiHeadMLPState,
            state.replace(head_traces=tuple(new_traces)),  # type: ignore[attr-defined]
        )


# =============================================================================
# Mixed Horde
# =============================================================================


class MixedHorde:
    """Route demons to shared or independent Horde implementations.

    Demons with ``gamma * lambda == 0`` use the shared-trunk
    :class:`HordeLearner`; demons with temporal traces use
    ``IndependentDemonHorde`` so nonlinear trunk traces remain forward-view
    correct. Public predictions, targets, and metrics are returned in the
    original demon order.
    """

    def __init__(
        self,
        horde_spec: HordeSpec,
        hidden_sizes: tuple[int, ...] = (128, 128),
        optimizer: AnyOptimizer | None = None,
        step_size: float = 1.0,
        bounder: Bounder | None = None,
        normalizer: (
            Normalizer[EMANormalizerState] | Normalizer[WelfordNormalizerState] | None
        ) = None,
        sparsity: float = 0.9,
        leaky_relu_slope: float = 0.01,
        use_layer_norm: bool = True,
        head_optimizer: AnyOptimizer | None = None,
        trace_mode: TraceMode = TraceMode.ACCUMULATING,
    ):
        from alberta_framework.core.independent_demon_horde import (
            IndependentDemonHorde,
        )

        step_size, sparsity, leaky_relu_slope, use_layer_norm = _canonical_horde_host_scalars(
            step_size, sparsity, leaky_relu_slope, use_layer_norm
        )
        self._horde_spec = horde_spec
        self._hidden_sizes = hidden_sizes
        self._optimizer = optimizer
        self._step_size = step_size
        self._bounder = bounder
        self._normalizer = normalizer
        self._sparsity = sparsity
        self._leaky_relu_slope = leaky_relu_slope
        self._use_layer_norm = use_layer_norm
        self._head_optimizer = head_optimizer
        self._trace_mode = trace_mode

        self._shared_indices = tuple(
            i for i, d in enumerate(horde_spec.demons) if float(d.gamma * d.lamda) == 0.0
        )
        self._independent_indices = tuple(
            i for i, d in enumerate(horde_spec.demons) if float(d.gamma * d.lamda) != 0.0
        )

        common_kwargs: dict[str, Any] = {
            "hidden_sizes": hidden_sizes,
            "optimizer": optimizer,
            "step_size": step_size,
            "bounder": bounder,
            "normalizer": normalizer,
            "sparsity": sparsity,
            "leaky_relu_slope": leaky_relu_slope,
            "use_layer_norm": use_layer_norm,
            "head_optimizer": head_optimizer,
            "trace_mode": trace_mode,
        }
        self._shared_horde = (
            HordeLearner(
                horde_spec=self._subset_spec(self._shared_indices),
                **common_kwargs,
            )
            if self._shared_indices
            else None
        )
        self._independent_horde = (
            IndependentDemonHorde(
                horde_spec=self._subset_spec(self._independent_indices),
                **common_kwargs,
            )
            if self._independent_indices
            else None
        )

    @property
    def horde_spec(self) -> HordeSpec:
        """The full HordeSpec in original demon order."""
        return self._horde_spec

    @property
    def n_demons(self) -> int:
        """Number of demons."""
        return len(self._horde_spec.demons)

    @property
    def shared_indices(self) -> tuple[int, ...]:
        """Original demon indices routed to the shared Horde."""
        return self._shared_indices

    @property
    def independent_indices(self) -> tuple[int, ...]:
        """Original demon indices routed to independent demons."""
        return self._independent_indices

    @property
    def shared_horde(self) -> HordeLearner | None:
        """Shared-trunk learner, if any demons route there."""
        return self._shared_horde

    @property
    def independent_horde(self) -> Any | None:
        """Independent-demon learner, if any demons route there."""
        return self._independent_horde

    def _subset_spec(self, indices: tuple[int, ...]) -> HordeSpec:
        return HordeSpec(
            demons=tuple(self._horde_spec.demons[i] for i in indices),
            gammas=self._horde_spec.gammas[jnp.asarray(indices, dtype=jnp.int32)],
            lamdas=self._horde_spec.lamdas[jnp.asarray(indices, dtype=jnp.int32)],
        )

    def to_config(self) -> dict[str, Any]:
        """Serialize learner configuration to dict."""
        return {
            "type": "MixedHorde",
            "horde_spec": self._horde_spec.to_config(),
            "hidden_sizes": list(self._hidden_sizes),
            "optimizer": (
                self._optimizer.to_config() if self._optimizer is not None else None
            ),
            "bounder": (
                self._bounder.to_config() if self._bounder is not None else None
            ),
            "normalizer": (
                self._normalizer.to_config() if self._normalizer is not None else None
            ),
            "head_optimizer": (
                self._head_optimizer.to_config()
                if self._head_optimizer is not None
                else None
            ),
            "step_size": self._step_size,
            "sparsity": self._sparsity,
            "leaky_relu_slope": self._leaky_relu_slope,
            "use_layer_norm": self._use_layer_norm,
            "trace_mode": self._trace_mode.value,
        }

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "MixedHorde":
        """Reconstruct from config dict."""
        from alberta_framework.core.normalizers import normalizer_from_config
        from alberta_framework.core.optimizers import (
            bounder_from_config,
            optimizer_from_config,
        )

        if type(config) is not dict:
            raise ValueError("MixedHorde config must be an actual dict")
        config = dict(config)
        allowed = {
            "type",
            "horde_spec",
            "hidden_sizes",
            "optimizer",
            "bounder",
            "normalizer",
            "head_optimizer",
            "trace_mode",
            "step_size",
            "sparsity",
            "leaky_relu_slope",
            "use_layer_norm",
        }
        required = {"type", "horde_spec", "hidden_sizes"}
        if not required <= set(config) or set(config) - allowed:
            raise ValueError("MixedHorde config fields do not match its schema")
        if type(config["type"]) is not str or config["type"] != "MixedHorde":
            raise ValueError("MixedHorde config type is invalid")
        config.pop("type", None)
        horde_spec = HordeSpec.from_config(config.pop("horde_spec"))
        opt_cfg = config.pop("optimizer", None)
        optimizer = optimizer_from_config(opt_cfg) if opt_cfg is not None else None
        bounder_cfg = config.pop("bounder", None)
        bounder = bounder_from_config(bounder_cfg) if bounder_cfg is not None else None
        normalizer_cfg = config.pop("normalizer", None)
        normalizer = (
            normalizer_from_config(normalizer_cfg) if normalizer_cfg is not None else None
        )
        head_opt_cfg = config.pop("head_optimizer", None)
        head_optimizer = (
            optimizer_from_config(head_opt_cfg) if head_opt_cfg is not None else None
        )
        trace_mode_str = config.pop("trace_mode", None)
        trace_mode = (
            TraceMode(trace_mode_str) if trace_mode_str is not None else TraceMode.ACCUMULATING
        )
        return cls(
            horde_spec=horde_spec,
            hidden_sizes=tuple(config.pop("hidden_sizes")),
            optimizer=optimizer,
            bounder=bounder,
            normalizer=normalizer,
            head_optimizer=head_optimizer,
            trace_mode=trace_mode,
            **config,
        )

    def init(self, feature_dim: int, key: Array) -> MixedHordeState:
        """Initialize mixed Horde state."""
        if self._shared_horde is not None and self._independent_horde is not None:
            shared_key, independent_key = jax.random.split(key)
        else:
            shared_key = independent_key = key
        shared_state = (
            self._shared_horde.init(feature_dim, shared_key)
            if self._shared_horde is not None
            else None
        )
        independent_state = (
            self._independent_horde.init(feature_dim, independent_key)
            if self._independent_horde is not None
            else None
        )
        return MixedHordeState(
            shared_state=shared_state,
            independent_state=independent_state,
            step_count=jnp.array(0, dtype=jnp.int32),
            birth_timestamp=time.time(),
            uptime_s=0.0,
        )

    def predict(self, state: MixedHordeState, observation: Array) -> Array:
        """Compute predictions in original demon order."""
        preds = jnp.full((self.n_demons,), jnp.nan, dtype=jnp.float32)
        if self._shared_horde is not None:
            shared_state = cast(MultiHeadMLPState, state.shared_state)
            shared_preds = self._shared_horde.predict(shared_state, observation)
            preds = preds.at[jnp.asarray(self._shared_indices, dtype=jnp.int32)].set(
                shared_preds
            )
        if self._independent_horde is not None:
            independent_preds = self._independent_horde.predict(
                state.independent_state, observation
            )
            preds = preds.at[
                jnp.asarray(self._independent_indices, dtype=jnp.int32)
            ].set(independent_preds)
        return preds

    def update(
        self,
        state: MixedHordeState,
        observation: Array,
        cumulants: Array,
        next_observation: Array,
    ) -> HordeUpdateResult:
        """Update routed demons and return outputs in original demon order.

        Uses per-demon partial commit matching :class:`HordeLearner` and
        ``IndependentDemonHorde``: ``update_applied`` is ``True`` (and advances
        ``MixedHordeState.step_count``) whenever at least one requested demon
        commits across either partition, or when all cumulants are inactive
        ``NaN`` and every routed partition accepts the no-op. A rejecting
        partition retains its incoming sub-state (including ``step_count`` and
        ``step_words``) while ``head_updates_applied`` marks the dropped
        demon(s) ``False``.
        """
        cumulants = jnp.asarray(cumulants)
        expected_shape = (self.n_demons,)
        if cumulants.shape != expected_shape:
            raise ValueError(
                f"cumulants must have shape {expected_shape}, got {cumulants.shape}"
            )

        predictions = jnp.full((self.n_demons,), jnp.nan, dtype=jnp.float32)
        td_errors = jnp.full((self.n_demons,), jnp.nan, dtype=jnp.float32)
        td_targets = jnp.full((self.n_demons,), jnp.nan, dtype=jnp.float32)
        per_demon_metrics = jnp.full((self.n_demons, 3), jnp.nan, dtype=jnp.float32)
        head_updates_applied = jnp.zeros((self.n_demons,), dtype=jnp.bool_)
        trunk_bounding_metric = jnp.array(1.0, dtype=jnp.float32)
        new_shared_state = state.shared_state
        new_independent_state = state.independent_state
        requested = ~jnp.isnan(cumulants)
        sub_updates_applied = jnp.asarray(True, dtype=jnp.bool_)

        if self._shared_horde is not None:
            idx = jnp.asarray(self._shared_indices, dtype=jnp.int32)
            shared_result = self._shared_horde.update(
                cast(MultiHeadMLPState, state.shared_state),
                observation,
                cumulants[idx],
                next_observation,
            )
            new_shared_state = shared_result.state
            predictions = predictions.at[idx].set(shared_result.predictions)
            td_errors = td_errors.at[idx].set(shared_result.td_errors)
            td_targets = td_targets.at[idx].set(shared_result.td_targets)
            per_demon_metrics = per_demon_metrics.at[idx].set(
                shared_result.per_demon_metrics
            )
            head_updates_applied = head_updates_applied.at[idx].set(
                shared_result.head_updates_applied
            )
            trunk_bounding_metric = shared_result.trunk_bounding_metric
            sub_updates_applied = sub_updates_applied & shared_result.update_applied

        if self._independent_horde is not None:
            idx = jnp.asarray(self._independent_indices, dtype=jnp.int32)
            independent_result = self._independent_horde.update(
                state.independent_state,
                observation,
                cumulants[idx],
                next_observation,
            )
            new_independent_state = independent_result.state
            predictions = predictions.at[idx].set(independent_result.predictions)
            td_errors = td_errors.at[idx].set(independent_result.td_errors)
            td_targets = td_targets.at[idx].set(independent_result.td_targets)
            per_demon_metrics = per_demon_metrics.at[idx].set(
                independent_result.per_demon_metrics
            )
            head_updates_applied = head_updates_applied.at[idx].set(
                independent_result.head_updates_applied
            )
            sub_updates_applied = (
                sub_updates_applied & independent_result.update_applied
            )

        update_applied = jnp.any(head_updates_applied) | (
            jnp.all(~requested) & sub_updates_applied
        )
        proposed_state = MixedHordeState(
            shared_state=new_shared_state,
            independent_state=new_independent_state,
            step_count=_saturating_int32_counter_increment(state.step_count),
            birth_timestamp=state.birth_timestamp,
            uptime_s=state.uptime_s,
        )
        new_state = jax.lax.cond(
            update_applied,
            lambda: proposed_state,
            lambda: state,
        )
        new_state = _restore_mixed_horde_host_clocks(new_state, state)
        return HordeUpdateResult(
            state=new_state,  # type: ignore[arg-type]
            predictions=jnp.where(
                update_applied,
                predictions,
                jnp.zeros_like(predictions),
            ),
            td_errors=td_errors,
            td_targets=td_targets,
            per_demon_metrics=per_demon_metrics,
            trunk_bounding_metric=jnp.where(
                update_applied,
                trunk_bounding_metric,
                jnp.asarray(0.0, dtype=jnp.float32),
            ),
            head_updates_applied=head_updates_applied,
            update_applied=update_applied,
        )


# =============================================================================
# Learning Loops
# =============================================================================


def run_horde_learning_loop(
    horde: HordeLearner,
    state: MultiHeadMLPState,
    observations: Array,
    cumulants: Array,
    next_observations: Array,
) -> HordeLearningResult:
    """Run Horde learning loop using ``jax.lax.scan``.

    Scans over ``(obs, cumulants, next_obs)`` triples.

    Args:
        horde: Horde learner
        state: Initial learner state
        observations: Input observations, shape ``(num_steps, feature_dim)``
        cumulants: Per-demon cumulants, shape ``(num_steps, n_demons)``.
            NaN = inactive demon for that step.
        next_observations: Next observations, shape ``(num_steps, feature_dim)``

    Returns:
        HordeLearningResult with final state, per-demon metrics, and TD errors

    Raises:
        TypeError: If an input is not a JAX array.
        ValueError: If ``observations`` is empty, exceeds the documented
            scan-length ceiling (``_HORDE_SEQUENCE_MAX_STEPS``), or the other
            step arrays do not share its leading length.
    """
    num_steps = _require_horde_sequence_length("observations", observations)
    _require_horde_matching_length("cumulants", cumulants, expected=num_steps)
    _require_horde_matching_length(
        "next_observations", next_observations, expected=num_steps
    )

    def step_fn(
        carry: MultiHeadMLPState,
        inputs: tuple[Array, Array, Array],
    ) -> tuple[MultiHeadMLPState, tuple[Array, Array, Array, Array]]:
        l_state = carry
        obs, cums, next_obs = inputs
        result = horde.update(l_state, obs, cums, next_obs)
        return result.state, (
            result.per_demon_metrics,
            result.td_errors,
            result.head_updates_applied,
            result.update_applied,
        )

    t0 = time.time()
    final_state, (
        per_demon_metrics,
        td_errors,
        head_updates_applied,
        updates_applied,
    ) = jax.lax.scan(step_fn, state, (observations, cumulants, next_observations))
    # Traced calls defer execution; concrete results must finish before timing.
    if not isinstance(per_demon_metrics, jax.core.Tracer):
        per_demon_metrics.block_until_ready()
    elapsed = time.time() - t0
    # Host-only clocks are narrowed while carried through the traced scan.
    final_state = final_state.replace(  # type: ignore[attr-defined]
        birth_timestamp=state.birth_timestamp,
        uptime_s=state.uptime_s + elapsed,
    )

    return HordeLearningResult(  # type: ignore[call-arg]
        state=final_state,
        per_demon_metrics=per_demon_metrics,
        td_errors=td_errors,
        head_updates_applied=head_updates_applied,
        updates_applied=updates_applied,
    )


def run_mixed_horde_learning_loop(
    horde: MixedHorde,
    state: MixedHordeState,
    observations: Array,
    cumulants: Array,
    next_observations: Array,
) -> MixedHordeLearningResult:
    """Run a mixed Horde learning loop using ``jax.lax.scan``.

    Raises:
        TypeError: If an input is not a JAX array.
        ValueError: If ``observations`` is empty, exceeds the documented
            scan-length ceiling (``_HORDE_SEQUENCE_MAX_STEPS``), or the other
            step arrays do not share its leading length.
    """
    num_steps = _require_horde_sequence_length("observations", observations)
    _require_horde_matching_length("cumulants", cumulants, expected=num_steps)
    _require_horde_matching_length(
        "next_observations", next_observations, expected=num_steps
    )

    def step_fn(
        carry: MixedHordeState,
        inputs: tuple[Array, Array, Array],
    ) -> tuple[MixedHordeState, tuple[Array, Array, Array, Array]]:
        obs, cums, next_obs = inputs
        result = horde.update(carry, obs, cums, next_obs)
        return result.state, (
            result.per_demon_metrics,
            result.td_errors,
            result.head_updates_applied,
            result.update_applied,
        )

    t0 = time.time()
    final_state, (
        per_demon_metrics,
        td_errors,
        head_updates_applied,
        updates_applied,
    ) = jax.lax.scan(step_fn, state, (observations, cumulants, next_observations))
    if not isinstance(per_demon_metrics, jax.core.Tracer):
        per_demon_metrics.block_until_ready()
    elapsed = time.time() - t0
    final_state = _restore_mixed_horde_host_clocks(
        final_state, state, elapsed=elapsed
    )
    return MixedHordeLearningResult(  # type: ignore[call-arg]
        state=final_state,
        per_demon_metrics=per_demon_metrics,
        td_errors=td_errors,
        head_updates_applied=head_updates_applied,
        updates_applied=updates_applied,
    )


def run_horde_learning_loop_final_state(
    horde: HordeLearner,
    state: MultiHeadMLPState,
    observations: Array,
    cumulants: Array,
    next_observations: Array,
) -> MultiHeadMLPState:
    """Run a Horde scan and return only the final learner state.

    Throughput benchmarks use this helper to avoid materializing the full
    metrics trace when only the final state is needed.

    Raises:
        TypeError: If an input is not a JAX array.
        ValueError: If ``observations`` is empty, exceeds the documented
            scan-length ceiling (``_HORDE_SEQUENCE_MAX_STEPS``), or the other
            step arrays do not share its leading length.
    """
    num_steps = _require_horde_sequence_length("observations", observations)
    _require_horde_matching_length("cumulants", cumulants, expected=num_steps)
    _require_horde_matching_length(
        "next_observations", next_observations, expected=num_steps
    )

    def step_fn(
        carry: MultiHeadMLPState,
        inputs: tuple[Array, Array, Array],
    ) -> tuple[MultiHeadMLPState, None]:
        obs, cums, next_obs = inputs
        result = horde.update(carry, obs, cums, next_obs)
        return result.state, None

    t0 = time.time()
    final_state, _ = jax.lax.scan(
        step_fn,
        state,
        (observations, cumulants, next_observations),
    )
    if not isinstance(final_state.step_count, jax.core.Tracer):
        final_state.step_count.block_until_ready()
    elapsed = time.time() - t0
    # The scan carries host clocks through the traced update and narrows them
    # to float32. Restore the incoming Python values and add this scan's time
    # to the host uptime base.
    return cast(
        MultiHeadMLPState,
        final_state.replace(  # type: ignore[attr-defined]
            birth_timestamp=state.birth_timestamp,
            uptime_s=state.uptime_s + elapsed,
        ),
    )


def run_horde_learning_loop_batched(
    horde: HordeLearner,
    observations: Array,
    cumulants: Array,
    next_observations: Array,
    keys: Array,
) -> BatchedHordeResult:
    """Run Horde learning loop across seeds using ``jax.vmap``.

    Each seed produces an independently initialized state. All seeds
    share the same observations, cumulants, and next observations.

    Args:
        horde: Horde learner
        observations: Shared observations, shape ``(num_steps, feature_dim)``
        cumulants: Shared cumulants, shape ``(num_steps, n_demons)``
        next_observations: Shared next observations,
            shape ``(num_steps, feature_dim)``
        keys: JAX random keys, shape ``(n_seeds,)`` or ``(n_seeds, 2)``

    Returns:
        BatchedHordeResult with batched states, per-demon metrics, and TD errors
    """
    feature_dim = observations.shape[1]

    def single_run(key: Array) -> tuple[MultiHeadMLPState, Array, Array, Array, Array]:
        init_state = horde.init(feature_dim, key)
        result = run_horde_learning_loop(
            horde, init_state, observations, cumulants, next_observations
        )
        return (
            result.state,
            result.per_demon_metrics,
            result.td_errors,
            result.head_updates_applied,
            result.updates_applied,
        )

    t0 = time.time()
    (
        batched_states,
        batched_metrics,
        batched_td_errors,
        batched_head_updates_applied,
        batched_updates_applied,
    ) = jax.vmap(single_run)(keys)
    if not isinstance(batched_metrics, jax.core.Tracer):
        batched_metrics.block_until_ready()
    elapsed = time.time() - t0
    batched_states = batched_states.replace(  # type: ignore[attr-defined]
        uptime_s=batched_states.uptime_s + elapsed
    )

    return BatchedHordeResult(  # type: ignore[call-arg]
        states=batched_states,
        per_demon_metrics=batched_metrics,
        td_errors=batched_td_errors,
        head_updates_applied=batched_head_updates_applied,
        updates_applied=batched_updates_applied,
    )
