# mypy: disable-error-code="call-arg"
"""Public Step 2 kernel.

The Step 2 surface exposes the current packaged learner:
target-structure UPGD.  It is a single learner with online hidden-feature
utility, low-utility perturbation, ObGD-bounded updates, and vector-output
heads.  It is not a theorem of universal representation learning; it is the
current development-selected kernel for the supervised Step 2 acceptance
matrix.

For retained class-view memory, Step 2 also exposes a JAX fixed-budget
prototype memory and a packaged UPGD-memory learner that updates both the
differentiable UPGD path and the memory path every step. Their current
contracts are exercised in ``tests/test_prototype_memory.py`` and
``tests/test_upgd_memory.py``.
"""

from __future__ import annotations

import math
import operator
from dataclasses import asdict, dataclass
from fractions import Fraction
from numbers import Real
from typing import Any, Literal, SupportsIndex, cast

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array

from alberta_framework._float32 import round_real_to_float32_with_ratio
from alberta_framework._scan_resources import ScanBudget, require_scan_steps
from alberta_framework._seed_validation import require_jax_seed
from alberta_framework.core.associative_memory import (
    AssociativeFeatureFamily,
    AssociativeMemoryConfig,
    AssociativeMemoryLearner,
    run_associative_memory_arrays,
)
from alberta_framework.core.prototype_memory import (
    PrototypeMemoryConfig,
    PrototypeMemoryLearner,
)
from alberta_framework.core.temporal_context import (
    TemporalContextConfig,
    TemporalContextFeaturizer,
)
from alberta_framework.core.upgd import UPGDLearner, UPGDState, run_upgd_arrays
from alberta_framework.core.upgd_memory import UPGDMemoryConfig, UPGDMemoryLearner
from alberta_framework.steps._smoke_record_validation import require_step_shape
from alberta_framework.streams.out_of_class import (
    CompositionalStream,
    FrequencyMismatchStream,
    OutOfClassPolynomialStream,
)

Step2StreamName = Literal["polynomial", "frequency", "compositional"]
Step2ReadoutMode = Literal[
    "linear_mse",
    "softmax_ce",
    "adaptive_simplex",
    "factorized_simplex",
    "adaptive_factorized_simplex",
    "two_timescale_simplex",
]
Step2HybridReadoutMode = Literal["linear_mse", "softmax_ce"]

_VALID_STEP2_STREAMS: frozenset[str] = frozenset(
    {"polynomial", "frequency", "compositional"}
)
_VALID_STEP2_READOUT_MODES: frozenset[str] = frozenset(
    {
        "linear_mse",
        "softmax_ce",
        "adaptive_simplex",
        "factorized_simplex",
        "adaptive_factorized_simplex",
        "two_timescale_simplex",
    }
)
_VALID_STEP2_LOSS_NORMALIZATIONS: frozenset[str] = frozenset(
    {"target_structure", "target_density"}
)
_STEP2_KERNEL_CONFIG_KEYS = frozenset(
    {
        "feature_dim",
        "n_heads",
        "hidden_sizes",
        "stream",
        "readout_mode",
        "step_size",
        "loss_normalization",
        "context_length",
        "noise_std",
    }
)
_STEP2_STRICT_DIGIT_CONFIG_KEYS = frozenset(
    {"n_heads", "hidden_sizes", "step_size"}
)
_STEP2_MEMORY_CONFIG_KEYS = frozenset(
    {
        "feature_dim",
        "n_classes",
        "slots_per_class",
        "update_rate",
        "novelty_threshold",
        "bandwidth",
    }
)
_STEP2_ASSOCIATIVE_CONFIG_KEYS = frozenset(
    {
        "vocab_size",
        "block_size",
        "suffix_length",
        "feature_family",
        "max_features",
        "write_lr",
        "retention",
        "utility_lr",
        "utility_decay",
        "min_weight",
        "max_weight",
        "logit_scale",
        "normalize_by_weight",
        "adaptive_feature_family",
        "adaptive_window",
        "adaptive_budget",
        "scope_lr",
        "budget_lr",
        "initial_budget_fraction",
        "min_effective_budget",
        "scope_logit_clip",
    }
)
_INT32_MAX = 2**31 - 1
# Public last-fit in tests is 128 smoke steps. Origin accepted INT32_MAX
# and looped range(steps) with no last-fit reject — hang, not leftover INT32 math.
_STEP2_LOOP_BUDGET = ScanBudget("Step 2 host loop", maximum_steps=10_000)
_STEP2_LOOP_MAX_STEPS = _STEP2_LOOP_BUDGET.maximum_steps
_ACTUAL_INT_TYPES = frozenset({int, *(np.dtype(code).type for code in "bBhHiIlLqQpP")})
_ACTUAL_FLOAT_TYPES = frozenset(
    {
        float,
        Fraction,
        np.dtype("e").type,
        np.dtype("f").type,
        np.dtype("d").type,
        np.dtype("g").type,
    }
)
_ALLOWED_REAL_TYPES = _ACTUAL_INT_TYPES | _ACTUAL_FLOAT_TYPES


def _require_exact_str(name: object, value: object) -> str:
    if type(name) is not str:
        raise ValueError("name must be an exact string")
    if type(value) is not str:
        raise ValueError(f"{name} must be an exact string")
    return value


def _require_exact_keys(
    config_name: object,
    payload: object,
    expected: frozenset[str],
) -> None:
    host_config = _require_exact_str("config_name", config_name)
    if type(payload) is not dict:
        raise ValueError(f"{host_config} payload must be an exact dict")
    if any(type(key) is not str for key in payload):
        raise ValueError(f"{host_config} payload keys must be exact strings")
    if set(payload) != expected:
        raise ValueError(f"{host_config} payload keys must be exactly the expected keys")


def _require_serialized_fields(
    config_name: str,
    payload: dict[str, object],
    *,
    integers: tuple[str, ...] = (),
    numbers: tuple[str, ...] = (),
    booleans: tuple[str, ...] = (),
    strings: tuple[str, ...] = (),
    integer_lists: tuple[str, ...] = (),
    number_lists: tuple[str, ...] = (),
) -> None:
    """Require JSON-primitive field identities after the exact schema gate."""
    for name in integers:
        if type(payload[name]) is not int:
            raise ValueError(f"serialized {name} must be a JSON integer")
    for name in numbers:
        if type(payload[name]) is not float:
            raise ValueError(f"serialized {name} must be a JSON number")
    for name in booleans:
        if type(payload[name]) is not bool:
            raise ValueError(f"serialized {name} must be a JSON boolean")
    for name in strings:
        if type(payload[name]) is not str:
            raise ValueError(f"serialized {name} must be a JSON string")
    for name in integer_lists:
        value = payload[name]
        if type(value) is not list:
            raise ValueError(f"serialized {name} must be a JSON array")
        if any(type(item) is not int for item in cast(list[object], value)):
            raise ValueError(f"serialized {name} values must be JSON integers")
    for name in number_lists:
        value = payload[name]
        if type(value) is not list:
            raise ValueError(f"serialized {name} must be a JSON array")
        if any(type(item) is not float for item in cast(list[object], value)):
            raise ValueError(f"serialized {name} values must be JSON numbers")


def finite_real_and_float32(name: str, value: object) -> tuple[Real, int, int, float]:
    """Return the original real, exact ratio, and finite binary32 rounding."""
    actual_type = type(value)
    if actual_type not in _ALLOWED_REAL_TYPES:
        mro = type.__getattribute__(actual_type, "__mro__")
        has_real_lineage = actual_type is not bool and any(
            base is int or base is float or base is Fraction for base in mro
        )
        requirement = "finite" if has_real_lineage else "a real number"
        raise ValueError(f"{name} must be {requirement}")
    real = cast(Real, value)
    try:
        numerator, denominator, narrowed = round_real_to_float32_with_ratio(real)
    except (FloatingPointError, OverflowError, TypeError, ValueError):
        raise ValueError(f"{name} must narrow to a finite float32") from None
    if not math.isfinite(narrowed):
        raise ValueError(f"{name} must narrow to a finite float32")
    return real, numerator, denominator, narrowed


def canonical_float32_storage(value: object, narrowed: float) -> float:
    actual_type = type(value)
    if (actual_type is int or actual_type is float) and (
        bool(narrowed != 0.0) or value == 0
    ):
        return float(cast(int | float, value))
    return float(narrowed)


def _require_real(name: str, value: object) -> float:
    real, _, _, narrowed = finite_real_and_float32(name, value)
    return canonical_float32_storage(real, narrowed)


def _require_unit_interval(name: str, value: object) -> float:
    real, numerator, denominator, narrowed = finite_real_and_float32(name, value)
    if (
        real < 0.0
        or not real <= 1.0
        or numerator < 0
        or numerator > denominator
        or narrowed < 0.0
        or not narrowed <= 1.0
    ):
        raise ValueError(f"{name} must be in [0, 1]")
    return canonical_float32_storage(real, narrowed)


def _require_half_open_unit_interval(name: str, value: object) -> float:
    real, numerator, denominator, narrowed = finite_real_and_float32(name, value)
    if (
        real <= 0.0
        or not real <= 1.0
        or numerator <= 0
        or numerator > denominator
        or narrowed <= 0.0
        or not narrowed <= 1.0
    ):
        raise ValueError(f"{name} must be in (0, 1]")
    return canonical_float32_storage(real, narrowed)


def _require_nonnegative_real(name: str, value: object) -> float:
    real, numerator, _, narrowed = finite_real_and_float32(name, value)
    if real < 0.0 or numerator < 0 or narrowed < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return canonical_float32_storage(real, narrowed)


def _require_positive_real(name: str, value: object) -> float:
    real, numerator, _, narrowed = finite_real_and_float32(name, value)
    if real <= 0.0 or numerator <= 0 or narrowed <= 0.0:
        raise ValueError(f"{name} must be positive in float32 execution sink")
    return canonical_float32_storage(real, narrowed)


def _require_int(
    name: str,
    value: object,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    actual_type = type(value)
    if actual_type not in _ACTUAL_INT_TYPES:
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


def _require_step2_loop_steps(name: str, value: object, *, minimum: int = 1) -> int:
    """Reject collection/smoke lengths above the public last-fit before ``range``."""
    if type(minimum) is not int or minimum not in (1, 2):
        raise ValueError("Step 2 loop minimum must be one or two")
    try:
        steps = require_scan_steps(name, value, _STEP2_LOOP_BUDGET)
    except ValueError:
        raise ValueError(
            f"{name} must be an integer in [{minimum}, {_STEP2_LOOP_MAX_STEPS}]"
        ) from None
    if steps < minimum:
        raise ValueError(
            f"{name} must be an integer in [{minimum}, {_STEP2_LOOP_MAX_STEPS}]"
        )
    return steps


def _require_bool(name: str, value: object) -> bool:
    """Require an actual builtin bool (``__class__`` spoofing is ignored)."""
    if type(value) is not bool:
        raise ValueError(f"{name} must be a built-in bool")
    return value


def _require_typed_key(name: str, value: object) -> Array:
    """Require one scalar typed JAX key before stream dispatch."""
    actual_type = type(value)
    if not (
        issubclass(actual_type, jax.Array)
        or issubclass(actual_type, jax.core.Tracer)
    ):
        raise ValueError(f"{name} must be a typed JAX PRNG key")
    key = cast(Array, value)
    if key.shape != () or not jax.dtypes.issubdtype(  # type: ignore[attr-defined]
        key.dtype, jax.dtypes.prng_key
    ):
        raise ValueError(f"{name} must be a scalar typed JAX PRNG key")
    return key


def _validate_step2_kernel_config(config: Step2KernelConfig) -> None:
    if type(config) is not Step2KernelConfig:
        raise ValueError("config must be an exact Step2KernelConfig")
    feature_dim = _require_int(
        "feature_dim", config.feature_dim, minimum=1, maximum=_INT32_MAX
    )
    n_heads = _require_int(
        "n_heads", config.n_heads, minimum=1, maximum=_INT32_MAX
    )
    if type(config.hidden_sizes) is not tuple:
        raise ValueError(
            "hidden_sizes must be a tuple of integers"
        )
    canonical_hidden: list[int] = []
    for h in config.hidden_sizes:
        canonical_hidden.append(
            _require_int(
                "hidden_sizes element", h, minimum=1, maximum=_INT32_MAX
            )
        )
    if type(config.stream) is not str or config.stream not in _VALID_STEP2_STREAMS:
        raise ValueError(
            "unknown Step 2 stream field; "
            f"expected one of {sorted(_VALID_STEP2_STREAMS)}"
        )
    if config.stream == "polynomial" and feature_dim < 3:
        raise ValueError("feature_dim must be at least 3 for the polynomial stream")
    if (
        type(config.readout_mode) is not str
        or config.readout_mode not in _VALID_STEP2_READOUT_MODES
    ):
        raise ValueError(
            "unknown Step 2 readout_mode field; "
            f"expected one of {sorted(_VALID_STEP2_READOUT_MODES)}"
        )
    if (
        type(config.loss_normalization) is not str
        or config.loss_normalization not in _VALID_STEP2_LOSS_NORMALIZATIONS
    ):
        raise ValueError(
            "unknown Step 2 loss_normalization field; "
            f"expected one of {sorted(_VALID_STEP2_LOSS_NORMALIZATIONS)}"
        )
    step_size = _require_nonnegative_real("step_size", config.step_size)
    context_length = _require_int(
        "context_length",
        config.context_length,
        minimum=1,
        maximum=_INT32_MAX,
    )
    noise_std = _require_nonnegative_real("noise_std", config.noise_std)
    object.__setattr__(config, "feature_dim", feature_dim)
    object.__setattr__(config, "n_heads", n_heads)
    object.__setattr__(config, "hidden_sizes", tuple(canonical_hidden))
    object.__setattr__(config, "step_size", step_size)
    object.__setattr__(config, "context_length", context_length)
    object.__setattr__(config, "noise_std", noise_std)


def _validate_step2_strict_digit_config(config: Step2StrictDigitReadoutConfig) -> None:
    if type(config) is not Step2StrictDigitReadoutConfig:
        raise ValueError("config must be an exact Step2StrictDigitReadoutConfig")
    n_heads = _require_int(
        "n_heads", config.n_heads, minimum=1, maximum=_INT32_MAX
    )
    if type(config.hidden_sizes) is not tuple:
        raise ValueError(
            "hidden_sizes must be a tuple of integers"
        )
    canonical_hidden: list[int] = []
    for h in config.hidden_sizes:
        canonical_hidden.append(
            _require_int(
                "hidden_sizes element", h, minimum=1, maximum=_INT32_MAX
            )
        )
    step_size = _require_nonnegative_real("step_size", config.step_size)
    object.__setattr__(config, "n_heads", n_heads)
    object.__setattr__(config, "hidden_sizes", tuple(canonical_hidden))
    object.__setattr__(config, "step_size", step_size)


def _validate_step2_memory_config(config: Step2MemoryConfig) -> None:
    if type(config) is not Step2MemoryConfig:
        raise ValueError("config must be an exact Step2MemoryConfig")
    feature_dim = _require_int(
        "feature_dim", config.feature_dim, minimum=1, maximum=_INT32_MAX
    )
    n_classes = _require_int(
        "n_classes", config.n_classes, minimum=2, maximum=_INT32_MAX
    )
    slots_per_class = _require_int(
        "slots_per_class",
        config.slots_per_class,
        minimum=1,
        maximum=_INT32_MAX,
    )
    update_rate = _require_half_open_unit_interval("update_rate", config.update_rate)
    novelty_threshold = _require_nonnegative_real(
        "novelty_threshold",
        config.novelty_threshold,
    )
    bandwidth = _require_positive_real("bandwidth", config.bandwidth)
    object.__setattr__(config, "feature_dim", feature_dim)
    object.__setattr__(config, "n_classes", n_classes)
    object.__setattr__(config, "slots_per_class", slots_per_class)
    object.__setattr__(config, "update_rate", update_rate)
    object.__setattr__(config, "novelty_threshold", novelty_threshold)
    object.__setattr__(config, "bandwidth", bandwidth)


@dataclass(frozen=True)
class Step2KernelConfig:
    """Config for the public Step 2 UPGD kernel."""

    feature_dim: int = 8
    n_heads: int = 3
    hidden_sizes: tuple[int, ...] = (32,)
    stream: Step2StreamName = "polynomial"
    readout_mode: Step2ReadoutMode = "linear_mse"
    step_size: float = 0.03
    loss_normalization: Literal["target_structure", "target_density"] = (
        "target_structure"
    )
    context_length: int = 128
    noise_std: float = 0.05

    def __post_init__(self) -> None:
        """Reject invalid parameters and canonicalize scalars."""
        _validate_step2_kernel_config(self)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        payload = asdict(self)
        payload["hidden_sizes"] = list(self.hidden_sizes)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> Step2KernelConfig:
        """Reconstruct from :meth:`to_dict` output."""
        _require_exact_keys(cls.__name__, payload, _STEP2_KERNEL_CONFIG_KEYS)
        _require_serialized_fields(
            cls.__name__,
            payload,
            integers=("feature_dim", "n_heads", "context_length"),
            numbers=("step_size", "noise_std"),
            strings=("stream", "readout_mode", "loss_normalization"),
            integer_lists=("hidden_sizes",),
        )
        config = dict(payload)
        config["hidden_sizes"] = tuple(cast(list[int], config["hidden_sizes"]))
        return cls(**cast(Any, config))


@dataclass(frozen=True)
class Step2StrictDigitReadoutConfig:
    """Config for the strict one-branch digit/readout Step 2 learner.

    ``step_size=0.018`` is a frozen empirical calibration for the
    sklearn-digits stream family, not a derived value; see
    :meth:`UPGDLearner.step2_strict_digit_readout_default` for the full set
    of frozen constants and the two-timescale readout it configures.
    """

    n_heads: int = 10
    hidden_sizes: tuple[int, ...] = (64, 64)
    step_size: float = 0.018

    def __post_init__(self) -> None:
        """Reject invalid parameters and canonicalize scalars."""
        _validate_step2_strict_digit_config(self)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        payload = asdict(self)
        payload["hidden_sizes"] = list(self.hidden_sizes)
        return payload

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, object],
    ) -> Step2StrictDigitReadoutConfig:
        """Reconstruct from :meth:`to_dict` output."""
        _require_exact_keys(cls.__name__, payload, _STEP2_STRICT_DIGIT_CONFIG_KEYS)
        _require_serialized_fields(
            cls.__name__,
            payload,
            integers=("n_heads",),
            numbers=("step_size",),
            integer_lists=("hidden_sizes",),
        )
        config = dict(payload)
        config["hidden_sizes"] = tuple(cast(list[int], config["hidden_sizes"]))
        return cls(**cast(Any, config))


@dataclass(frozen=True)
class Step2MemoryConfig:
    """Config for the public Step 2 retained-view memory."""

    feature_dim: int = 784
    n_classes: int = 10
    slots_per_class: int = 20
    update_rate: float = 0.3
    novelty_threshold: float = 0.08
    bandwidth: float = 0.01

    def __post_init__(self) -> None:
        """Reject invalid parameters and canonicalize scalars."""
        _validate_step2_memory_config(self)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> Step2MemoryConfig:
        """Reconstruct from :meth:`to_dict` output."""
        _require_exact_keys(cls.__name__, payload, _STEP2_MEMORY_CONFIG_KEYS)
        _require_serialized_fields(
            cls.__name__,
            payload,
            integers=("feature_dim", "n_classes", "slots_per_class"),
            numbers=("update_rate", "novelty_threshold", "bandwidth"),
        )
        return cls(**cast(Any, payload))


@dataclass(frozen=True)
class Step2AssociativeConfig:
    """Config for the Step 2 fast/slow associative sequence learner."""

    vocab_size: int = 16
    block_size: int = 8
    suffix_length: int = 4
    feature_family: AssociativeFeatureFamily = "token_suffix_pair"
    max_features: int = 512
    write_lr: float = 1.0
    retention: float = 0.80
    utility_lr: float = 0.10
    utility_decay: float = 0.995
    min_weight: float = 0.02
    max_weight: float = 8.0
    logit_scale: float = 4.0
    normalize_by_weight: bool = True
    adaptive_feature_family: bool = False
    adaptive_window: bool = False
    adaptive_budget: bool = False
    scope_lr: float = 0.05
    budget_lr: float = 0.05
    initial_budget_fraction: float = 0.5
    min_effective_budget: int = 1
    scope_logit_clip: float = 8.0

    def __post_init__(self) -> None:
        """Reject invalid parameters and canonicalize via the core config."""
        core = self.to_core_config()
        for name in _STEP2_ASSOCIATIVE_CONFIG_KEYS:
            object.__setattr__(self, name, getattr(core, name))

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> Step2AssociativeConfig:
        """Reconstruct from :meth:`to_dict` output."""
        _require_exact_keys(cls.__name__, payload, _STEP2_ASSOCIATIVE_CONFIG_KEYS)
        _require_serialized_fields(
            cls.__name__,
            payload,
            integers=(
                "vocab_size",
                "block_size",
                "suffix_length",
                "max_features",
                "min_effective_budget",
            ),
            numbers=(
                "write_lr",
                "retention",
                "utility_lr",
                "utility_decay",
                "min_weight",
                "max_weight",
                "logit_scale",
                "scope_lr",
                "budget_lr",
                "initial_budget_fraction",
                "scope_logit_clip",
            ),
            booleans=(
                "normalize_by_weight",
                "adaptive_feature_family",
                "adaptive_window",
                "adaptive_budget",
            ),
            strings=("feature_family",),
        )
        return cls(**cast(Any, payload))

    def to_core_config(self) -> AssociativeMemoryConfig:
        """Return the core associative-memory config."""
        return AssociativeMemoryConfig(
            vocab_size=self.vocab_size,
            block_size=self.block_size,
            suffix_length=self.suffix_length,
            feature_family=self.feature_family,
            max_features=self.max_features,
            write_lr=self.write_lr,
            retention=self.retention,
            utility_lr=self.utility_lr,
            utility_decay=self.utility_decay,
            min_weight=self.min_weight,
            max_weight=self.max_weight,
            logit_scale=self.logit_scale,
            normalize_by_weight=self.normalize_by_weight,
            adaptive_feature_family=self.adaptive_feature_family,
            adaptive_window=self.adaptive_window,
            adaptive_budget=self.adaptive_budget,
            scope_lr=self.scope_lr,
            budget_lr=self.budget_lr,
            initial_budget_fraction=self.initial_budget_fraction,
            min_effective_budget=self.min_effective_budget,
            scope_logit_clip=self.scope_logit_clip,
        )


@dataclass(frozen=True)
class Step2HybridConfig:
    """Config for the public Step 2 UPGD plus memory learner.

    Fields mirror
    :class:`~alberta_framework.core.upgd_memory.UPGDMemoryConfig`
    one-for-one; see that class for per-field semantics.  The knobs fall
    into four groups:

    1. Output-head plasticity pressure — ``upgd_head_loss_pressure_*``
       (extra head step-size when the fast/slow loss ratio spikes) and
       ``upgd_head_repetition_*`` (extra head step-size while the target
       vector repeats).
    2. Prototype-memory geometry and allocation —
       ``slots_per_class``, ``memory_update_rate``,
       ``initial_novelty_threshold`` with its online adaptation
       (``novelty_adaptation_rate``, ``target_allocation_rate``), and
       ``memory_bandwidth``.
    3. Learned memory-vs-UPGD blending — the ``*_logit_*`` coefficients
       and ``reliability_decay``.
    4. The causal target-trace prior — ``target_trace_*``, applied only
       during updates so held-out prediction stays observation-based.
    """

    feature_dim: int = 784
    n_heads: int = 10
    hidden_sizes: tuple[int, ...] = (64,)
    readout_mode: Step2HybridReadoutMode = "softmax_ce"
    upgd_step_size: float = 0.03
    upgd_head_step_size_multiplier: float = 1.0
    upgd_head_bias_step_size_multiplier: float = 1.0
    upgd_head_loss_pressure_gate_ratio: float = 0.0
    upgd_head_loss_pressure_multiplier: float = 0.0
    upgd_head_loss_pressure_warmup_steps: int = 0
    upgd_head_repetition_multiplier: float = 0.0
    upgd_head_repetition_decay: float = 0.9
    upgd_head_repetition_delta_threshold: float = 0.05
    upgd_head_repetition_pressure_threshold: float = 0.0
    upgd_head_repetition_warmup_steps: int = 0
    slots_per_class: int = 20
    memory_update_rate: float = 0.3
    initial_novelty_threshold: float = 0.08
    memory_bandwidth: float = 0.01
    initial_memory_logit: float = 0.0
    memory_logit_step_size: float = 0.25
    confidence_logit_scale: float = 2.0
    reliability_logit_scale: float = 8.0
    reliability_decay: float = 0.98
    target_trace_blend_scale: float = 0.8
    target_trace_pressure_threshold: float = 0.5
    novelty_adaptation_rate: float = 0.02
    target_allocation_rate: float = 0.18

    def __post_init__(self) -> None:
        """Canonicalize through the exact core config and preflight resources."""
        core = make_step2_hybrid_learner(self).config
        for name in self.__dataclass_fields__:
            object.__setattr__(self, name, getattr(core, name))

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        payload = asdict(self)
        payload["hidden_sizes"] = list(self.hidden_sizes)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> Step2HybridConfig:
        """Reconstruct from :meth:`to_dict` output."""
        expected = frozenset(cls.__dataclass_fields__)
        _require_exact_keys(cls.__name__, payload, expected)
        integer_fields = (
            "feature_dim",
            "n_heads",
            "upgd_head_loss_pressure_warmup_steps",
            "upgd_head_repetition_warmup_steps",
            "slots_per_class",
        )
        _require_serialized_fields(
            cls.__name__,
            payload,
            integers=integer_fields,
            numbers=tuple(
                name
                for name in expected
                if name not in {*integer_fields, "hidden_sizes", "readout_mode"}
            ),
            strings=("readout_mode",),
            integer_lists=("hidden_sizes",),
        )
        config = dict(payload)
        config["hidden_sizes"] = tuple(cast(list[int], config["hidden_sizes"]))
        return cls(**cast(Any, config))


@dataclass(frozen=True)
class Step2TemporalContextConfig:
    """Config for the packaged phase-context UPGD stressor kernel.

    ``periods`` drives the sin/cos clock features of
    :class:`~alberta_framework.core.temporal_context.TemporalContextConfig`:
    each period contributes one sin/cos pair, and with phase products
    enabled (as :func:`make_step2_temporal_context` does) every pair is
    also multiplied against each input channel.  The 13-period grid spans
    drift timescales from 32 to 192 steps — denser at short periods
    (8-step spacing through 96) and coarser above.  It is a fixed
    hyperparameter grid, not a derived quantity.
    """

    feature_dim: int = 12
    n_heads: int = 1
    hidden_sizes: tuple[int, ...] = (64,)
    step_size: float = 0.03
    periods: tuple[float, ...] = (
        32.0,
        40.0,
        48.0,
        56.0,
        64.0,
        72.0,
        80.0,
        88.0,
        96.0,
        112.0,
        128.0,
        160.0,
        192.0,
    )

    def __post_init__(self) -> None:
        """Validate exact schema and derived phase-product resources."""
        feature_dim = _require_int(
            "feature_dim", self.feature_dim, minimum=1, maximum=_INT32_MAX
        )
        n_heads = _require_int(
            "n_heads", self.n_heads, minimum=1, maximum=_INT32_MAX
        )
        if type(self.hidden_sizes) is not tuple:
            raise ValueError("hidden_sizes must be an exact tuple")
        hidden_sizes = tuple(
            _require_int("hidden_sizes element", value, minimum=1, maximum=_INT32_MAX)
            for value in self.hidden_sizes
        )
        step_size = _require_nonnegative_real("step_size", self.step_size)
        if type(self.periods) is not tuple:
            raise ValueError("periods must be an exact tuple")
        periods = tuple(_require_positive_real("period", value) for value in self.periods)
        phase_dim = 2 * len(periods)
        output_dim = feature_dim + phase_dim + phase_dim * feature_dim
        if output_dim > _INT32_MAX or 4 * output_dim > _INT32_MAX:
            raise ValueError("derived temporal feature bytes must fit signed int32")
        object.__setattr__(self, "feature_dim", feature_dim)
        object.__setattr__(self, "n_heads", n_heads)
        object.__setattr__(self, "hidden_sizes", hidden_sizes)
        object.__setattr__(self, "step_size", step_size)
        object.__setattr__(self, "periods", periods)
        UPGDLearner.step2_default(
            n_heads=n_heads,
            hidden_sizes=hidden_sizes,
            step_size=step_size,
        )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        payload = asdict(self)
        payload["hidden_sizes"] = list(self.hidden_sizes)
        payload["periods"] = list(self.periods)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> Step2TemporalContextConfig:
        """Reconstruct from :meth:`to_dict` output."""
        expected = frozenset(cls.__dataclass_fields__)
        _require_exact_keys(cls.__name__, payload, expected)
        _require_serialized_fields(
            cls.__name__,
            payload,
            integers=("feature_dim", "n_heads"),
            numbers=("step_size",),
            integer_lists=("hidden_sizes",),
            number_lists=("periods",),
        )
        config = dict(payload)
        config["hidden_sizes"] = tuple(cast(list[int], config["hidden_sizes"]))
        config["periods"] = tuple(cast(list[float], config["periods"]))
        return cls(**cast(Any, config))


def _require_closed_json_object(
    name: str, value: object, *, max_nodes: int
) -> dict[str, Any]:
    """Require an acyclic tree of exact built-in JSON identities."""
    if type(value) is not dict:
        raise ValueError(f"{name} must be an actual dict")
    active_containers: set[int] = set()
    stack: list[tuple[bool, object]] = [(True, value)]
    nodes = 0
    pending = 1
    while stack:
        entering, item = stack.pop()
        if not entering:
            active_containers.remove(id(item))
            continue
        nodes += 1
        pending -= 1
        if nodes > max_nodes:
            raise ValueError(f"{name} exceeds the learner config node limit")
        if type(item) is dict:
            identity = id(item)
            if identity in active_containers:
                raise ValueError(f"{name} must be an acyclic JSON object")
            active_containers.add(identity)
            mapping = cast(dict[object, object], item)
            if any(type(key) is not str for key in mapping):
                raise ValueError(f"{name} keys must be exact strings")
            if nodes + pending + len(mapping) > max_nodes:
                raise ValueError(f"{name} exceeds the learner config node limit")
            stack.append((False, item))
            pending += len(mapping)
            stack.extend((True, child) for child in mapping.values())
        elif type(item) is list:
            identity = id(item)
            if identity in active_containers:
                raise ValueError(f"{name} must be an acyclic JSON object")
            active_containers.add(identity)
            sequence = cast(list[object], item)
            if nodes + pending + len(sequence) > max_nodes:
                raise ValueError(f"{name} exceeds the learner config node limit")
            stack.append((False, item))
            pending += len(sequence)
            stack.extend((True, child) for child in sequence)
        elif item is None or type(item) in (str, bool, int):
            continue
        elif type(item) is float:
            if not math.isfinite(item):
                raise ValueError(f"{name} floats must be finite")
        else:
            raise ValueError(f"{name} must contain only exact JSON identities")
    return cast(dict[str, Any], value)


def _exact_json_matches(actual: object, expected: object) -> bool:
    """Compare exact JSON identities without bool/int or signed-zero aliases."""
    stack: list[tuple[object, object]] = [(actual, expected)]
    while stack:
        left, right = stack.pop()
        if type(left) is not type(right):
            return False
        if type(left) is dict:
            left_mapping = cast(dict[str, object], left)
            right_mapping = cast(dict[str, object], right)
            if set(left_mapping) != set(right_mapping):
                return False
            stack.extend(
                (left_mapping[key], right_mapping[key]) for key in right_mapping
            )
        elif type(left) is list:
            left_list = cast(list[object], left)
            right_list = cast(list[object], right)
            if len(left_list) != len(right_list):
                return False
            stack.extend(zip(left_list, right_list, strict=True))
        elif type(left) is float:
            left_float = cast(float, left)
            right_float = cast(float, right)
            if left_float != right_float or math.copysign(
                1.0, left_float
            ) != math.copysign(1.0, right_float):
                return False
        elif left != right:
            return False
    return True


def _validated_learner_config(
    value: object,
    expected: dict[str, Any],
    *,
    max_nodes: int,
    projection: str,
) -> dict[str, Any]:
    """Bind the recorded learner identity to the record's own config.

    The closed-JSON walk runs first so hostile leaves never reach an
    equality hook; its node budget also stops a shared-subtree payload
    from expanding exponentially before the projection comparison.  The
    fresh projection is stored, so later mutation of the caller's dict
    cannot rewrite the frozen record.
    """
    _require_closed_json_object("learner_config", value, max_nodes=max_nodes)
    if not _exact_json_matches(value, expected):
        raise ValueError(
            f"learner_config must match the exact {projection} projection"
        )
    return expected


@dataclass(frozen=True)
class Step2SmokeResult:
    """Summary returned by :func:`run_step2_smoke`."""

    config: Step2KernelConfig
    steps: int
    seed: int
    final_window_mse: float
    metrics_shape: tuple[int, ...]
    finite: bool
    learner_config: dict[str, Any]

    def __post_init__(self) -> None:
        if type(self.config) is not Step2KernelConfig:
            raise ValueError("config must be an exact Step2KernelConfig")
        object.__setattr__(
            self, "steps", _require_int("steps", self.steps, minimum=1, maximum=_INT32_MAX)
        )
        object.__setattr__(self, "seed", require_jax_seed(self.seed, name="seed"))
        object.__setattr__(
            self,
            "metrics_shape",
            require_step_shape("metrics_shape", self.metrics_shape, steps=self.steps),
        )
        object.__setattr__(
            self,
            "final_window_mse",
            _require_real("final_window_mse", self.final_window_mse),
        )
        object.__setattr__(self, "finite", _require_bool("finite", self.finite))
        object.__setattr__(
            self,
            "learner_config",
            _validated_learner_config(
                self.learner_config,
                make_step2_learner(self.config).to_config(),
                # The UPGD projection is a fixed-size dict plus one list
                # entry per hidden layer; size the walk budget to that
                # worst legitimate projection.
                max_nodes=512 + len(self.config.hidden_sizes),
                projection="Step2KernelConfig",
            ),
        )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        payload = asdict(self)
        payload["config"] = self.config.to_dict()
        payload["metrics_shape"] = list(self.metrics_shape)
        return payload


@dataclass(frozen=True)
class Step2AssociativeSmokeResult:
    """Summary returned by :func:`run_step2_associative_smoke`."""

    config: Step2AssociativeConfig
    steps: int
    seed: int
    initial_window_nll: float
    final_window_nll: float
    metrics_shape: tuple[int, ...]
    finite: bool
    learner_config: dict[str, object]

    def __post_init__(self) -> None:
        if type(self.config) is not Step2AssociativeConfig:
            raise ValueError("config must be an exact Step2AssociativeConfig")
        object.__setattr__(
            self, "steps", _require_int("steps", self.steps, minimum=1, maximum=_INT32_MAX)
        )
        object.__setattr__(self, "seed", require_jax_seed(self.seed, name="seed"))
        object.__setattr__(
            self,
            "metrics_shape",
            require_step_shape("metrics_shape", self.metrics_shape, steps=self.steps),
        )
        object.__setattr__(
            self,
            "initial_window_nll",
            _require_real("initial_window_nll", self.initial_window_nll),
        )
        object.__setattr__(
            self,
            "final_window_nll",
            _require_real("final_window_nll", self.final_window_nll),
        )
        object.__setattr__(self, "finite", _require_bool("finite", self.finite))
        object.__setattr__(
            self,
            "learner_config",
            _validated_learner_config(
                self.learner_config,
                make_step2_associative_learner(self.config).to_config(),
                # The associative projection is one fixed-size config dict.
                max_nodes=128,
                projection="Step2AssociativeConfig",
            ),
        )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        payload = asdict(self)
        payload["config"] = self.config.to_dict()
        payload["metrics_shape"] = list(self.metrics_shape)
        return payload


def _exact_config_or_default(name: str, value: object, expected: type[Any]) -> Any:
    """Return one exact config without invoking supplied truthiness hooks."""
    if value is None:
        return expected()
    if type(value) is not expected:
        raise ValueError(f"{name} must be an exact {expected.__name__}")
    return value


def make_step2_learner(config: Step2KernelConfig | None = None) -> UPGDLearner:
    """Create the packaged Step 2 target-structure UPGD learner."""
    cfg = cast(Step2KernelConfig, _exact_config_or_default("config", config, Step2KernelConfig))
    return UPGDLearner.step2_default(
        n_heads=cfg.n_heads,
        hidden_sizes=cfg.hidden_sizes,
        loss_normalization=cfg.loss_normalization,
        readout_mode=cfg.readout_mode,
        step_size=cfg.step_size,
    )


def make_step2_strict_digit_readout_learner(
    config: Step2StrictDigitReadoutConfig | None = None,
) -> UPGDLearner:
    """Create the strict online-MSE digit/readout Step 2 learner.

    This is the heavier two-timescale simplex branch selected for
    sklearn-digits-style one-hot online classification streams.  The broad
    supervised default remains :func:`make_step2_learner`.
    """
    cfg = cast(
        Step2StrictDigitReadoutConfig,
        _exact_config_or_default("config", config, Step2StrictDigitReadoutConfig),
    )
    return UPGDLearner.step2_strict_digit_readout_default(
        n_heads=cfg.n_heads,
        hidden_sizes=cfg.hidden_sizes,
        step_size=cfg.step_size,
    )


def make_step2_memory_learner(
    config: Step2MemoryConfig | None = None,
) -> PrototypeMemoryLearner:
    """Create the packaged Step 2 retained-view memory learner."""
    cfg = cast(Step2MemoryConfig, _exact_config_or_default("config", config, Step2MemoryConfig))
    return PrototypeMemoryLearner(
        PrototypeMemoryConfig(
            feature_dim=cfg.feature_dim,
            n_classes=cfg.n_classes,
            slots_per_class=cfg.slots_per_class,
            update_rate=cfg.update_rate,
            novelty_threshold=cfg.novelty_threshold,
            bandwidth=cfg.bandwidth,
        )
    )


def make_step2_associative_learner(
    config: Step2AssociativeConfig | None = None,
) -> AssociativeMemoryLearner:
    """Create the Step 2 fast/slow associative sequence learner."""
    cfg = cast(
        Step2AssociativeConfig,
        _exact_config_or_default("config", config, Step2AssociativeConfig),
    )
    return AssociativeMemoryLearner(cfg.to_core_config())


def make_step2_hybrid_learner(
    config: Step2HybridConfig | None = None,
) -> UPGDMemoryLearner:
    """Create the Step 2 UPGD plus adaptive prototype-memory learner."""
    cfg = cast(Step2HybridConfig, _exact_config_or_default("config", config, Step2HybridConfig))
    return UPGDMemoryLearner(
        UPGDMemoryConfig(
            feature_dim=cfg.feature_dim,
            n_heads=cfg.n_heads,
            hidden_sizes=cfg.hidden_sizes,
            readout_mode=cfg.readout_mode,
            upgd_step_size=cfg.upgd_step_size,
            upgd_head_step_size_multiplier=cfg.upgd_head_step_size_multiplier,
            upgd_head_bias_step_size_multiplier=(
                cfg.upgd_head_bias_step_size_multiplier
            ),
            upgd_head_loss_pressure_gate_ratio=(
                cfg.upgd_head_loss_pressure_gate_ratio
            ),
            upgd_head_loss_pressure_multiplier=(
                cfg.upgd_head_loss_pressure_multiplier
            ),
            upgd_head_loss_pressure_warmup_steps=(
                cfg.upgd_head_loss_pressure_warmup_steps
            ),
            upgd_head_repetition_multiplier=(
                cfg.upgd_head_repetition_multiplier
            ),
            upgd_head_repetition_decay=cfg.upgd_head_repetition_decay,
            upgd_head_repetition_delta_threshold=(
                cfg.upgd_head_repetition_delta_threshold
            ),
            upgd_head_repetition_pressure_threshold=(
                cfg.upgd_head_repetition_pressure_threshold
            ),
            upgd_head_repetition_warmup_steps=(
                cfg.upgd_head_repetition_warmup_steps
            ),
            slots_per_class=cfg.slots_per_class,
            memory_update_rate=cfg.memory_update_rate,
            initial_novelty_threshold=cfg.initial_novelty_threshold,
            memory_bandwidth=cfg.memory_bandwidth,
            initial_memory_logit=cfg.initial_memory_logit,
            memory_logit_step_size=cfg.memory_logit_step_size,
            confidence_logit_scale=cfg.confidence_logit_scale,
            reliability_logit_scale=cfg.reliability_logit_scale,
            reliability_decay=cfg.reliability_decay,
            target_trace_blend_scale=cfg.target_trace_blend_scale,
            target_trace_pressure_threshold=cfg.target_trace_pressure_threshold,
            novelty_adaptation_rate=cfg.novelty_adaptation_rate,
            target_allocation_rate=cfg.target_allocation_rate,
        )
    )


def make_step2_temporal_context(
    config: Step2TemporalContextConfig | None = None,
) -> TemporalContextFeaturizer:
    """Create the packaged causal phase-product context featurizer."""
    cfg = cast(
        Step2TemporalContextConfig,
        _exact_config_or_default("config", config, Step2TemporalContextConfig),
    )
    return TemporalContextFeaturizer(
        TemporalContextConfig(
            input_dim=cfg.feature_dim,
            include_raw=True,
            include_ema=False,
            include_delta=False,
            include_phase_products=True,
            ema_decay=0.96,
            periods=cfg.periods,
        )
    )


def make_step2_temporal_learner(
    config: Step2TemporalContextConfig | None = None,
) -> UPGDLearner:
    """Create UPGD configured for temporal-context features."""
    cfg = cast(
        Step2TemporalContextConfig,
        _exact_config_or_default("config", config, Step2TemporalContextConfig),
    )
    return UPGDLearner.step2_default(
        n_heads=cfg.n_heads,
        hidden_sizes=cfg.hidden_sizes,
        step_size=cfg.step_size,
    )


def make_step2_stream(
    config: Step2KernelConfig | None = None,
) -> OutOfClassPolynomialStream | FrequencyMismatchStream | CompositionalStream:
    """Construct a representative Step 2 stream for integration testing."""
    cfg = cast(Step2KernelConfig, _exact_config_or_default("config", config, Step2KernelConfig))
    if cfg.stream == "polynomial":
        return OutOfClassPolynomialStream(
            feature_dim=cfg.feature_dim,
            n_tasks=cfg.n_heads,
            context_length=cfg.context_length,
            noise_std=cfg.noise_std,
        )
    if cfg.stream == "frequency":
        return FrequencyMismatchStream(
            feature_dim=cfg.feature_dim,
            n_tasks=cfg.n_heads,
            context_length=cfg.context_length,
            noise_std=cfg.noise_std,
        )
    if cfg.stream == "compositional":
        return CompositionalStream(
            feature_dim=cfg.feature_dim,
            n_tasks=cfg.n_heads,
            context_length=cfg.context_length,
            noise_std=cfg.noise_std,
        )
    msg = "unknown Step 2 stream"
    raise ValueError(msg)


def collect_step2_arrays(
    stream: Any,
    *,
    steps: int,
    key: Array,
) -> tuple[Array, Array]:
    """Collect a small Step 2 stream into observation/target arrays.

    This helper is for smoke tests and downstream integration probes.  Canonical
    experiments use their dedicated runners so they can capture full metadata,
    baselines, and paired seed statistics.
    """
    steps = _require_step2_loop_steps("steps", steps)
    if type(stream) not in (
        OutOfClassPolynomialStream,
        FrequencyMismatchStream,
        CompositionalStream,
    ):
        raise ValueError("stream must be an exact packaged Step 2 stream")
    key = _require_typed_key("key", key)
    feature_dim = int(stream.feature_dim)
    target_dim = int(stream.target_dim)
    output_bytes = 4 * steps * (feature_dim + target_dim)
    if output_bytes > _INT32_MAX:
        raise ValueError("derived Step 2 collection bytes must fit signed int32")
    state = stream.init(key)
    observations = []
    targets = []
    for idx in range(steps):
        timestep, state = stream.step(state, jnp.array(idx))
        observations.append(timestep.observation)
        targets.append(timestep.target)
    return jnp.stack(observations), jnp.stack(targets)


def _step2_pre_update_squared_errors(
    learner: UPGDLearner,
    state: UPGDState,
    observations: Array,
    targets: Array,
) -> Array:
    """Per-step mean squared error of the prediction made before each update."""

    def step_fn(carry: UPGDState, inputs: tuple[Array, Array]) -> tuple[UPGDState, Array]:
        observation, target = inputs
        prediction = learner.predict(carry, observation)
        squared_error = jnp.mean(jnp.square(prediction - target))
        return learner.update(carry, observation, target).state, squared_error

    _, squared_errors = jax.lax.scan(step_fn, state, (observations, targets))
    return squared_errors


def run_step2_smoke(
    config: Step2KernelConfig | None = None,
    *,
    steps: int = 128,
    seed: int = 0,
    final_window: int = 32,
) -> Step2SmokeResult:
    """Run a tiny deterministic Step 2 integration probe.

    The smoke probe verifies initialization, vector-target updates, finite
    utility/perturbation metrics, and config serialization.  It is not a
    canonical MLP comparison.
    """
    steps = _require_step2_loop_steps("steps", steps)
    seed = require_jax_seed(seed, name="seed")
    final_window = _require_int("final_window", final_window, minimum=1, maximum=steps)
    cfg = cast(Step2KernelConfig, _exact_config_or_default("config", config, Step2KernelConfig))
    learner = make_step2_learner(cfg)
    stream = make_step2_stream(cfg)
    data_key, learner_key = jr.split(jr.key(seed, impl="threefry2x32"))
    observations, targets = collect_step2_arrays(stream, steps=steps, key=data_key)
    state = learner.init(cfg.feature_dim, learner_key)
    result = run_upgd_arrays(learner, state, observations, targets)
    result.metrics.block_until_ready()
    # ``metrics[:, 0]`` is the UPGD training loss (``0.5 * SSE / denominator``,
    # whose denominator depends on the readout's loss normalization), not the
    # mean squared prediction error Step 1 reports under the same field name.
    # Measure the pre-update MSE directly, exactly as Step 1 does.
    squared_errors = _step2_pre_update_squared_errors(learner, state, observations, targets)
    squared_errors.block_until_ready()
    window = squared_errors[-final_window:]
    final_window_mse = float(jnp.mean(window))
    return Step2SmokeResult(
        config=cfg,
        steps=steps,
        seed=seed,
        final_window_mse=final_window_mse,
        metrics_shape=tuple(int(dim) for dim in result.metrics.shape),
        finite=bool(jnp.all(jnp.isfinite(result.metrics))),
        learner_config=learner.to_config(),
    )


def run_step2_associative_smoke(
    config: Step2AssociativeConfig | None = None,
    *,
    steps: int = 128,
    seed: int = 0,
    window: int = 32,
) -> Step2AssociativeSmokeResult:
    """Run a deterministic associative-memory integration probe.

    This is a package-quality smoke test for the sequence-memory path, not a
    replacement for the external sparse key-value recall protocols, which are
    not shipped in this fork. It repeats a small set of contexts so a healthy
    associative table should lower NLL over time.
    """
    cfg = cast(
        Step2AssociativeConfig,
        _exact_config_or_default("config", config, Step2AssociativeConfig),
    )
    steps = _require_step2_loop_steps("steps", steps, minimum=2)
    seed = require_jax_seed(seed, name="seed")
    window = _require_int("window", window, minimum=1, maximum=steps // 2)
    pattern_count = min(8, max(2, steps // 8))
    key = jr.key(seed, impl="threefry2x32")
    patterns = jr.randint(
        key,
        (pattern_count, cfg.block_size),
        minval=0,
        maxval=cfg.vocab_size,
        dtype=jnp.int32,
    )
    pattern_ids = jnp.arange(steps, dtype=jnp.int32) % pattern_count
    contexts = patterns[pattern_ids]
    labels_by_pattern = (
        patterns[:, -1] + 3 * patterns[:, -2] + patterns[:, 0]
    ) % cfg.vocab_size
    labels = labels_by_pattern[pattern_ids].astype(jnp.int32)
    learner = make_step2_associative_learner(cfg)
    state = learner.init()
    result = run_associative_memory_arrays(learner, state, contexts, labels)
    result.metrics.block_until_ready()
    losses = result.metrics[:, 0]
    initial_window_nll = float(jnp.mean(losses[:window]))
    final_window_nll = float(jnp.mean(losses[-window:]))
    return Step2AssociativeSmokeResult(
        config=cfg,
        steps=steps,
        seed=seed,
        initial_window_nll=initial_window_nll,
        final_window_nll=final_window_nll,
        metrics_shape=tuple(int(dim) for dim in result.metrics.shape),
        finite=bool(
            jnp.all(jnp.isfinite(result.metrics))
            & jnp.all(jnp.isfinite(result.predictions))
        ),
        learner_config=learner.to_config(),
    )
