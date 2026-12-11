"""Pavlovian / classical-conditioning streams for GVF prediction testbeds.

Implements the classical-conditioning testbed envisioned in Step 3 of the
Alberta Plan: predicting unconditioned-stimulus (US) arrival from the
conditioned-stimulus (CS) given a fixed CS->US delay. The Horde then
learns multi-horizon "anticipation" curves indexed by ``gamma``.

Trial structure
---------------
- An **inter-trial interval (ITI)** of random length separates trials.
- A trial begins by activating one of the CSes designated as active for
  the current phase. The CS stays on for ``cs_duration`` steps.
- ``cs_us_delay`` steps after CS *onset*, the US fires (target = 1.0)
  with probability ``cs_us_contingency``. Other steps emit target 0.0.
- ``cs_active`` is the tuple of CS indices that can act as the *primary*
  trial CS in this phase. ``compound_index`` (>= 0) adds a second CS
  that fires *together* with the primary CS — used for blocking.

Animal-learning scenarios
-------------------------
- Acquisition: CS reliably predicts US (contingency = 1.0).
- Extinction: CS no longer paired with US (contingency = 0.0).
- Reacquisition: acquisition -> extinction -> acquisition.
- Partial reinforcement: contingency in (0, 1).
- Blocking (Kamin): pretrain CS_0 alone, then compound (CS_0, CS_1)
  paired with US. CS_1 acquires no association — it is "blocked".

References
----------
- Sutton, R.S., et al. (2011). "Horde: A Scalable Real-time Architecture
  for Learning Knowledge from Unsupervised Sensorimotor Interaction."
- Pavlov, I.P. (1927). "Conditioned Reflexes."
- Rescorla, R.A. & Wagner, A.R. (1972). "A theory of Pavlovian
  conditioning: Variations in the effectiveness of reinforcement and
  nonreinforcement."
- Kamin, L.J. (1969). "Predictability, surprise, attention, and
  conditioning."
"""

from __future__ import annotations

import math
from fractions import Fraction
from numbers import Real
from typing import Any, cast

import chex
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jaxtyping import Int, PRNGKeyArray

from alberta_framework._float32 import (
    round_real_to_float32,
    round_real_to_float32_with_ratio,
)
from alberta_framework.core.types import TimeStep
from alberta_framework.streams.base import ScanStream  # noqa: F401  (re-exported)

_INT32_MAX = 2**31 - 1
_FLOAT32_MAX = np.finfo(np.float32).max
_ACTUAL_INT_TYPES: frozenset[type] = frozenset(
    {int, *(np.dtype(code).type for code in "bBhHiIlLqQpP")}
)
_ACTUAL_FLOAT_TYPES: frozenset[type] = frozenset(
    {float, Fraction, *(np.dtype(code).type for code in ("e", "f", "d", "g"))}
)
_ALLOWED_REAL_TYPES: frozenset[type] = _ACTUAL_INT_TYPES | _ACTUAL_FLOAT_TYPES


def _has_exact_type(value: object, allowed: frozenset[type]) -> bool:
    """Match a concrete type without invoking an untrusted metaclass hook."""
    actual_type = type(value)
    return any(actual_type is allowed_type for allowed_type in allowed)


def _require_pavlovian_resources(
    *, n_phases: int, n_cs: int, n_distractors: int
) -> None:
    """Preflight all persistent JAX arrays owned by the stream and its state."""
    static_scalars = n_phases * n_cs + 4 * n_phases
    # State owns feature countdowns, four int32 counters, and one two-word key.
    state_scalars = n_cs + n_distractors + 6
    total_scalars = static_scalars + state_scalars
    if total_scalars > _INT32_MAX:
        raise ValueError("Pavlovian persistent scalar count must fit signed int32")
    if 4 * total_scalars > _INT32_MAX:
        raise ValueError("Pavlovian persistent byte count must fit signed int32")


def _pavlovian_persistent_bytes(
    *, n_phases: int, n_cs: int, n_distractors: int
) -> int:
    """Named persist already counted inside ``_require_pavlovian_resources``."""
    static_scalars = n_phases * n_cs + 4 * n_phases
    state_scalars = n_cs + n_distractors + 6
    return 4 * (static_scalars + state_scalars)


def _pavlovian_step_result_extras_bytes(*, n_cs: int, n_distractors: int) -> int:
    """Returned ``TimeStep`` extras excluding persist.

    Nested persist is already counted in the simultaneous persist copies.
    These extras are the published observation and target leaves.
    """
    return 4 * (n_cs + n_distractors) + 4


def _pavlovian_step_working_set_bytes(
    *, n_phases: int, n_cs: int, n_distractors: int
) -> int:
    """Source persist, proposed persist, committed persist, and returned extras."""
    return 3 * _pavlovian_persistent_bytes(
        n_phases=n_phases, n_cs=n_cs, n_distractors=n_distractors
    ) + _pavlovian_step_result_extras_bytes(n_cs=n_cs, n_distractors=n_distractors)


def _preflight_pavlovian_step_working_set(
    *, n_phases: int, n_cs: int, n_distractors: int
) -> None:
    """Reject a step envelope the host cannot name in signed int32."""
    if _pavlovian_step_working_set_bytes(
        n_phases=n_phases, n_cs=n_cs, n_distractors=n_distractors
    ) > _INT32_MAX:
        raise ValueError(
            "Pavlovian step working set byte count must fit signed int32"
        )


def _require_finite_real(
    value: object,
    *,
    name: str,
    nonnegative: bool = False,
) -> float:
    """Return a finite real, rejecting bools, NaN, and infinities."""
    # Exact-type whitelist prevents ``__class__`` spoofing and hostile
    # ``as_integer_ratio`` subclasses from reaching the narrowing routine.
    if type(value) is bool or not _has_exact_type(value, _ALLOWED_REAL_TYPES):
        raise ValueError(f"{name} must be a finite real")
    real_value = cast(Real, value)
    try:
        number = float(real_value)
    except Exception as error:
        raise ValueError(f"{name} must be a finite real") from error
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite real")
    if nonnegative and number < 0.0:
        raise ValueError(f"{name} must be a non-negative finite real")
    return number


def _require_nonnegative_float32(value: object, *, name: str) -> float:
    """Return the value rounded to the stream's non-negative float32 domain.

    Host-finite values that overflow float32 are rejected. Positive values
    below the float32 subnormal range are accepted as exact zero, matching the
    noise-free trajectory they produce in the stream's float32 arithmetic.
    """
    # Exact-type whitelist rejects hostile subclasses before ``as_integer_ratio``
    # is ever consulted — mirrors the world-model ensemble gate.
    if type(value) is bool or not _has_exact_type(value, _ALLOWED_REAL_TYPES):
        raise ValueError(f"{name} must be a non-negative finite real")
    real_value = cast(Real, value)
    try:
        is_negative = bool(real_value < 0)
    except Exception as error:
        raise ValueError(f"{name} must be a non-negative finite real") from error
    if is_negative:
        raise ValueError(f"{name} must be a non-negative finite real")
    try:
        narrowed = round_real_to_float32(real_value)
    except Exception as error:
        raise ValueError(
            f"{name} must remain finite when rounded to float32"
        ) from error
    if not bool(np.isfinite(narrowed)):
        raise ValueError(
            f"{name} must remain finite when rounded to float32"
        )
    return narrowed


def _require_unit_interval(value: object, *, name: str) -> float:
    """Return a probability valid in both exact-host and float32 domains.

    An interior probability (``0 < p < 1``) that narrows to a float32
    endpoint is rejected: the step kernel compares a float32 uniform draw
    against the stored value, so ``1 - 1e-9`` stored as ``1.0`` would
    reinforce every trial and ``1e-50`` stored as ``0.0`` would never
    reinforce, silently turning partial reinforcement into acquisition or
    extinction. Exact endpoints and representable neighbours stay legal.
    """
    if type(value) is bool or not _has_exact_type(value, _ALLOWED_REAL_TYPES):
        raise ValueError(f"{name} must be in [0, 1]")
    try:
        numerator, denominator, narrowed = round_real_to_float32_with_ratio(
            cast(Real, value)
        )
    except Exception as error:
        raise ValueError(f"{name} must be in [0, 1]") from error
    if not 0 <= numerator <= denominator or not 0.0 <= narrowed <= 1.0:
        raise ValueError(f"{name} must be in [0, 1]")
    if 0 < numerator < denominator and narrowed in (0.0, 1.0):
        raise ValueError(
            f"{name} must not be an interior probability that narrows "
            "to a float32 endpoint"
        )
    return narrowed


def _require_state_array(
    value: Any,
    *,
    name: str,
    shape: tuple[int, ...],
    dtype: jnp.dtype,
) -> Array:
    array = jnp.asarray(value)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if array.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}")
    return array


def _require_typed_threefry_key(value: object, *, name: str) -> Array:
    """Require one typed scalar Threefry key without accepting legacy words."""
    try:
        key = jnp.asarray(value)
        implementation = str(jr.key_impl(value))  # type: ignore[arg-type]
        words = jr.key_data(value)  # type: ignore[arg-type]
    except Exception as error:
        raise TypeError(
            f"{name} must be a typed scalar threefry2x32 key"
        ) from error
    if (
        key.shape != ()
        or implementation != "threefry2x32"
        or words.shape != (2,)
        or words.dtype != jnp.uint32
    ):
        raise TypeError(f"{name} must be a typed scalar threefry2x32 key")
    return key


def _require_builtin_int(
    value: object,
    *,
    name: str,
    minimum: int,
    maximum: int = _INT32_MAX,
) -> int:
    """Return a built-in int at or above ``minimum``; reject bool and numpy ints."""
    if type(value) is not int:
        raise ValueError(f"{name} must be a built-in integer")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    if value > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return value

# =============================================================================
# State and phase descriptors
# =============================================================================


@chex.dataclass(frozen=True)
class PavlovianPhase:
    """One phase of a Pavlovian protocol.

    Each phase declares which CSes are active, the contingency between the
    primary CS and the US, and (optionally) a compound CS that fires with
    the primary CS.

    Attributes:
        name: Human-readable phase name (e.g. ``"acquisition"``).
        n_steps: Number of time steps spent in this phase.
        cs_us_contingency: Probability ``P(US | trial onset)`` for this
            phase. ``1.0`` is full reinforcement, ``0.0`` is extinction.
        cs_active: Tuple of CS indices that are *eligible* to start a
            trial in this phase. One of these is sampled per trial.
        compound_index: Index of an additional CS that fires together
            with the trial CS during this phase. ``-1`` disables the
            compound. Used to construct Kamin-style blocking phases.
    """

    name: str
    n_steps: int
    cs_us_contingency: float
    cs_active: tuple[int, ...]
    compound_index: int = -1

    def __post_init__(self) -> None:
        if type(self.name) is not str or not self.name:
            raise ValueError("phase name must be a non-empty exact string")
        _require_builtin_int(self.n_steps, name="n_steps", minimum=1)
        try:
            contingency = _require_unit_interval(
                self.cs_us_contingency, name="cs_us_contingency"
            )
        except ValueError:
            raise ValueError("cs_us_contingency must be a finite probability in [0, 1]") from None
        object.__setattr__(self, "cs_us_contingency", contingency)
        if type(self.cs_active) is not tuple:
            raise ValueError("cs_active must be an exact tuple")
        if not self.cs_active:
            raise ValueError("cs_active must contain at least one CS index")
        if any(
            type(index) is not int or index < 0 or index > _INT32_MAX
            for index in self.cs_active
        ):
            raise ValueError(
                "cs_active indices must be non-negative built-in integers fitting signed int32"
            )
        if len(set(self.cs_active)) != len(self.cs_active):
            raise ValueError("cs_active indices must be unique")
        _require_builtin_int(self.compound_index, name="compound_index", minimum=-1)


@chex.dataclass(frozen=True)
class PavlovianState:
    """Mutable state for ``ClassicalConditioningStream``.

    All fields are JAX arrays so the state is a valid pytree and can be
    threaded through ``jax.lax.scan``.

    Attributes:
        key: JAX PRNG key for stochastic choices (CS selection,
            contingency sampling, ITI length, distractors, noise).
        cs_active_steps_remaining: Per-CS countdown of remaining "on"
            steps (shape ``(n_cs,)``). A CS is considered active
            (indicator = 1) whenever this is > 0.
        us_pending_steps_remaining: Steps until the scheduled US fires.
            ``0`` means the US fires *this* step; ``-1`` means no US is
            scheduled.
        phase_idx: Index of the currently active phase in ``phases``.
        step_in_phase: Steps elapsed within the current phase. Resets
            on phase transition.
        n_distractor_active: Per-distractor countdown of remaining "on"
            steps (shape ``(n_distractors,)``).
        iti_steps_remaining: Steps until the next trial may start.
            ``0`` means a trial may start this step.
    """

    key: PRNGKeyArray
    cs_active_steps_remaining: Int[Array, " n_cs"]
    us_pending_steps_remaining: Int[Array, ""]
    phase_idx: Int[Array, ""]
    step_in_phase: Int[Array, ""]
    n_distractor_active: Int[Array, " n_distractors"]
    iti_steps_remaining: Int[Array, ""]


# =============================================================================
# Stream
# =============================================================================


class ClassicalConditioningStream:
    """Pavlovian classical-conditioning stream with phased non-stationarity.

    Generates a temporally uniform stream of ``(observation, target)``
    pairs in which:

    - ``observation`` is a ``(n_cs + n_distractors,)`` vector of
      indicator features (0/1) plus Gaussian noise.
    - ``target`` is a single scalar US indicator (1.0 if the US fires
      this step, 0.0 otherwise).

    Trial dynamics, per step:

    1. Phase selection: ``phase_idx`` advances after ``phase.n_steps``
       steps in that phase.
    2. ITI: while ``iti_steps_remaining > 0`` and no CS is active, no
       trial may start.
    3. Trial onset: when ITI elapses and no CS is currently active, a
       primary CS is sampled uniformly from the phase's
       ``cs_active`` indices. The US is scheduled to fire
       ``cs_us_delay`` steps later with probability
       ``phase.cs_us_contingency``. The compound CS (if any) is
       activated alongside the primary CS.
    4. Distractors fire independently each step with probability
       ``distractor_prob`` and stay on for ``cs_duration`` steps.
    5. The US fires this step iff
       ``us_pending_steps_remaining == 0``.

    The stream is fully JIT-compatible: branching uses ``jnp.where`` so
    the same step graph runs every iteration.

    Attributes:
        feature_dim: ``n_cs + n_distractors``.
        n_cs: Number of CS features.
        n_distractors: Number of distractor features.
        cs_us_delay: Steps from CS onset to US fire.
        cs_duration: How many steps a CS stays active.
        iti_min: Minimum ITI (steps).
        iti_max: Maximum ITI (steps, inclusive).
        noise_std: Std of Gaussian observation noise, canonicalized to
            float32. Positive values below the float32 subnormal range
            become exact zero. Draws whose noisy observation exceeds the
            float32 range saturate to its signed finite limit.
        distractor_prob: Per-step probability that an idle distractor
            fires.
        phases: Tuple of ``PavlovianPhase``.
    """

    def __init__(
        self,
        phases: tuple[PavlovianPhase, ...],
        n_cs: int = 1,
        n_distractors: int = 0,
        cs_us_delay: int = 5,
        cs_duration: int = 1,
        iti_min: int = 5,
        iti_max: int = 20,
        noise_std: float = 0.05,
        distractor_prob: float = 0.05,
    ):
        """Construct a classical-conditioning stream.

        Args:
            phases: Ordered tuple of phases (e.g. acquisition then
                extinction). Must be non-empty. Total steps in the
                stream are ``sum(p.n_steps for p in phases)``; the
                last phase is repeated indefinitely once steps exceed
                the declared total.
            n_cs: Number of distinct CS features.
            n_distractors: Number of distractor features (never paired
                with the US).
            cs_us_delay: Steps from CS onset to US fire. Must be
                positive so the US is causally predictable from the CS.
            cs_duration: Number of steps a CS stays active after onset.
                ``1`` is the standard punctate CS.
            iti_min: Minimum inter-trial interval (steps).
            iti_max: Maximum inter-trial interval (steps, inclusive).
            noise_std: Gaussian noise added to the observation features.
                Accepted values are rounded to float32; positive values below
                its subnormal range become exact zero.
            distractor_prob: Per-step probability that an idle
                distractor turns on.

        Raises:
            ValueError: if ``phases`` is empty, an integer knob is not a
                built-in int in its domain, the ITI range is malformed,
                any phase references a CS index that does not exist, a
                phase contingency is not a finite real in ``[0, 1]``, or
                ``noise_std`` / ``distractor_prob`` is not a legal
                scientific scalar, or ``noise_std`` becomes non-finite when
                rounded to the stream's float32 execution dtype.
        """
        if type(phases) is not tuple or not phases:
            raise ValueError("phases must be a non-empty exact tuple")
        n_cs = _require_builtin_int(n_cs, name="n_cs", minimum=1)
        n_distractors = _require_builtin_int(
            n_distractors, name="n_distractors", minimum=0
        )
        cs_us_delay = _require_builtin_int(cs_us_delay, name="cs_us_delay", minimum=1)
        cs_duration = _require_builtin_int(cs_duration, name="cs_duration", minimum=1)
        iti_min = _require_builtin_int(
            iti_min,
            name="iti_min",
            minimum=0,
            maximum=_INT32_MAX - 1,
        )
        iti_max = _require_builtin_int(
            iti_max,
            name="iti_max",
            minimum=0,
            maximum=_INT32_MAX - 1,
        )
        if iti_max < iti_min:
            raise ValueError(f"need 0 <= iti_min <= iti_max, got {iti_min}, {iti_max}")
        noise_std = _require_nonnegative_float32(noise_std, name="noise_std")
        distractor_prob = _require_unit_interval(
            distractor_prob, name="distractor_prob"
        )

        feature_dim = int(n_cs) + int(n_distractors)
        if feature_dim > _INT32_MAX:
            raise ValueError("feature_dim must fit signed int32")
        _require_pavlovian_resources(
            n_phases=len(phases),
            n_cs=n_cs,
            n_distractors=n_distractors,
        )
        _preflight_pavlovian_step_working_set(
            n_phases=len(phases),
            n_cs=n_cs,
            n_distractors=n_distractors,
        )

        canonical_phases: list[PavlovianPhase] = []
        for phase in phases:
            if type(phase) is not PavlovianPhase:
                raise ValueError("each phase must be an exact PavlovianPhase")
            if type(phase.name) is not str:
                raise ValueError("phase name must be a string")
            try:
                contingency = _require_unit_interval(
                    phase.cs_us_contingency, name="cs_us_contingency"
                )
            except ValueError as error:
                raise ValueError(
                    f"phase {phase.name!r} cs_us_contingency must be in [0, 1]"
                ) from error
            n_steps = _require_builtin_int(phase.n_steps, name="n_steps", minimum=1)
            compound_index = _require_builtin_int(
                phase.compound_index, name="compound_index", minimum=-1
            )
            if type(phase.cs_active) is not tuple:
                raise ValueError("phase cs_active must be a tuple of integers")
            for cs_idx in phase.cs_active:
                if type(cs_idx) is not int:
                    raise ValueError(
                        f"phase {phase.name!r} cs_active index must be a built-in integer"
                    )
                if not (0 <= cs_idx < n_cs):
                    raise ValueError(
                        f"phase {phase.name!r} references cs_active index out of range"
                    )
            if compound_index >= n_cs:
                raise ValueError(
                    f"phase {phase.name!r} has compound_index out of range"
                )
            canonical_phases.append(
                PavlovianPhase(
                    name=phase.name,
                    n_steps=n_steps,
                    cs_us_contingency=contingency,
                    cs_active=phase.cs_active,
                    compound_index=compound_index,
                )
            )

        phases = tuple(canonical_phases)

        self._phases = tuple(phases)
        self._n_cs = int(n_cs)
        self._n_distractors = int(n_distractors)
        self._cs_us_delay = int(cs_us_delay)
        self._cs_duration = int(cs_duration)
        self._iti_min = int(iti_min)
        self._iti_max = int(iti_max)
        self._noise_std = float(noise_std)
        self._distractor_prob = float(distractor_prob)

        # Pre-compute JAX arrays for phase fields used inside step().
        self._phase_n_steps = jnp.array([p.n_steps for p in phases], dtype=jnp.int32)
        self._phase_contingency = jnp.array(
            [p.cs_us_contingency for p in phases], dtype=jnp.float32
        )
        self._phase_compound = jnp.array(
            [p.compound_index for p in phases], dtype=jnp.int32
        )
        # Build a per-phase ``(n_phases, n_cs)`` mask so a phase's
        # ``cs_active`` set can be sampled from inside ``jit``.
        cs_active_mask = jnp.zeros((len(phases), n_cs), dtype=jnp.float32)
        cs_active_count = jnp.zeros(len(phases), dtype=jnp.int32)
        for i, phase in enumerate(phases):
            for cs_idx in phase.cs_active:
                cs_active_mask = cs_active_mask.at[i, cs_idx].set(1.0)
            cs_active_count = cs_active_count.at[i].set(len(phase.cs_active))
        self._phase_cs_mask = cs_active_mask
        self._phase_cs_count = cs_active_count

    @property
    def feature_dim(self) -> int:
        """Number of observation features (CS + distractors)."""
        return self._n_cs + self._n_distractors

    @property
    def n_cs(self) -> int:
        """Number of CS features."""
        return self._n_cs

    @property
    def n_distractors(self) -> int:
        """Number of distractor features."""
        return self._n_distractors

    @property
    def n_phases(self) -> int:
        """Number of declared phases."""
        return len(self._phases)

    @property
    def phases(self) -> tuple[PavlovianPhase, ...]:
        """Tuple of declared phases."""
        return self._phases

    @property
    def cs_us_delay(self) -> int:
        """Configured CS-to-US delay."""
        return self._cs_us_delay

    @property
    def cs_duration(self) -> int:
        """Configured CS active duration."""
        return self._cs_duration

    def _require_state_contract(self, state: object) -> PavlovianState:
        """Validate static state structure before indexed JAX operations."""
        if type(state) is not PavlovianState:
            raise TypeError("state must be an actual PavlovianState")
        _require_typed_threefry_key(state.key, name="state.key")
        for name, value, shape in (
            (
                "cs_active_steps_remaining",
                state.cs_active_steps_remaining,
                (self._n_cs,),
            ),
            ("us_pending_steps_remaining", state.us_pending_steps_remaining, ()),
            ("phase_idx", state.phase_idx, ()),
            ("step_in_phase", state.step_in_phase, ()),
            (
                "n_distractor_active",
                state.n_distractor_active,
                (self._n_distractors,),
            ),
            ("iti_steps_remaining", state.iti_steps_remaining, ()),
        ):
            _require_state_array(
                value,
                name=f"state.{name}",
                shape=shape,
                dtype=jnp.dtype(jnp.int32),
            )
        return state

    def _state_values_valid(self, state: PavlovianState) -> Array:
        """Return the dynamic state-domain verdict used for atomic updates."""
        return (
            jnp.all(state.cs_active_steps_remaining >= 0)
            & (state.us_pending_steps_remaining >= -1)
            & (state.phase_idx >= 0)
            & (state.phase_idx < len(self._phases))
            & (state.step_in_phase >= 0)
            & jnp.all(state.n_distractor_active >= 0)
            & (state.iti_steps_remaining >= 0)
        )

    def init(self, key: Array) -> PavlovianState:
        """Initialize stream state.

        Starts at phase 0 with no active CS, no pending US, and a
        freshly sampled ITI (so the first trial does not begin on
        step 0).

        Args:
            key: JAX random key.

        Returns:
            Initial ``PavlovianState``.
        """
        key_array = _require_typed_threefry_key(key, name="key")
        key, k_iti = jr.split(key_array)
        # Pin int32: without a dtype, x64 mode draws an int64 counter that
        # ``step``'s state contract rejects.
        iti = jr.randint(k_iti, (), self._iti_min, self._iti_max + 1, dtype=jnp.int32)
        return PavlovianState(
            key=key,
            cs_active_steps_remaining=jnp.zeros(self._n_cs, dtype=jnp.int32),
            us_pending_steps_remaining=jnp.array(-1, dtype=jnp.int32),
            phase_idx=jnp.array(0, dtype=jnp.int32),
            step_in_phase=jnp.array(0, dtype=jnp.int32),
            n_distractor_active=jnp.zeros(self._n_distractors, dtype=jnp.int32),
            iti_steps_remaining=iti,
        )

    def step(
        self, state: PavlovianState, idx: Array
    ) -> tuple[TimeStep, PavlovianState]:
        """Advance one time step.

        Args:
            state: Current state.
            idx: Step index (unused; phase progression is tracked via
                ``step_in_phase``).

        Returns:
            ``(timestep, new_state)`` where ``timestep.observation`` is
            shape ``(feature_dim,)`` and ``timestep.target`` is shape
            ``(1,)`` containing the US indicator.
        """
        del idx  # unused
        state = self._require_state_contract(state)
        state_valid = self._state_values_valid(state)

        (
            key,
            k_phase_cs,
            k_contingency,
            k_iti,
            k_iti_phase,
            k_distractor,
            k_noise,
        ) = jr.split(state.key, 7)

        n_phases = len(self._phases)

        # ------------------------------------------------------------------
        # 1. Phase progression
        # ------------------------------------------------------------------
        # If we have spent >= n_steps in this phase, advance (clamped).
        cur_phase = jnp.clip(state.phase_idx, 0, n_phases - 1)
        cur_phase_steps = self._phase_n_steps[cur_phase]
        # Only advance phases that have a successor; the final phase repeats.
        on_last_phase = cur_phase >= (n_phases - 1)
        should_advance_phase = (state.step_in_phase >= cur_phase_steps) & (~on_last_phase)
        next_phase = jnp.minimum(cur_phase + 1, n_phases - 1)
        new_phase_idx = jnp.where(should_advance_phase, next_phase, cur_phase)
        new_step_in_phase = jnp.where(
            should_advance_phase, jnp.int32(0), state.step_in_phase
        )

        # On phase transition, cancel any in-flight trial so each phase
        # starts cleanly. This avoids "spillover" US events from the
        # previous phase into the new one.
        cs_pre = jnp.where(
            should_advance_phase,
            jnp.zeros_like(state.cs_active_steps_remaining),
            state.cs_active_steps_remaining,
        )
        us_pending_pre = jnp.where(
            should_advance_phase, jnp.int32(-1), state.us_pending_steps_remaining
        )
        iti_pre = jnp.where(
            should_advance_phase,
            jr.randint(k_iti_phase, (), self._iti_min, self._iti_max + 1),
            state.iti_steps_remaining,
        )

        # Per-phase parameters for THIS step.
        contingency = self._phase_contingency[new_phase_idx]
        compound_idx = self._phase_compound[new_phase_idx]
        cs_mask = self._phase_cs_mask[new_phase_idx]  # shape (n_cs,)
        cs_count = self._phase_cs_count[new_phase_idx]

        # ------------------------------------------------------------------
        # 2. Decide whether a new trial starts this step
        # ------------------------------------------------------------------
        # Decay current CS active counters (don't go below zero). A counter
        # of 1 marks the CS's last "on" step, already emitted; the CS is off
        # this step, so activity is judged on the decayed counter, the same
        # value the observation reports.
        decayed_cs = jnp.maximum(cs_pre - 1, 0)
        any_cs_active = jnp.any(decayed_cs > 0)
        us_in_flight = us_pending_pre >= 0
        idle = (~any_cs_active) & (~us_in_flight)
        iti_done = iti_pre <= 0
        can_start_trial = idle & iti_done & (cs_count > 0)

        # ------------------------------------------------------------------
        # 3. Sample primary CS uniformly from phase's active set
        # ------------------------------------------------------------------
        # Use a Gumbel-style argmax over the CS-active mask so the choice
        # is JIT-friendly and respects the per-phase mask.
        gumbel = jr.gumbel(k_phase_cs, (self._n_cs,))
        # Mask inactive entries with -inf and floor active Gumbel draws at
        # -float32_max so a 0.0 uniform draw (-inf Gumbel) on an active CS
        # still beats every inactive CS.
        masked_gumbel = jnp.where(
            cs_mask > 0.0,
            jnp.maximum(gumbel, jnp.float32(-_FLOAT32_MAX)),
            jnp.float32(-jnp.inf),
        )
        chosen_cs = jnp.argmax(masked_gumbel).astype(jnp.int32)

        # ------------------------------------------------------------------
        # 4. Decide reinforcement and ITI on trial start
        # ------------------------------------------------------------------
        u = jr.uniform(k_contingency)
        will_reinforce = u < contingency
        new_iti = jr.randint(k_iti, (), self._iti_min, self._iti_max + 1)

        # Activate primary CS (and compound, if any)
        chosen_cs_oh = jax.nn.one_hot(chosen_cs, self._n_cs, dtype=jnp.int32)
        compound_oh = jnp.where(
            (compound_idx >= 0),
            jax.nn.one_hot(jnp.maximum(compound_idx, 0), self._n_cs, dtype=jnp.int32),
            jnp.zeros(self._n_cs, dtype=jnp.int32),
        )
        cs_activations = jnp.maximum(chosen_cs_oh, compound_oh) * jnp.int32(
            self._cs_duration
        )

        # ------------------------------------------------------------------
        # 5. Update CS / US / ITI counters
        # ------------------------------------------------------------------
        # On trial start, replace any (zero) decayed counters with full
        # activation. We assume a new trial can only start when no CS is
        # active, so no overwrite of an active counter occurs.
        new_cs_active = jnp.where(
            can_start_trial, cs_activations, decayed_cs
        )

        # US pending counter: decrement if active, schedule on trial start
        # if reinforced.
        decayed_us_pending = jnp.where(
            us_in_flight,
            us_pending_pre - 1,
            jnp.int32(-1),
        )
        scheduled_us = jnp.where(
            will_reinforce,
            jnp.int32(self._cs_us_delay),
            jnp.int32(-1),
        )
        new_us_pending = jnp.where(can_start_trial, scheduled_us, decayed_us_pending)

        # ITI countdown: only ticks during idle steps (no CS active, no US
        # pending). On trial start, reset to a freshly sampled ITI. While a
        # trial is in progress, the ITI counter is held.
        decremented_iti = jnp.where(
            idle,
            jnp.maximum(iti_pre - 1, 0),
            iti_pre,
        )
        new_iti_remaining = jnp.where(can_start_trial, new_iti, decremented_iti)

        # ------------------------------------------------------------------
        # 6. US firing this step
        # ------------------------------------------------------------------
        # The US fires when we just decremented the pending counter to 0.
        # Computed on the *new* counter value.
        us_fires = new_us_pending == 0

        # If the US fires, clear the pending counter (set to -1) for the
        # next step.
        new_us_pending = jnp.where(us_fires, jnp.int32(-1), new_us_pending)

        # ------------------------------------------------------------------
        # 7. Distractors
        # ------------------------------------------------------------------
        # Distractors are independent of trial dynamics; we just decay any
        # active counter and roll fresh starts.
        decayed_distractor = jnp.maximum(state.n_distractor_active - 1, 0)
        u_distract = jr.uniform(k_distractor, (self._n_distractors,))
        starts = (decayed_distractor == 0) & (u_distract < self._distractor_prob)
        new_distractor_active = jnp.where(
            starts, jnp.int32(self._cs_duration), decayed_distractor
        )

        # ------------------------------------------------------------------
        # 8. Build observation
        # ------------------------------------------------------------------
        cs_indicator = (new_cs_active > 0).astype(jnp.float32)
        distractor_indicator = (new_distractor_active > 0).astype(jnp.float32)
        clean_obs = jnp.concatenate([cs_indicator, distractor_indicator])
        noise = self._noise_std * jr.normal(
            k_noise, (self.feature_dim,), dtype=jnp.float32
        )
        observation = jnp.clip(
            (clean_obs + noise).astype(jnp.float32),
            -_FLOAT32_MAX,
            _FLOAT32_MAX,
        )

        target = jnp.where(us_fires, jnp.float32(1.0), jnp.float32(0.0))

        timestep = TimeStep(
            observation=observation,
            target=jnp.atleast_1d(target),
        )
        candidate_state = PavlovianState(
            key=key,
            cs_active_steps_remaining=new_cs_active.astype(jnp.int32),
            us_pending_steps_remaining=new_us_pending.astype(jnp.int32),
            phase_idx=new_phase_idx.astype(jnp.int32),
            step_in_phase=(
                jnp.minimum(jnp.maximum(new_step_in_phase, 0), _INT32_MAX - 1) + 1
            ).astype(jnp.int32),
            n_distractor_active=new_distractor_active.astype(jnp.int32),
            iti_steps_remaining=new_iti_remaining.astype(jnp.int32),
        )
        update_applied = state_valid & self._state_values_valid(candidate_state)
        new_state = cast(
            PavlovianState,
            jax.tree.map(
                lambda proposed, current: jnp.where(
                    update_applied, proposed, current
                ),
                candidate_state,
                state,
            ),
        )
        safe_timestep = TimeStep(
            observation=jnp.where(
                update_applied,
                timestep.observation,
                jnp.zeros_like(timestep.observation),
            ),
            target=jnp.where(
                update_applied,
                timestep.target,
                jnp.zeros_like(timestep.target),
            ),
        )
        return safe_timestep, new_state


# =============================================================================
# Scenario factories
# =============================================================================


def acquisition_scenario(
    n_steps: int = 5000,
    *,
    n_distractors: int = 0,
    cs_us_delay: int = 5,
    cs_duration: int = 1,
    iti_min: int = 5,
    iti_max: int = 20,
    noise_std: float = 0.05,
    distractor_prob: float = 0.05,
) -> ClassicalConditioningStream:
    """Single-phase acquisition: CS reliably predicts US.

    Used as the canonical Step 3 prediction testbed: a Horde with
    ``gamma in {0, 0.5, 0.9, 0.99}`` should learn a monotonically
    increasing anticipation of the US following CS onset.

    Args:
        n_steps: Total steps in the acquisition phase.
        n_distractors: Number of unrelated indicator features.
        cs_us_delay: Steps from CS onset to US.
        cs_duration: Steps the CS stays active.
        iti_min: Minimum inter-trial interval.
        iti_max: Maximum inter-trial interval.
        noise_std: Std of observation noise.
        distractor_prob: Per-step distractor activation probability.

    Returns:
        ``ClassicalConditioningStream`` with one phase ``"acquisition"``.
    """
    phases = (
        PavlovianPhase(
            name="acquisition",
            n_steps=n_steps,
            cs_us_contingency=1.0,
            cs_active=(0,),
        ),
    )
    return ClassicalConditioningStream(
        phases=phases,
        n_cs=1,
        n_distractors=n_distractors,
        cs_us_delay=cs_us_delay,
        cs_duration=cs_duration,
        iti_min=iti_min,
        iti_max=iti_max,
        noise_std=noise_std,
        distractor_prob=distractor_prob,
    )


def extinction_scenario(
    n_acquisition: int = 2500,
    n_extinction: int = 2500,
    *,
    n_distractors: int = 0,
    cs_us_delay: int = 5,
    cs_duration: int = 1,
    iti_min: int = 5,
    iti_max: int = 20,
    noise_std: float = 0.05,
    distractor_prob: float = 0.05,
) -> ClassicalConditioningStream:
    """Acquisition followed by extinction.

    Phase 1 (``n_acquisition`` steps): contingency = 1.0.
    Phase 2 (``n_extinction`` steps): contingency = 0.0.

    Predictions should grow during acquisition then decay during
    extinction.

    Args:
        n_acquisition: Steps spent in acquisition.
        n_extinction: Steps spent in extinction.
        n_distractors: Number of unrelated indicator features.
        cs_us_delay: Steps from CS onset to US.
        cs_duration: Steps the CS stays active.
        iti_min: Minimum inter-trial interval.
        iti_max: Maximum inter-trial interval.
        noise_std: Std of observation noise.
        distractor_prob: Per-step distractor activation probability.

    Returns:
        ``ClassicalConditioningStream`` with two phases.
    """
    phases = (
        PavlovianPhase(
            name="acquisition",
            n_steps=n_acquisition,
            cs_us_contingency=1.0,
            cs_active=(0,),
        ),
        PavlovianPhase(
            name="extinction",
            n_steps=n_extinction,
            cs_us_contingency=0.0,
            cs_active=(0,),
        ),
    )
    return ClassicalConditioningStream(
        phases=phases,
        n_cs=1,
        n_distractors=n_distractors,
        cs_us_delay=cs_us_delay,
        cs_duration=cs_duration,
        iti_min=iti_min,
        iti_max=iti_max,
        noise_std=noise_std,
        distractor_prob=distractor_prob,
    )


def reacquisition_scenario(
    n_acquisition: int = 2000,
    n_extinction: int = 2000,
    n_reacquisition: int = 2000,
    *,
    n_distractors: int = 0,
    cs_us_delay: int = 5,
    cs_duration: int = 1,
    iti_min: int = 5,
    iti_max: int = 20,
    noise_std: float = 0.05,
    distractor_prob: float = 0.05,
) -> ClassicalConditioningStream:
    """Acquisition -> extinction -> reacquisition.

    Tests the savings effect: classical reacquisition is faster than
    original acquisition. This is the canonical demonstration of
    "memory" in Pavlovian conditioning.

    Args:
        n_acquisition: Steps in initial acquisition.
        n_extinction: Steps in extinction.
        n_reacquisition: Steps in reacquisition.
        n_distractors: Number of unrelated indicator features.
        cs_us_delay: Steps from CS onset to US.
        cs_duration: Steps the CS stays active.
        iti_min: Minimum inter-trial interval.
        iti_max: Maximum inter-trial interval.
        noise_std: Std of observation noise.
        distractor_prob: Per-step distractor activation probability.

    Returns:
        ``ClassicalConditioningStream`` with three phases.
    """
    phases = (
        PavlovianPhase(
            name="acquisition",
            n_steps=n_acquisition,
            cs_us_contingency=1.0,
            cs_active=(0,),
        ),
        PavlovianPhase(
            name="extinction",
            n_steps=n_extinction,
            cs_us_contingency=0.0,
            cs_active=(0,),
        ),
        PavlovianPhase(
            name="reacquisition",
            n_steps=n_reacquisition,
            cs_us_contingency=1.0,
            cs_active=(0,),
        ),
    )
    return ClassicalConditioningStream(
        phases=phases,
        n_cs=1,
        n_distractors=n_distractors,
        cs_us_delay=cs_us_delay,
        cs_duration=cs_duration,
        iti_min=iti_min,
        iti_max=iti_max,
        noise_std=noise_std,
        distractor_prob=distractor_prob,
    )


def partial_reinforcement_scenario(
    p: float = 0.5,
    n_steps: int = 5000,
    *,
    n_distractors: int = 0,
    cs_us_delay: int = 5,
    cs_duration: int = 1,
    iti_min: int = 5,
    iti_max: int = 20,
    noise_std: float = 0.05,
    distractor_prob: float = 0.05,
) -> ClassicalConditioningStream:
    """Single-phase partial reinforcement: ``P(US|CS) = p``.

    The expected V(CS) at the prediction moment should approach ``p``
    for a gamma=0 demon.

    Args:
        p: Reinforcement probability per trial. Must be in ``[0, 1]``.
        n_steps: Total steps in the phase.
        n_distractors: Number of unrelated indicator features.
        cs_us_delay: Steps from CS onset to US.
        cs_duration: Steps the CS stays active.
        iti_min: Minimum inter-trial interval.
        iti_max: Maximum inter-trial interval.
        noise_std: Std of observation noise.
        distractor_prob: Per-step distractor activation probability.

    Returns:
        ``ClassicalConditioningStream`` with one phase.

    Raises:
        ValueError: if ``p`` is not a finite real in ``[0, 1]``.
    """
    try:
        p = _require_unit_interval(p, name="p")
    except ValueError as error:
        # ``_require_unit_interval`` never touches ``p`` in its own message
        # (it is exact-type-gated before any format/str hook could run) —
        # do not undo that guarantee by re-interpolating the still-untrusted
        # original object here.
        raise ValueError("p must be in [0, 1]") from error
    phases = (
        PavlovianPhase(
            name="partial_reinforcement",
            n_steps=n_steps,
            cs_us_contingency=float(p),
            cs_active=(0,),
        ),
    )
    return ClassicalConditioningStream(
        phases=phases,
        n_cs=1,
        n_distractors=n_distractors,
        cs_us_delay=cs_us_delay,
        cs_duration=cs_duration,
        iti_min=iti_min,
        iti_max=iti_max,
        noise_std=noise_std,
        distractor_prob=distractor_prob,
    )


def blocking_scenario(
    n_pretrain: int = 2500,
    n_compound: int = 2500,
    *,
    n_distractors: int = 0,
    cs_us_delay: int = 5,
    cs_duration: int = 1,
    iti_min: int = 5,
    iti_max: int = 20,
    noise_std: float = 0.05,
    distractor_prob: float = 0.05,
) -> ClassicalConditioningStream:
    """Kamin blocking: CS_0 is pre-trained, then (CS_0, CS_1) compound.

    Phase 1 (pretrain): only CS_0 fires; CS_0 -> US with prob 1.0.
    Phase 2 (compound): CS_0 and CS_1 always fire together; the pair
    -> US with prob 1.0. Because CS_0 already fully predicts the US,
    CS_1 acquires no association — Kamin's blocking effect.

    Args:
        n_pretrain: Steps in CS_0 pretraining.
        n_compound: Steps in (CS_0, CS_1) compound conditioning.
        n_distractors: Number of unrelated indicator features.
        cs_us_delay: Steps from CS onset to US.
        cs_duration: Steps the CSes stay active.
        iti_min: Minimum inter-trial interval.
        iti_max: Maximum inter-trial interval.
        noise_std: Std of observation noise.
        distractor_prob: Per-step distractor activation probability.

    Returns:
        ``ClassicalConditioningStream`` with two phases and ``n_cs=2``.
    """
    phases = (
        PavlovianPhase(
            name="pretrain_cs0",
            n_steps=n_pretrain,
            cs_us_contingency=1.0,
            cs_active=(0,),
        ),
        PavlovianPhase(
            name="compound_cs0_cs1",
            n_steps=n_compound,
            cs_us_contingency=1.0,
            cs_active=(0,),
            compound_index=1,
        ),
    )
    return ClassicalConditioningStream(
        phases=phases,
        n_cs=2,
        n_distractors=n_distractors,
        cs_us_delay=cs_us_delay,
        cs_duration=cs_duration,
        iti_min=iti_min,
        iti_max=iti_max,
        noise_std=noise_std,
        distractor_prob=distractor_prob,
    )
