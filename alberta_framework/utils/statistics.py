"""Statistical analysis utilities for publication-quality experiments.

Provides functions for computing confidence intervals, significance tests,
effect sizes, and multiple comparison corrections.
"""

import math
import operator
from collections.abc import Iterable, Mapping
from fractions import Fraction
from typing import TYPE_CHECKING, Any, NamedTuple, Self, SupportsIndex, cast

import numpy as np
from numpy.typing import NDArray

from alberta_framework._scan_resources import (
    ScanBudget,
    require_parallel_count,
    require_step_units,
)
from alberta_framework.core._float32_scalars import validated_float32_scalar

if TYPE_CHECKING:
    from alberta_framework.utils.experiments import AggregatedResults


_ACTUAL_INT_TYPES = frozenset({int, *(np.dtype(code).type for code in "bBhHiIlLqQpP")})
_ACTUAL_FLOAT_TYPES = frozenset(
    {float, Fraction, *(np.dtype(code).type for code in ("e", "f", "d", "g"))}
)
_ALLOWED_REAL_TYPES = _ACTUAL_INT_TYPES | _ACTUAL_FLOAT_TYPES
# Public last-fit in tests is n_bootstrap=500; the documented default is 10_000.
# Origin handed unbounded counts to range(n_bootstrap) — hang, not leftover INT32 math.
_BOOTSTRAP_BUDGET = ScanBudget(
    "bootstrap resampling",
    maximum_steps=10_000,
    maximum_parallel=10_000,
    maximum_step_units=10_000_000,
)
_BOOTSTRAP_MAX_COUNT = _BOOTSTRAP_BUDGET.maximum_steps
# Cap peak resample storage at about 1M elements. Sequential rng.integers
# calls of shape (rows, n) consume the same stream as one (n_bootstrap, n) draw.
_BOOTSTRAP_DRAW_CHUNK_ELEMS = 1_000_000


def _require_exact_str(name: str, value: object) -> str:
    if type(value) is not str:
        raise ValueError(f"{name} must be an exact string")
    return value


def _require_exact_bool(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be an exact bool")
    return value


def _require_result_probability(name: str, value: object, *, strict: bool) -> float:
    if type(value) is not int and type(value) is not float:
        raise ValueError(f"{name} must be a builtin probability")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be a builtin probability")
    if strict and not 0.0 < result < 1.0:
        raise ValueError(f"{name} must lie strictly between zero and one")
    return result


def _require_extended_statistic(name: str, value: object) -> float:
    if type(value) is not int and type(value) is not float:
        raise ValueError(f"{name} must be a builtin extended-real number")
    result = float(value)
    if math.isnan(result):
        raise ValueError(f"{name} must not be NaN")
    return result


class StatisticalSummary(NamedTuple):
    """Summary statistics for a set of values.

    Attributes:
        mean: Arithmetic mean
        std: Standard deviation
        sem: Standard error of the mean
        ci_lower: Lower bound of confidence interval
        ci_upper: Upper bound of confidence interval
        median: Median value
        iqr: Interquartile range
        n_seeds: Number of samples
    """

    mean: float
    std: float
    sem: float
    ci_lower: float
    ci_upper: float
    median: float
    iqr: float
    n_seeds: int


class _SignificanceResultTuple(NamedTuple):
    test_name: str
    statistic: float
    p_value: float
    significant: bool
    alpha: float
    effect_size: float
    method_a: str
    method_b: str


class SignificanceResult(_SignificanceResultTuple):
    """Result of a statistical significance test.

    Attributes:
        test_name: Name of the test performed
        statistic: Test statistic value
        p_value: P-value of the test
        significant: Whether the result is significant at the given alpha
        alpha: Significance level used
        effect_size: Effect size (e.g., Cohen's d)
        method_a: Name of first method
        method_b: Name of second method
    """

    __slots__ = ()

    def __new__(
        cls,
        test_name: str,
        statistic: float,
        p_value: float,
        significant: bool,
        alpha: float,
        effect_size: float,
        method_a: str,
        method_b: str,
    ) -> "SignificanceResult":
        checked_test_name = _require_exact_str("test_name", test_name)
        checked_method_a = _require_exact_str("method_a", method_a)
        checked_method_b = _require_exact_str("method_b", method_b)
        if not checked_test_name or not checked_method_a or not checked_method_b:
            raise ValueError("test and method names must be non-empty")
        if checked_method_a == checked_method_b:
            raise ValueError("method_a and method_b must be distinct")
        checked_p = _require_result_probability("p_value", p_value, strict=False)
        checked_alpha = _require_result_probability("alpha", alpha, strict=True)
        checked_significant = _require_exact_bool("significant", significant)
        if checked_significant is not (checked_p < checked_alpha):
            raise ValueError("significant must exactly match p_value < alpha")
        return tuple.__new__(
            cls,
            (
                checked_test_name,
                _require_extended_statistic("statistic", statistic),
                checked_p,
                checked_significant,
                checked_alpha,
                _require_extended_statistic("effect_size", effect_size),
                checked_method_a,
                checked_method_b,
            ),
        )

    @classmethod
    def _make(cls, iterable: Iterable[Any]) -> Self:  # type: ignore[override]
        values = tuple(iterable)
        if len(values) != len(cls._fields):
            raise TypeError(f"Expected {len(cls._fields)} arguments, got {len(values)}")
        return cls(*values)

    def _replace(self, **changes: object) -> "SignificanceResult":
        unexpected = changes.keys() - self._fields
        if unexpected:
            raise ValueError(f"Got unexpected field names: {sorted(unexpected)!r}")
        values = self._asdict()
        values.update(changes)
        return type(self)(**values)


def _validate_confidence_level(confidence_level: object) -> float:
    if type(confidence_level) not in _ALLOWED_REAL_TYPES:
        raise ValueError("confidence_level must be strictly between 0 and 1")
    try:
        validated = validated_float32_scalar(
            "confidence_level",
            confidence_level,
            positive=True,
            upper=1.0,
            upper_inclusive=False,
        )
    except ValueError:
        raise ValueError("confidence_level must be strictly between 0 and 1") from None
    # Keep the original host-double value after preserving the existing domain
    # gate. The downstream NumPy/SciPy calls cannot consume Fraction objects,
    # and arithmetic on NumPy float32 scalars would narrow the quantile level.
    _ = validated
    return float(cast(Any, confidence_level))


def _require_finite_values(values: NDArray[np.floating], *, name: str) -> None:
    """Reject NaN/inf samples so summaries cannot gold-plate a poisoned seed."""
    # float64 conversion would drop imaginary parts and read dates as day counts.
    if values.dtype.kind in "cmM":
        raise ValueError(f"{name} must be real numeric samples, got dtype {values.dtype}")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite")


def _finite_float64_values(values: NDArray[np.floating], *, name: str) -> NDArray[np.float64]:
    with np.errstate(over="ignore", invalid="ignore"):
        work = np.asarray(values, dtype=np.float64)
    if not np.isfinite(work).all():
        raise ValueError(f"{name} must be representable as finite float64 values")
    return work


def _scaled_float64_values(
    values: NDArray[np.floating], *, name: str, axis: int | None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Scale finite inputs before reductions that would otherwise overflow."""
    return _scale_for_reduction(_finite_float64_values(values, name=name), axis=axis)


def _scale_for_reduction(
    work: NDArray[np.float64], *, axis: int | None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    scales = np.max(np.abs(work), axis=axis, keepdims=True)
    divisors = np.where(scales == 0.0, 1.0, scales)
    return work / divisors, divisors


def _compensated_total(values: NDArray[np.float64]) -> float | Fraction:
    """Sum the original binary values without discarding a cancelling residual."""
    try:
        return math.fsum(float(value) for value in values)
    except OverflowError:
        # A finite mean (or a cancelling total) may have an unrepresentable
        # intermediate sum. Keep the original binary values exact on that path.
        return sum((Fraction.from_float(float(value)) for value in values), Fraction())


def _compensated_mean(values: NDArray[np.float64], *, name: str) -> float:
    """Return the arithmetic mean, keeping residuals that max-abs scaling erases."""
    result = float(_compensated_total(values) / values.size)
    if not math.isfinite(result):
        raise ValueError(f"{name} cannot be represented as finite float64 statistics")
    return result


def _compensated_mean_along_axis(
    values: NDArray[np.float64], *, axis: int, name: str
) -> NDArray[np.float64]:
    """Mean along ``axis`` by a log-depth pairwise TwoSum cascade.

    Each pair is combined with Knuth's TwoSum, an error-free transformation:
    the floating-point sum ``s`` and error ``e`` satisfy ``s + e = a + b``
    exactly in real arithmetic when the addition does not overflow. Odd-length
    levels are padded with zero. After ``ceil(log2(n))`` vectorized passes the
    exact sum equals the surviving total plus every recorded error term.
    Those error terms are accumulated during the cascade and added at the end.

    Absent overflow, the leftover error is only from reducing the ``O(n)``
    error terms and from that final add. Each level pairwise-sums its
    TwoSum residuals into a running accumulator, so the residual is on
    the order of ``(eps + O(log(n) * eps ** 2)) * sum(|x|)``. This is not
    a correctly-rounded exact sum for every finite input.

    Columns whose running total overflows to a non-finite value fall back to
    ``_compensated_mean`` (``math.fsum``, then exact ``Fraction``), which
    recovers a representable finite mean such as ``mean([max, max]) == max``.
    """
    source = np.moveaxis(np.asarray(values, dtype=np.float64), axis, 0)
    count = source.shape[0]
    flat = np.reshape(source, (count, -1))
    width = flat.shape[1]
    level = flat
    overflowed = np.zeros(width, dtype=bool)
    with np.errstate(over="ignore", invalid="ignore"):
        error_acc = np.zeros(width, dtype=np.float64)
        while level.shape[0] > 1:
            if level.shape[0] % 2 == 1:
                level = np.concatenate(
                    (level, np.zeros((1, width), dtype=np.float64)),
                    axis=0,
                )
            even = level[0::2]
            odd = level[1::2]
            paired = even + odd
            correction = paired - even
            residual = (even - (paired - correction)) + (odd - correction)
            overflowed |= np.any(~np.isfinite(paired) | ~np.isfinite(residual), axis=0)
            error_acc = error_acc + np.sum(residual, axis=0)
            level = paired
        total = np.reshape(level, (width,)) + error_acc
        overflowed |= ~np.isfinite(total)
    means = total / count
    if bool(np.any(overflowed)):
        for column in np.flatnonzero(overflowed):
            column_index = int(column)
            means[column_index] = _compensated_mean(flat[:, column_index], name=name)
    return np.reshape(means, source.shape[1:])


def _exact_integer_centered(values: NDArray[np.integer]) -> tuple[Fraction, NDArray[np.float64]]:
    """Exact mean and exactly-centered deviations of integer samples.

    Integer counters can retain unit differences far above float64's
    exact-integer range, so center exactly before estimating their spread
    (same pattern as cohens_d's integer branch).
    """
    integers = [int(value) for value in values]
    exact_mean = Fraction(sum(integers), len(integers))
    centered = np.asarray(
        [float(Fraction(value) - exact_mean) for value in integers], dtype=np.float64
    )
    return exact_mean, centered


def _exact_integer_quartile_fraction(sorted_integers: list[int], quarter: int) -> Fraction:
    """Interpolate a quartile of sorted exact integers, staying exact.

    Mirrors _summary_quartile's interpolation points, but the endpoints stay
    exact integers, so a quartile between two neighbours above 2**53 is not
    rounded before it is averaged. Keep the result exact: two distinct
    quartiles can round to the same float64, which would erase a real IQR.
    """
    index, remainder = divmod((len(sorted_integers) - 1) * quarter, 4)
    lower = Fraction(sorted_integers[index])
    if remainder == 0:
        return lower
    upper = Fraction(sorted_integers[index + 1])
    return lower + (upper - lower) * Fraction(remainder, 4)


def _exact_integer_quartile(sorted_integers: list[int], quarter: int) -> float:
    """Interpolate a quartile of sorted exact integers with Fraction weights.

    Mirrors _summary_quartile's interpolation points, but the endpoints stay
    exact integers until the final conversion, so a median between two
    neighbours above 2**53 is not rounded before it is averaged.
    """
    return float(_exact_integer_quartile_fraction(sorted_integers, quarter))


def _bootstrap_exact_integer_means(
    integers: list[int],
    rng: np.random.Generator,
    n_bootstrap: int,
) -> NDArray[np.float64]:
    """Mean of each bootstrap replicate, computed from exact integer sums.

    Draws the same index stream as _bootstrap_compensated_means (identical
    rng.integers calls and chunking), so a seeded run draws the same
    replicates; only each replicate's mean is exact instead of float64-rounded.
    """
    n = len(integers)
    chunk_rows = max(1, _BOOTSTRAP_DRAW_CHUNK_ELEMS // n)
    parts: list[NDArray[np.float64]] = []
    remaining = n_bootstrap
    while remaining > 0:
        rows = min(chunk_rows, remaining)
        draws = rng.integers(0, n, size=(rows, n))
        means = np.asarray(
            [float(Fraction(sum(integers[index] for index in row), n)) for row in draws],
            dtype=np.float64,
        )
        parts.append(means)
        remaining -= rows
    return np.concatenate(parts)


def _bootstrap_compensated_means(
    work: NDArray[np.float64],
    rng: np.random.Generator,
    n_bootstrap: int,
    *,
    name: str,
) -> NDArray[np.float64]:
    """Mean of each bootstrap replicate, drawn in bounded row chunks.

    Sequential ``rng.integers(..., size=(rows, n))`` calls match one
    ``size=(n_bootstrap, n)`` draw, and also match the historical
    ``rng.choice(..., size=n, replace=True)`` loop for the same seed.
    """
    n = int(work.size)
    chunk_rows = max(1, _BOOTSTRAP_DRAW_CHUNK_ELEMS // n)
    parts: list[NDArray[np.float64]] = []
    remaining = n_bootstrap
    while remaining > 0:
        rows = min(chunk_rows, remaining)
        draws = work[rng.integers(0, n, size=(rows, n))]
        parts.append(_compensated_mean_along_axis(draws, axis=1, name=name))
        remaining -= rows
    return np.concatenate(parts)


def _common_binary_scaled(
    a: NDArray[np.float64], b: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Shift two samples to unit magnitude so squared deviations stay representable.

    t statistics and effect sizes are unit-free, and a power of two keeps the
    sample values exact, so ordinary inputs produce unchanged results.
    """
    largest = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
    _, exponent = math.frexp(largest)
    return np.ldexp(a, -exponent), np.ldexp(b, -exponent)


def _require_finite_statistics(values: NDArray[np.float64], *, name: str) -> None:
    if not np.isfinite(values).all():
        raise ValueError(f"{name} cannot be represented as finite float64 statistics")


def _require_sample_vector(values: object, *, name: str) -> NDArray[np.float64]:
    """Return ``values`` as a rank-1 array: exactly one sample per seed.

    A ``(n_seeds, n_steps)`` matrix would otherwise be flattened by the
    spread estimators while ``n_seeds`` still reported the row count.
    """
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(
            f"{name} must be a one-dimensional sample vector (one value per seed), "
            f"got shape {arr.shape}; reduce per seed first or use "
            "compute_timeseries_statistics"
        )
    return arr


def _require_probability(value: object, *, name: str, strict: bool) -> float:
    """Return ``value`` as the exact host double after checking its domain.

    Probabilities here are measurement outputs (p-values) or preregistered
    decision thresholds (alpha), not float32-consumed configuration, so the
    stored value keeps full float64 precision; narrowing a p-value to
    binary32 flushes anything below ~1.4e-45 to an impossible exact 0 and
    perturbs every stored value and verdict boundary by the container type.
    """
    domain = "strictly between 0 and 1" if strict else "in [0, 1]"
    message = f"{name} must be a finite real {domain}"
    if type(value) not in _ALLOWED_REAL_TYPES:
        raise ValueError(message)
    try:
        converted = float(cast(Any, value))
    except (OverflowError, ValueError):
        raise ValueError(message) from None
    if not math.isfinite(converted):
        raise ValueError(message)
    if strict:
        if not 0.0 < converted < 1.0:
            raise ValueError(message)
    elif not 0.0 <= converted <= 1.0:
        raise ValueError(message)
    return converted


def _require_alpha(alpha: object) -> float:
    return _require_probability(alpha, name="alpha", strict=True)


def _require_positive_int(name: str, value: object) -> int:
    """Reject bool/float aliases that ordered comparisons treat as legal counts."""
    if type(value) not in _ACTUAL_INT_TYPES:
        raise ValueError(f"{name} must be a positive integer")
    count = operator.index(cast(SupportsIndex, value))
    if count <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return count


def _require_bootstrap_seed(value: object) -> int:
    """Admit one integer stream ID; ``default_rng`` also takes None and aliases."""
    if type(value) not in _ACTUAL_INT_TYPES:
        raise ValueError("seed must be a non-negative integer")
    seed = operator.index(cast(SupportsIndex, value))
    if seed < 0:
        raise ValueError("seed must be a non-negative integer")
    return seed


def _require_p_value(value: object, *, name: str) -> float:
    return _require_probability(value, name=name, strict=False)


def _summary_quartile(sorted_values: NDArray[np.float64], quarter: int) -> float:
    """Interpolate only the selected neighbors, preserving their original units."""
    index, remainder = divmod((len(sorted_values) - 1) * quarter, 4)
    lower = float(sorted_values[index])
    if remainder == 0:
        return lower
    upper = float(sorted_values[index + 1])
    weight = remainder / 4.0
    if (lower >= 0.0) == (upper >= 0.0):
        # Same-sign differences fit even when adding the endpoints would not.
        return lower + (upper - lower) * weight
    # Opposite-sign subtraction may overflow; weighted terms cannot do so.
    return (1.0 - weight) * lower + weight * upper


def compute_statistics(
    values: NDArray[np.float64] | list[float],
    confidence_level: float = 0.95,
) -> StatisticalSummary:
    """Compute comprehensive statistics for a set of values.

    Args:
        values: Array of values (e.g., final performance across seeds)
        confidence_level: Confidence level for CI (default 0.95)

    Returns:
        StatisticalSummary with all statistics

    Raises:
        ValueError: If values is empty, any sample is non-finite, or
            the result cannot be represented as finite float64 statistics, or
            ``confidence_level`` is not strictly between 0 and 1.
    """
    arr = _require_sample_vector(values, name="values")
    n = len(arr)
    if n == 0:
        raise ValueError("values must be non-empty")
    _require_finite_values(arr, name="values")
    confidence_level = _validate_confidence_level(confidence_level)

    if arr.dtype.kind in "iu":
        # Integer counters can retain unit differences far above float64's
        # exact-integer range; converting to float64 first rounds them, so a
        # uint64 sample with a genuine spread can even report std 0.0.
        # Center exactly before estimating the spread (same pattern as
        # cohens_d's integer branch).
        exact_mean, centered = _exact_integer_centered(cast(NDArray[np.integer], arr))
        mean = float(exact_mean)
        std = float(np.std(centered, ddof=1)) if n > 1 else 0.0
        sem = std / np.sqrt(n) if n > 1 else 0.0
        ordered_integers = sorted(int(value) for value in arr)
        median = _exact_integer_quartile(ordered_integers, 2)
        # Subtract the exact quartiles before converting: two distinct exact
        # quartiles can round to the same float64, which would report an
        # IQR of 0.0 for a real spread.
        q25_exact = _exact_integer_quartile_fraction(ordered_integers, 1)
        q75_exact = _exact_integer_quartile_fraction(ordered_integers, 3)
        iqr = float(q75_exact - q25_exact)
    else:
        work = np.asarray(arr, dtype=np.float64)
        scaled, scale_array = _scaled_float64_values(arr, name="values", axis=None)
        scale = float(scale_array.item())
        ordered = np.sort(work)
        with np.errstate(over="ignore", invalid="ignore"):
            # Scaling first can erase a small residual beside cancelling large seeds.
            mean = _compensated_mean(work, name="values")
            std = float(np.std(scaled, ddof=1) * scale) if n > 1 else 0.0
            sem = std / np.sqrt(n) if n > 1 else 0.0
            median = _summary_quartile(ordered, 2)
            q25 = _summary_quartile(ordered, 1)
            q75 = _summary_quartile(ordered, 3)
            iqr = q75 - q25

    # Compute confidence interval
    try:
        from scipy import stats
    except ImportError:
        raise ImportError(
            "scipy is required for compute_statistics. Install with: pip install scipy"
        )

    if n > 1:
        t_value = float(stats.t.ppf((1 + confidence_level) / 2, n - 1))
        with np.errstate(over="ignore", invalid="ignore"):
            margin = t_value * sem
            ci_lower = mean - margin
            ci_upper = mean + margin
    else:
        ci_lower = ci_upper = mean

    _require_finite_statistics(
        np.asarray([mean, std, sem, ci_lower, ci_upper, median, iqr]),
        name="values",
    )

    return StatisticalSummary(
        mean=mean,
        std=std,
        sem=sem,
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        median=median,
        iqr=iqr,
        n_seeds=n,
    )


def compute_timeseries_statistics(
    metric_array: NDArray[np.float64],
    confidence_level: float = 0.95,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute mean and confidence intervals for timeseries data.

    Args:
        metric_array: Array of shape (n_seeds, n_steps)
        confidence_level: Confidence level for CI

    Returns:
        Tuple of (mean, ci_lower, ci_upper) arrays of shape (n_steps,)

    Raises:
        ValueError: If metric_array is not a two-dimensional seed-by-step
            matrix, has no seed rows or time steps, contains a non-finite sample,
            the result cannot be represented as finite float64 statistics, or
            ``confidence_level`` is not strictly between 0 and 1.
    """
    if metric_array.ndim != 2:
        raise ValueError(
            "metric_array must be a two-dimensional seed-by-step matrix "
            f"(got shape {metric_array.shape})"
        )
    n_seeds = metric_array.shape[0]
    if n_seeds == 0:
        raise ValueError("metric_array must contain at least one seed row")
    if metric_array.ndim == 2 and metric_array.shape[1] == 0:
        raise ValueError("metric_array must contain at least one time step")
    _require_finite_values(metric_array, name="metric_array")
    confidence_level = _validate_confidence_level(confidence_level)
    if metric_array.dtype.kind in "iu":
        # Integer counters can retain unit differences far above float64's
        # exact-integer range; converting to float64 first rounds them.
        # Center each column exactly before estimating its spread (same
        # pattern as cohens_d's integer branch).
        n_steps = metric_array.shape[1]
        exact_means = [
            Fraction(sum(int(value) for value in metric_array[:, step]), n_seeds)
            for step in range(n_steps)
        ]
        mean = np.asarray([float(exact) for exact in exact_means], dtype=np.float64)
        if n_seeds == 1:
            # One seed has no between-seed spread estimate; return the
            # degenerate point interval, matching compute_statistics([x]).
            return mean, mean.copy(), mean.copy()
        centered = np.column_stack(
            [
                np.asarray(
                    [float(Fraction(int(value)) - exact) for value in metric_array[:, step]],
                    dtype=np.float64,
                )
                for step, exact in enumerate(exact_means)
            ]
        )
        with np.errstate(over="ignore", invalid="ignore"):
            sem = np.std(centered, axis=0, ddof=1) / np.sqrt(n_seeds)
    else:
        work = np.asarray(metric_array, dtype=np.float64)
        scaled, scales = _scaled_float64_values(metric_array, name="metric_array", axis=0)
        scale = scales[0]
        mean = _compensated_mean_along_axis(work, axis=0, name="metric_array")

        if n_seeds == 1:
            # One seed has no between-seed spread estimate; return the degenerate
            # point interval, matching compute_statistics([x]). The ddof=1 /
            # Student-t path below would produce all-NaN bounds (df=0).
            return mean, mean.copy(), mean.copy()

        with np.errstate(over="ignore", invalid="ignore"):
            # A finite confidence interval need not have a representable sample SD.
            sem = (np.std(scaled, axis=0, ddof=1) / np.sqrt(n_seeds)) * scale

    try:
        from scipy import stats
    except ImportError:
        raise ImportError(
            "scipy is required for compute_timeseries_statistics. Install with: pip install scipy"
        )

    t_value = stats.t.ppf((1 + confidence_level) / 2, n_seeds - 1)
    with np.errstate(over="ignore", invalid="ignore"):
        margin = t_value * sem
        ci_lower = mean - margin
        ci_upper = mean + margin

    _require_finite_statistics(
        np.asarray([mean, ci_lower, ci_upper]), name="metric_array"
    )

    return mean, ci_lower, ci_upper


def cohens_d(
    values_a: NDArray[np.float64] | list[float],
    values_b: NDArray[np.float64] | list[float],
) -> float:
    """Compute Cohen's d effect size.

    Args:
        values_a: Values for first group
        values_b: Values for second group

    Returns:
        Cohen's d (positive means a > b). Unequal groups with zero pooled
        variance have a signed-infinite standardized difference.

    Raises:
        ValueError: If either group is not a finite one-dimensional sample
            vector, is empty, or the pooled degrees of freedom
            ``n_a + n_b - 2`` are not positive.
    """
    a = _require_sample_vector(values_a, name="values_a")
    b = _require_sample_vector(values_b, name="values_b")
    _require_finite_values(a, name="values_a")
    _require_finite_values(b, name="values_b")

    n_a = len(a)
    n_b = len(b)

    if n_a == 0 or n_b == 0:
        raise ValueError(
            f"cohens_d requires non-empty groups (got n_a={n_a}, n_b={n_b})"
        )

    pooled_df = n_a + n_b - 2
    if pooled_df <= 0:
        raise ValueError(
            "cohens_d requires positive pooled degrees of freedom "
            f"(got n_a={n_a}, n_b={n_b}, pooled_df={pooled_df})"
        )

    if a.dtype.kind in "iu" and b.dtype.kind in "iu":
        # Integer counters can retain unit differences far above float64's
        # exact-integer range. Center exactly before estimating their spread.
        integers_a = [int(value) for value in a]
        integers_b = [int(value) for value in b]
        exact_mean_a = Fraction(sum(integers_a), n_a)
        exact_mean_b = Fraction(sum(integers_b), n_b)
        centered_a = np.asarray(
            [float(Fraction(value) - exact_mean_a) for value in integers_a], dtype=np.float64
        )
        centered_b = np.asarray(
            [float(Fraction(value) - exact_mean_b) for value in integers_b], dtype=np.float64
        )
        centered_a.sort()
        centered_b.sort()
        integer_std_a = np.std(centered_a, ddof=1) if n_a > 1 else 0.0
        integer_std_b = np.std(centered_b, ddof=1) if n_b > 1 else 0.0
        integer_pooled_std = float(np.hypot(
            np.sqrt((n_a - 1) / pooled_df) * integer_std_a,
            np.sqrt((n_b - 1) / pooled_df) * integer_std_b,
        ))
        integer_mean_difference = float(exact_mean_a - exact_mean_b)
        if integer_pooled_std == 0.0:
            return (
                0.0 if integer_mean_difference == 0.0
                else float(np.copysign(np.inf, integer_mean_difference))
            )
        return integer_mean_difference / integer_pooled_std

    a = _finite_float64_values(a, name="values_a")
    b = _finite_float64_values(b, name="values_b")
    lower = min(float(np.min(a)), float(np.min(b)))
    upper = max(float(np.max(a)), float(np.max(b)))
    offset = 0.0
    # Same-sign values within a factor of two can be subtracted exactly.
    # Remove the common offset before scaling can round away their spread.
    if 0.0 < lower and lower >= 0.5 * upper:
        offset = lower
    elif upper < 0.0 and upper <= 0.5 * lower:
        offset = upper

    if offset:
        a, b = _common_binary_scaled(a - offset, b - offset)
        ratio_a = ratio_b = 1.0
    else:
        # Separate scales keep a large constant group from erasing the
        # smaller group's spread. Convert both reductions to common units.
        a, scale_a_array = _scale_for_reduction(a, axis=None)
        b, scale_b_array = _scale_for_reduction(b, axis=None)
        scale_a = float(scale_a_array.item())
        scale_b = float(scale_b_array.item())
        common_scale = max(scale_a, scale_b)
        ratio_a = scale_a / common_scale
        ratio_b = scale_b / common_scale
    # Canonical reduction order keeps this unpaired statistic independent of
    # seed-row permutations (including paired callers that align their rows).
    a = np.sort(a)
    b = np.sort(b)
    mean_a = np.mean(a) * ratio_a
    mean_b = np.mean(b) * ratio_b

    # Pooled standard deviation
    std_a = np.std(a, ddof=1) * ratio_a if n_a > 1 else 0.0
    std_b = np.std(b, ddof=1) * ratio_b if n_b > 1 else 0.0
    # hypot combines the weighted standard deviations without squaring tiny
    # values into zero or large values into infinity.
    pooled_std = np.hypot(
        np.sqrt((n_a - 1) / pooled_df) * std_a,
        np.sqrt((n_b - 1) / pooled_df) * std_b,
    )

    if pooled_std == 0:
        mean_difference = mean_a - mean_b
        if mean_difference == 0:
            return 0.0
        return float(np.copysign(np.inf, mean_difference))

    return float((mean_a - mean_b) / pooled_std)


def _paired_cohens_d(values_a: NDArray[np.float64], values_b: NDArray[np.float64]) -> float:
    """Compute Cohen's d_z from the within-pair difference distribution.

    Pooled-variance Cohen's d (``cohens_d``) is wrong for paired samples: it
    denominates by the between-seed variance in each group, which a paired
    design shares and the paired t-test itself cancels out. d_z denominates
    by the standard deviation of the differences instead, matching what
    ``scipy.stats.ttest_rel`` actually tests.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        a = np.asarray(values_a, dtype=np.float64)
        b = np.asarray(values_b, dtype=np.float64)
        differences = a - b
    if not np.isfinite(differences).all():
        scaled_a, scaled_b = _common_binary_scaled(a, b)
        differences = scaled_a - scaled_b
    differences, _ = _common_binary_scaled(differences, np.zeros_like(differences))
    mean_difference = float(np.mean(differences))
    difference_std = float(np.std(differences, ddof=1))
    if difference_std == 0.0:
        if mean_difference == 0.0:
            return 0.0
        return float(np.copysign(np.inf, mean_difference))
    return mean_difference / difference_std


def ttest_comparison(
    values_a: NDArray[np.float64] | list[float],
    values_b: NDArray[np.float64] | list[float],
    paired: bool = True,
    alpha: float = 0.05,
    method_a: str = "A",
    method_b: str = "B",
) -> SignificanceResult:
    """Perform t-test comparison between two methods.

    Args:
        values_a: Values for first method
        values_b: Values for second method
        paired: Whether to use paired t-test (default True for same seeds)
        alpha: Significance level
        method_a: Name of first method
        method_b: Name of second method

    Returns:
        SignificanceResult with test results. Paired tests report Cohen's
        ``d_z`` from the within-pair differences; independent tests report
        pooled-standard-deviation Cohen's ``d``.

    Raises:
        ValueError: If ``paired`` is not an exact bool, ``alpha`` is not a
            finite probability strictly between 0 and 1, scipy returns an
            invalid p-value, ``paired`` samples differ in length or hold fewer
            than 2 pairs or are identical, or an unpaired group is empty or
            has no positive pooled degrees of freedom.
    """
    paired = _require_exact_bool("paired", paired)
    alpha_value = _require_alpha(alpha)
    a = _require_sample_vector(values_a, name="values_a")
    b = _require_sample_vector(values_b, name="values_b")
    _require_finite_values(a, name="values_a")
    _require_finite_values(b, name="values_b")

    orig_a, orig_b = a, b
    exact_pair_summary: tuple[float, float] | None = None
    exact_unpaired_summary: tuple[float, float, int] | None = None
    if paired:
        if len(a) != len(b):
            raise ValueError(
                f"paired t-test requires equal-length samples (got {len(a)} and {len(b)})"
            )
        if len(a) < 2:
            raise ValueError(f"paired t-test requires at least 2 pairs (got {len(a)})")
        # Subtract integer pairs exactly before conversion: converting large
        # integer offsets to float64 first would erase small paired differences.
        # Both paired inference and d_z depend only on those differences.
        if a.dtype.kind in "iu" and b.dtype.kind in "iu":
            differences = [int(x) - int(y) for x, y in zip(a, b, strict=True)]
            a = np.asarray(differences, dtype=np.float64)
            if any(int(converted) != original for converted, original in zip(a, differences)):
                exact_mean = Fraction(sum(differences), len(differences))
                centered = np.asarray(
                    [float(Fraction(value) - exact_mean) for value in differences],
                    dtype=np.float64,
                )
                exact_pair_summary = (float(exact_mean), float(np.std(centered, ddof=1)))
            b = np.zeros_like(a)
        else:
            # Promote before float subtraction and squared deviations so finite
            # float32 measurements use the available float64 inference range.
            with np.errstate(over="ignore", invalid="ignore"):
                a = np.asarray(a, dtype=np.float64)
                b = np.asarray(b, dtype=np.float64)
        _require_finite_values(a, name="values_a")
        _require_finite_values(b, name="values_b")
        _require_exact_str("method_a", method_a)
        _require_exact_str("method_b", method_b)
        if np.array_equal(a, b):
            raise ValueError(
                f"Paired comparison '{method_a}' vs '{method_b}' has identical "
                "samples; the paired t statistic is undefined"
            )
    elif len(a) == 0 or len(b) == 0:
        raise ValueError(
            f"independent t-test requires non-empty groups (got {len(a)} and {len(b)})"
        )
    elif len(a) + len(b) - 2 <= 0:
        raise ValueError(
            "independent t-test requires positive pooled degrees of freedom "
            f"(got {len(a)} and {len(b)})"
        )

    if not paired:
        if a.dtype.kind in "iu" and b.dtype.kind in "iu":
            anchor = int(a[0])
            shifted_a = [int(x) - anchor for x in a]
            shifted_b = [int(y) - anchor for y in b]
            float_a = np.asarray(shifted_a, dtype=np.float64)
            float_b = np.asarray(shifted_b, dtype=np.float64)
            if any(
                int(converted) != original
                for converted, original in zip(float_a, shifted_a)
            ) or any(
                int(converted) != original
                for converted, original in zip(float_b, shifted_b)
            ):
                integers_a = [int(x) for x in a]
                integers_b = [int(y) for y in b]
                n_a = len(integers_a)
                n_b = len(integers_b)
                pooled_df = n_a + n_b - 2
                exact_mean_a = Fraction(sum(integers_a), n_a)
                exact_mean_b = Fraction(sum(integers_b), n_b)
                centered_a = np.asarray(
                    [float(Fraction(v) - exact_mean_a) for v in integers_a],
                    dtype=np.float64,
                )
                centered_b = np.asarray(
                    [float(Fraction(v) - exact_mean_b) for v in integers_b],
                    dtype=np.float64,
                )
                std_a = float(np.std(centered_a, ddof=1)) if n_a > 1 else 0.0
                std_b = float(np.std(centered_b, ddof=1)) if n_b > 1 else 0.0
                pooled_std = float(
                    np.hypot(
                        math.sqrt((n_a - 1) / pooled_df) * std_a,
                        math.sqrt((n_b - 1) / pooled_df) * std_b,
                    )
                )
                se = pooled_std * math.sqrt(1.0 / n_a + 1.0 / n_b)
                exact_unpaired_summary = (
                    float(exact_mean_a - exact_mean_b),
                    se,
                    pooled_df,
                )
            a, b = float_a, float_b
        else:
            # Independent inference squares deviations too; keep it in the same
            # float64 measurement domain instead of overflowing finite float32 data.
            with np.errstate(over="ignore", invalid="ignore"):
                a = np.asarray(a, dtype=np.float64)
                b = np.asarray(b, dtype=np.float64)
        _require_finite_values(a, name="values_a")
        _require_finite_values(b, name="values_b")

    if exact_pair_summary is None and exact_unpaired_summary is None:
        if paired:
            # Preserve small residuals in pairs whose huge offsets cancel.
            # Only scale the operands first if a difference exceeds float64.
            with np.errstate(over="ignore"):
                paired_deltas = a - b
            if not np.isfinite(paired_deltas).all():
                scaled_a, scaled_b = _common_binary_scaled(a, b)
                paired_deltas = scaled_a - scaled_b
            a, b = _common_binary_scaled(paired_deltas, np.zeros_like(paired_deltas))
        else:
            a, b = _common_binary_scaled(a, b)

    try:
        from scipy import stats

        if exact_pair_summary is not None:
            mean_difference, difference_std = exact_pair_summary
            if difference_std == 0.0:
                stat_val = float(np.copysign(np.inf, mean_difference))
            else:
                stat_val = mean_difference / (difference_std / math.sqrt(len(a)))
            result = (stat_val, 2.0 * stats.t.sf(abs(stat_val), len(a) - 1))
            test_name = "paired t-test"
        elif exact_unpaired_summary is not None:
            mean_difference, se, pooled_df = exact_unpaired_summary
            if se == 0.0:
                if mean_difference == 0.0:
                    stat_val = float("nan")
                    raw_p = float("nan")
                else:
                    stat_val = float(np.copysign(np.inf, mean_difference))
                    raw_p = 0.0
            else:
                stat_val = mean_difference / se
                raw_p = float(2.0 * stats.t.sf(abs(stat_val), pooled_df))
            result = (stat_val, raw_p)
            test_name = "independent t-test"
        elif paired:
            result = stats.ttest_rel(a, b)
            test_name = "paired t-test"
        else:
            result = stats.ttest_ind(a, b)
            test_name = "independent t-test"
        # scipy returns (statistic, pvalue) tuple
        stat_val = float(result[0])
        p_val = _require_p_value(
            result[1], name=f"p_value returned by {test_name}"
        )
    except ImportError:
        raise ImportError("scipy is required for t-test. Install with: pip install scipy")

    if exact_pair_summary is not None:
        mean_difference, difference_std = exact_pair_summary
        effect = (
            mean_difference / difference_std
            if difference_std > 0.0
            else float(np.copysign(np.inf, mean_difference))
        )
    elif paired:
        effect = _paired_cohens_d(a, b)
    elif orig_a.dtype.kind in "iu" and orig_b.dtype.kind in "iu":
        effect = cohens_d(orig_a, orig_b)
    else:
        effect = cohens_d(a, b)

    return SignificanceResult(
        test_name=test_name,
        statistic=stat_val,
        p_value=p_val,
        significant=p_val < alpha_value,
        alpha=alpha_value,
        effect_size=effect,
        method_a=method_a,
        method_b=method_b,
    )


def mann_whitney_comparison(
    values_a: NDArray[np.float64] | list[float],
    values_b: NDArray[np.float64] | list[float],
    alpha: float = 0.05,
    method_a: str = "A",
    method_b: str = "B",
) -> SignificanceResult:
    """Perform Mann-Whitney U test (non-parametric).

    Args:
        values_a: Values for first method
        values_b: Values for second method
        alpha: Significance level
        method_a: Name of first method
        method_b: Name of second method

    Returns:
        SignificanceResult with test results

    Raises:
        ValueError: If ``alpha`` is not a finite probability strictly between
            0 and 1, either sample is empty, or scipy returns an invalid
            p-value.
    """
    alpha_value = _require_alpha(alpha)
    a = _require_sample_vector(values_a, name="values_a")
    b = _require_sample_vector(values_b, name="values_b")
    _require_finite_values(a, name="values_a")
    _require_finite_values(b, name="values_b")

    if len(a) == 0 or len(b) == 0:
        raise ValueError(
            f"independent Mann-Whitney test requires non-empty groups (got {len(a)} and {len(b)})"
        )

    rank_a, rank_b = a, b
    kinds = {a.dtype.kind, b.dtype.kind}
    if kinds <= {"i", "u", "f"} and kinds & {"i", "u"}:
        # Pooling a counter with a floating sample can round the counter into
        # a false tie. Use exact values to derive the common ordinal scale.
        def exact_values(sample: NDArray[np.float64]) -> list[int | Fraction]:
            if sample.dtype.kind in "iu":
                return [int(value) for value in sample]
            return [Fraction(*value.as_integer_ratio()) for value in sample]

        exact_a, exact_b = exact_values(a), exact_values(b)
        order = {value: index for index, value in enumerate(sorted(set(exact_a) | set(exact_b)))}
        rank_a = np.asarray([float(order[value]) for value in exact_a])
        rank_b = np.asarray([float(order[value]) for value in exact_b])

    if np.all(rank_a == rank_a[0]) and np.all(rank_b == rank_a[0]):
        # Every cross-group pair is a tie.  The exact permutation null puts
        # all mass at U=n_a*n_b/2, hence p=1; scipy's asymptotic tie variance
        # is zero and some supported versions return NaN instead.
        stat_val = len(a) * len(b) / 2.0
        p_val = 1.0
    else:
        try:
            from scipy import stats

            result = stats.mannwhitneyu(rank_a, rank_b, alternative="two-sided")
            # scipy returns (statistic, pvalue) tuple
            stat_val = float(result[0])
            p_val = _require_p_value(
                result[1], name="p_value returned by Mann-Whitney U"
            )
        except ImportError:
            raise ImportError(
                "scipy is required for Mann-Whitney test. Install with: pip install scipy"
            )

    # Compute rank-biserial correlation as effect size (Kerby 2014):
    # r = 2*U1/(n_a*n_b) - 1, where scipy's statistic is U1 (pairs favoring a).
    # Positive means a > b, matching the cohens_d sign convention used by the
    # parametric tests in this module.
    n_a, n_b = len(a), len(b)
    r = (2 * stat_val) / (n_a * n_b) - 1

    return SignificanceResult(
        test_name="Mann-Whitney U",
        statistic=stat_val,
        p_value=p_val,
        significant=p_val < alpha_value,
        alpha=alpha_value,
        effect_size=r,
        method_a=method_a,
        method_b=method_b,
    )


def wilcoxon_comparison(
    values_a: NDArray[np.float64] | list[float],
    values_b: NDArray[np.float64] | list[float],
    alpha: float = 0.05,
    method_a: str = "A",
    method_b: str = "B",
) -> SignificanceResult:
    """Perform Wilcoxon signed-rank test (paired non-parametric).

    Caveat: the reported ``effect_size`` is Cohen's d computed on the raw
    values, not a rank-based effect size.  The standard companion to this
    test is the matched-pairs rank-biserial correlation; interpret the
    parametric d alongside a rank test with care.  d_z is deliberately NOT
    used here: its denominator is zero for a perfectly consistent shift, and
    unlike the paired t statistic -- which is itself infinite for that input --
    a rank statistic stays finite, so an unbounded effect size beside it
    cannot be exported by ``_preflight_significance_results``.

    Args:
        values_a: Values for first method
        values_b: Values for second method
        alpha: Significance level
        method_a: Name of first method
        method_b: Name of second method

    Returns:
        SignificanceResult with test results

    Raises:
        ValueError: If ``alpha`` is not a finite probability strictly between
            0 and 1, scipy returns an invalid p-value, or the paired samples
            differ in length, hold fewer than 2 pairs, or are identical, for
            which the Wilcoxon signed-rank statistic is undefined.
    """
    alpha_value = _require_alpha(alpha)
    a = _require_sample_vector(values_a, name="values_a")
    b = _require_sample_vector(values_b, name="values_b")
    _require_finite_values(a, name="values_a")
    _require_finite_values(b, name="values_b")

    if len(a) != len(b):
        raise ValueError(
            f"Wilcoxon signed-rank test requires equal-length samples "
            f"(got {len(a)} and {len(b)})"
        )
    _require_exact_str("method_a", method_a)
    _require_exact_str("method_b", method_b)
    integer_differences = (
        [int(left) - int(right) for left, right in zip(a, b, strict=True)]
        if a.dtype.kind in "iu" and b.dtype.kind in "iu" else None
    )
    identical = (
        not any(integer_differences)
        if integer_differences is not None else bool(np.array_equal(a, b))
    )
    if a.size > 0 and identical:
        raise ValueError(
            f"Paired comparison '{method_a}' vs '{method_b}' has identical "
            "samples; the Wilcoxon signed-rank statistic is undefined"
        )
    if len(a) < 2:
        raise ValueError(
            f"Wilcoxon signed-rank test requires at least 2 pairs (got {len(a)})"
        )

    try:
        from scipy import stats

        if integer_differences is not None:
            # The signed-rank test depends only on signs, zeros and ordering of
            # absolute differences. Preserve these exactly before SciPy casts
            # integer observations to float64, which can erase whole pairs.
            rank_input = _rank_exact_differences(integer_differences)
            result = stats.wilcoxon(rank_input, alternative="two-sided")
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                float_a = np.asarray(a, dtype=np.float64)
                float_b = np.asarray(b, dtype=np.float64)
            _require_finite_values(float_a, name="values_a")
            _require_finite_values(float_b, name="values_b")
            with np.errstate(over="ignore"):
                paired_deltas = float_a - float_b
            if not np.isfinite(paired_deltas).all():
                exact_differences = [
                    Fraction.from_float(float(left)) - Fraction.from_float(float(right))
                    for left, right in zip(float_a, float_b, strict=True)
                ]
                rank_input = _rank_exact_differences(exact_differences)
                result = stats.wilcoxon(rank_input, alternative="two-sided")
            else:
                result = stats.wilcoxon(float_a, float_b, alternative="two-sided")
        # scipy returns (statistic, pvalue) tuple
        stat_val = float(result[0])
        p_val = _require_p_value(
            result[1], name="p_value returned by Wilcoxon signed-rank"
        )
    except ImportError:
        raise ImportError("scipy is required for Wilcoxon test. Install with: pip install scipy")

    effect = cohens_d(a, b)

    return SignificanceResult(
        test_name="Wilcoxon signed-rank",
        statistic=stat_val,
        p_value=p_val,
        significant=p_val < alpha_value,
        alpha=alpha_value,
        effect_size=effect,
        method_a=method_a,
        method_b=method_b,
    )


def _rank_exact_differences[ExactDiffT: (int, Fraction)](
    differences: Iterable[ExactDiffT],
) -> NDArray[np.float64]:
    """Map exact differences to signed ordinal ranks for Wilcoxon signed-rank."""
    magnitudes = sorted({abs(value) for value in differences if value})
    order = {value: index for index, value in enumerate(magnitudes, start=1)}
    return np.asarray([
        0.0 if value == 0 else float(order[abs(value)]) * (1 if value > 0 else -1)
        for value in differences
    ])


def bonferroni_correction(
    p_values: list[float],
    alpha: float = 0.05,
) -> tuple[list[bool], float]:
    """Apply Bonferroni correction for multiple comparisons.

    Args:
        p_values: List of p-values from multiple tests
        alpha: Family-wise significance level

    Returns:
        Tuple of (list of significant booleans, corrected alpha)

    Raises:
        ValueError: If ``alpha`` is not strictly between 0 and 1 or any
            p-value is not finite and inside [0, 1].
    """
    alpha_value = _require_alpha(alpha)
    validated_p_values = [
        _require_p_value(p_value, name=f"p_values[{index}]")
        for index, p_value in enumerate(p_values)
    ]
    n_tests = len(validated_p_values)
    if n_tests == 0:
        return [], alpha_value
    corrected_alpha = alpha_value / n_tests
    significant = [p < corrected_alpha for p in validated_p_values]
    return significant, corrected_alpha


def holm_correction(
    p_values: list[float],
    alpha: float = 0.05,
) -> list[bool]:
    """Apply Holm-Bonferroni step-down correction.

    More powerful than Bonferroni while still controlling FWER.

    Args:
        p_values: List of p-values from multiple tests
        alpha: Family-wise significance level

    Returns:
        List of significant booleans

    Raises:
        ValueError: If ``alpha`` is not strictly between 0 and 1 or any
            p-value is not finite and inside [0, 1].
    """
    alpha_value = _require_alpha(alpha)
    validated_p_values = [
        _require_p_value(p_value, name=f"p_values[{index}]")
        for index, p_value in enumerate(p_values)
    ]
    significant, _ = _holm_decisions(validated_p_values, alpha_value)
    return significant


def _holm_decisions(
    p_values: list[float], alpha: float
) -> tuple[list[bool], list[float]]:
    """Return Holm decisions and each record's effective step-down threshold."""

    n_tests = len(p_values)
    # Tied p-values have the same decision, but their rank-specific thresholds
    # are retained in SignificanceResult.alpha. Keep those record identities
    # deterministic by preserving the caller's order within a tie.
    sorted_indices = np.argsort(p_values, kind="stable")
    significant = [False] * n_tests
    thresholds = [alpha] * n_tests
    stopped_threshold: float | None = None
    for rank, raw_index in enumerate(sorted_indices):
        index = int(raw_index)
        rank_threshold = alpha / (n_tests - rank)
        if stopped_threshold is None and p_values[index] < rank_threshold:
            significant[index] = True
            thresholds[index] = rank_threshold
        else:
            if stopped_threshold is None:
                stopped_threshold = rank_threshold
            thresholds[index] = stopped_threshold
    return significant, thresholds


def common_final_window(step_counts: Mapping[str, int], window: int, metric: str) -> int:
    """Return the number of final steps every method averages, or fail closed.

    The documented ``min(window, n_steps)`` convention only holds when it
    yields the same window for every method. When ``window`` exceeds the
    shortest trace and the traces differ in length, a per-method minimum
    would silently compare methods over different horizons.

    Raises:
        ValueError: If ``step_counts`` is empty, a step count is not a positive
            integer, or the per-method ``min(window, n_steps)`` values disagree.
    """
    window = _require_positive_int("window", window)
    if not step_counts:
        raise ValueError("at least one method is required to derive a final window")
    final_windows = {
        min(window, _require_positive_int("step count", n_steps))
        for n_steps in step_counts.values()
    }
    if len(final_windows) != 1:
        described = ", ".join(
            f"{name}: {n_steps} steps" for name, n_steps in sorted(step_counts.items())
        )
        _require_exact_str("metric", metric)
        raise ValueError(
            f"window={window} exceeds the shortest '{metric}' trace and the traces differ "
            f"in length ({described}); every method must average the same number of "
            "final steps"
        )
    return final_windows.pop()


def pairwise_comparisons(
    results: "dict[str, AggregatedResults]",  # noqa: F821
    metric: str = "squared_error",
    test: str = "ttest",
    correction: str = "bonferroni",
    alpha: float = 0.05,
    window: int = 100,
) -> dict[tuple[str, str], SignificanceResult]:
    """Perform all pairwise comparisons between methods.

    Args:
        results: Dictionary mapping config name to AggregatedResults
        metric: Metric to compare
        test: Test to use ("ttest", "mann_whitney", or "wilcoxon")
        correction: Multiple comparison correction ("bonferroni" or "holm")
        alpha: Significance level
        window: Number of final steps to average

    Returns:
        Dictionary mapping (method_a, method_b) to SignificanceResult

    Raises:
        ValueError: If ``alpha`` is not a finite probability strictly between
            0 and 1, ``test`` or ``correction`` is unknown (even when fewer than
            two methods leave nothing to compare), ``window`` is not positive, a
            metric has no steps, seed identities are duplicated, seeds do not match
            metric rows, seeds
            differ between methods used by a paired test, or ``window`` exceeds
            the shortest trace while trace lengths differ between methods.
            Paired rows are aligned by seed identity; Mann-Whitney samples
            remain unpaired.
    """
    from alberta_framework.utils.experiments import AggregatedResults

    if type(test) is not str:
        raise ValueError("test is invalid")
    if test not in ("ttest", "mann_whitney", "wilcoxon"):
        raise ValueError(f"Unknown test: {test}")
    if type(correction) is not str or correction not in ("bonferroni", "holm"):
        raise ValueError(f"Unknown correction: {correction}")
    alpha_value = _require_alpha(alpha)
    window = _require_positive_int("window", window)

    names = list(results.keys())
    n = len(names)

    # Extract final values for each method
    metric_arrays: dict[str, NDArray[np.float64]] = {}
    seeds_by_name: dict[str, list[int]] = {}
    for name, agg in results.items():
        if not isinstance(agg, AggregatedResults):
            raise TypeError(f"Expected AggregatedResults, got {type(agg)}")
        arr = agg.metric_arrays[metric]
        _require_exact_str("name", name)
        if len(set(agg.seeds)) != len(agg.seeds):
            raise ValueError(f"AggregatedResults '{name}' contains duplicate seeds")
        _require_exact_str("name", name)
        _require_exact_str("metric", metric)
        if len(agg.seeds) != arr.shape[0]:
            raise ValueError(
                f"AggregatedResults '{name}' seed count ({len(agg.seeds)}) does not match "
                f"metric rows ({arr.shape[0]}) for '{metric}'"
            )
        _require_exact_str("name", name)
        _require_exact_str("metric", metric)
        if arr.shape[1] == 0:
            raise ValueError(
                f"AggregatedResults '{name}' must contain at least one metric step "
                f"for '{metric}'"
            )
        metric_arrays[name] = arr
        seeds_by_name[name] = agg.seeds

    if n < 2:
        return {}

    final_window = common_final_window(
        {name: arr.shape[1] for name, arr in metric_arrays.items()}, window, metric
    )
    final_values: dict[str, NDArray[np.float64]] = {}
    for name, arr in metric_arrays.items():
        window_values = arr[:, -final_window:]
        _require_finite_values(window_values, name=f"metric '{name}' final window")
        work = np.asarray(window_values, dtype=np.float64)
        # Scaling first can erase a small residual beside cancelling large steps.
        final_mean = _compensated_mean_along_axis(
            work, axis=1, name=f"metric '{name}' final window"
        )
        _require_finite_statistics(final_mean, name=f"metric '{name}' final window")
        final_values[name] = final_mean

    # Perform all pairwise comparisons
    comparisons: dict[tuple[str, str], SignificanceResult] = {}
    p_values: list[float] = []

    for i in range(n):
        for j in range(i + 1, n):
            name_a, name_b = names[i], names[j]
            values_a = final_values[name_a]
            values_b = final_values[name_b]

            if test in ("ttest", "wilcoxon"):
                seeds_a = seeds_by_name[name_a]
                seeds_b = seeds_by_name[name_b]
                if set(seeds_a) != set(seeds_b):
                    raise ValueError(
                        f"Paired comparison '{name_a}' vs '{name_b}' requires equal seed sets"
                    )
                index_b_by_seed = {seed: index for index, seed in enumerate(seeds_b)}
                values_b = values_b[[index_b_by_seed[seed] for seed in seeds_a]]

            if test == "ttest":
                result = ttest_comparison(
                    values_a,
                    values_b,
                    paired=True,
                    alpha=alpha_value,
                    method_a=name_a,
                    method_b=name_b,
                )
            elif test == "mann_whitney":
                result = mann_whitney_comparison(
                    values_a,
                    values_b,
                    alpha=alpha_value,
                    method_a=name_a,
                    method_b=name_b,
                )
            else:  # wilcoxon
                result = wilcoxon_comparison(
                    values_a,
                    values_b,
                    alpha=alpha_value,
                    method_a=name_a,
                    method_b=name_b,
                )

            comparisons[(name_a, name_b)] = result
            p_values.append(result.p_value)

    # Apply multiple comparison correction
    if correction == "bonferroni":
        significant_list, corrected_alpha = bonferroni_correction(p_values, alpha_value)
        decision_thresholds = [corrected_alpha] * len(p_values)
    else:
        significant_list, decision_thresholds = _holm_decisions(p_values, alpha_value)

    # Update significance based on correction
    corrected_comparisons: dict[tuple[str, str], SignificanceResult] = {}
    for (key, result), sig, decision_threshold in zip(
        comparisons.items(), significant_list, decision_thresholds, strict=True
    ):
        corrected_comparisons[key] = SignificanceResult(
            test_name=f"{result.test_name} ({correction})",
            statistic=result.statistic,
            p_value=result.p_value,
            significant=sig,
            alpha=decision_threshold,
            effect_size=result.effect_size,
            method_a=result.method_a,
            method_b=result.method_b,
        )

    return corrected_comparisons


def bootstrap_ci(
    values: NDArray[np.float64] | list[float],
    statistic: str = "mean",
    confidence_level: float = 0.95,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute bootstrap confidence interval.

    Args:
        values: Array of values
        statistic: Statistic to bootstrap ("mean" or "median")
        confidence_level: Confidence level
        n_bootstrap: Number of bootstrap samples
        seed: Random seed

    Returns:
        Tuple of (point_estimate, ci_lower, ci_upper)

    Raises:
        ValueError: If ``values`` is empty or contains a non-finite sample,
            ``statistic`` is not ``"mean"`` or ``"median"``, ``confidence_level``
            is not strictly between 0 and 1, ``n_bootstrap`` is not positive, or
            ``seed`` is not a non-negative integer.
    """
    arr = _require_sample_vector(values, name="values")
    if len(arr) == 0:
        raise ValueError(
            "bootstrap_ci requires at least one value; got an empty array "
            "(a NaN interval would be indistinguishable from a real CI)"
        )
    _require_finite_values(arr, name="values")
    if type(statistic) is not str or statistic not in ("mean", "median"):
        raise ValueError("statistic must be either 'mean' or 'median'")
    confidence_level = _validate_confidence_level(confidence_level)
    n_bootstrap = _require_positive_int("n_bootstrap", n_bootstrap)
    if n_bootstrap > _BOOTSTRAP_MAX_COUNT:
        raise ValueError(
            f"n_bootstrap count must be an integer in [1, {_BOOTSTRAP_MAX_COUNT}]"
        )
    sample_count = require_parallel_count("sample count", len(arr), _BOOTSTRAP_BUDGET)
    require_step_units(n_bootstrap, sample_count, _BOOTSTRAP_BUDGET)
    rng = np.random.default_rng(_require_bootstrap_seed(seed))

    stat_func = np.mean if statistic == "mean" else np.median
    if arr.dtype.kind in "iu":
        # Integer counters can retain unit differences far above float64's
        # exact-integer range; converting to float64 first rounds them, so a
        # uint64 sample with a genuine spread can even report std 0.0.
        integers = [int(value) for value in arr]
        if statistic == "mean":
            point_estimate = float(Fraction(sum(integers), len(integers)))
            bootstrap_stats = _bootstrap_exact_integer_means(integers, rng, n_bootstrap)
        else:
            ordered_integers = sorted(integers)
            point_estimate = _exact_integer_quartile(ordered_integers, 2)
            bootstrap_stats_list: list[float] = []
            for _ in range(n_bootstrap):
                sample = rng.choice(arr, size=len(arr), replace=True)
                sample_integers = sorted(int(value) for value in sample)
                bootstrap_stats_list.append(_exact_integer_quartile(sample_integers, 2))
            bootstrap_stats = np.asarray(bootstrap_stats_list, dtype=np.float64)
        restore = 1.0
    else:
        work = np.asarray(arr, dtype=np.float64)
        scaled, scale_array = _scaled_float64_values(arr, name="values", axis=None)
        scale = float(scale_array.item())
        if statistic == "mean":
            point_estimate = _compensated_mean(work, name="values")
            bootstrap_stats = _bootstrap_compensated_means(
                work, rng, n_bootstrap, name="values"
            )
            restore = 1.0
        else:
            point_estimate = float(stat_func(scaled) * scale)
            bootstrap_stats_list = []
            for _ in range(n_bootstrap):
                sample = rng.choice(scaled, size=len(scaled), replace=True)
                bootstrap_stats_list.append(float(stat_func(sample)))
            bootstrap_stats = np.asarray(bootstrap_stats_list, dtype=np.float64)
            restore = scale

    # Percentile method
    lower_percentile = (1 - confidence_level) / 2 * 100
    upper_percentile = (1 + confidence_level) / 2 * 100
    ci_lower = float(np.percentile(bootstrap_stats, lower_percentile) * restore)
    ci_upper = float(np.percentile(bootstrap_stats, upper_percentile) * restore)

    return point_estimate, ci_lower, ci_upper
