"""Paired-bootstrap helpers must not coerce non-float64-array identities."""

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pytest

from alberta_framework.evaluation.continual_ia import (
    paired_bootstrap_mean_interval as ia_interval,
)
from alberta_framework.evaluation.continual_multiagent import (
    paired_bootstrap_mean_interval as multiagent_interval,
)

pytestmark = pytest.mark.unit

HELPERS = (ia_interval, multiagent_interval)


class HostileArray(np.ndarray):
    def __new__(cls) -> "HostileArray":
        return np.asarray([1.0, 2.0], dtype=np.float64).view(cls)


@pytest.mark.parametrize("helper", HELPERS)
@pytest.mark.parametrize(
    "differences",
    [
        [1.0, 2.0],
        (1.0, 2.0),
        ["1.5", "2.5"],
        [True, False],
        [Decimal("1.5"), Decimal("2.5")],
        "12",
        {1.0: "a", 2.0: "b"},
        np.asarray([1, 2], dtype=np.int64),
        np.asarray([1.0, 2.0], dtype=np.float32),
        np.asarray([True, False]),
        np.ma.array([1.0, 2.0], mask=[False, True]),
        HostileArray(),
        None,
    ],
)
def test_non_float64_ndarray_identities_fail_closed(helper, differences) -> None:
    with pytest.raises(TypeError, match="exact float64 ndarray"):
        helper(
            differences,  # type: ignore[arg-type]
            confidence_level=0.95,
            resamples=100,
            seed=7,
        )


@pytest.mark.parametrize("helper", HELPERS)
def test_exact_float64_ndarray_is_accepted(helper) -> None:
    interval = helper(
        np.asarray([1.0, 2.0], dtype=np.float64),
        confidence_level=0.95,
        resamples=100,
        seed=7,
    )
    assert interval.estimate == 1.5
    assert interval.sample_size == 2
