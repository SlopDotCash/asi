"""aggregate_evidence must gate its bootstrap scalars up front.

Before this gate, ``confidence_level``/``bootstrap_resamples``/
``bootstrap_seed`` were only validated inside
``paired_bootstrap_mean_interval`` -- after every ``ConditionResult`` had
been revalidated and re-summarized -- so a hostile identity (e.g. a
``Decimal`` confidence level) crashed late or after wasted work instead
of failing closed at the entry point, unlike ``ContinualMultiAgentConfig``
which gates the same three scalars at construction. Passing an empty
results list pins the ordering: the scalar error must win over the
results error, while valid scalars keep the original results error.
"""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
from typing import Any

import numpy as np
import pytest

from alberta_framework.evaluation.continual_multiagent import (
    ContinualMultiAgentConfig,
    aggregate_evidence,
)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"confidence_level": Decimal("0.95")}, "confidence_level"),
        ({"confidence_level": "0.95"}, "confidence_level"),
        ({"confidence_level": True}, "confidence_level"),
        ({"confidence_level": None}, "confidence_level"),
        ({"confidence_level": float("nan")}, "confidence_level"),
        ({"confidence_level": float("inf")}, "confidence_level"),
        ({"confidence_level": 0.0}, "confidence_level"),
        ({"confidence_level": 1.0}, "confidence_level"),
        ({"confidence_level": 0.99999999}, "confidence_level"),
        ({"confidence_level": 1e-50}, "confidence_level"),
        ({"bootstrap_resamples": True}, "bootstrap_resamples"),
        ({"bootstrap_resamples": 0}, "bootstrap_resamples"),
        ({"bootstrap_resamples": -5}, "bootstrap_resamples"),
        ({"bootstrap_resamples": 10.0}, "bootstrap_resamples"),
        ({"bootstrap_resamples": "10000"}, "bootstrap_resamples"),
        ({"bootstrap_seed": True}, "bootstrap_seed"),
        ({"bootstrap_seed": -1}, "bootstrap_seed"),
        ({"bootstrap_seed": 2**32}, "bootstrap_seed"),
        ({"bootstrap_seed": 1.5}, "bootstrap_seed"),
        ({"bootstrap_seed": "7"}, "bootstrap_seed"),
    ],
)
def test_aggregate_evidence_gates_bootstrap_scalars_first(
    kwargs: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        aggregate_evidence([], config=ContinualMultiAgentConfig(), **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"confidence_level": 0.95},
        {"confidence_level": Fraction(19, 20)},
        {"confidence_level": np.float32(0.95)},
        {"bootstrap_resamples": 1},
        {"bootstrap_resamples": np.int64(10_000)},
        {"bootstrap_seed": 0},
        {"bootstrap_seed": 2**32 - 1},
        {"bootstrap_seed": np.uint32(7)},
    ],
)
def test_aggregate_evidence_valid_scalars_keep_results_error(
    kwargs: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="results must be non-empty"):
        aggregate_evidence([], config=ContinualMultiAgentConfig(), **kwargs)
