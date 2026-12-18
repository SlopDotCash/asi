"""validate_result must reject effective ranks the profile cannot produce."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from alberta_framework.benchmarks.plasticity_diagnostics import (
    FROZEN_SEEDS,
    INPUT_DIM,
    run_diagnostic,
    validate_result,
)

pytestmark = pytest.mark.integration


def _result() -> object:
    rows = 12
    values = np.arange(rows * INPUT_DIM, dtype=np.float32).reshape(rows, INPUT_DIM)
    images = (values % 256) / 255.0
    labels = np.asarray([index % 10 for index in range(rows)], dtype=np.int32)
    return run_diagnostic(images, labels, seed=FROZEN_SEEDS[0])


@pytest.mark.parametrize("rank", [100.0, 0.5])
def test_validator_rejects_impossible_effective_rank(rank: float) -> None:
    result = _result()
    # contract-smoke: examples_per_task=4, hidden_width=8, so the feature
    # matrix is (4, 8) and no effective rank above 4 (or in (0, 1)) exists.
    forged = dataclasses.replace(
        result,
        arms=tuple(
            dataclasses.replace(arm, effective_rank=(rank, rank))
            for arm in result.arms
        ),
    )
    with pytest.raises(ValueError, match="effective rank"):
        validate_result(forged)
