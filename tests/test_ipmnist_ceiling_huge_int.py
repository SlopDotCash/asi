"""Huge-int wall_seconds must fail as ValueError, not leak a numpy TypeError."""

from pathlib import Path

import numpy as np
import pytest

from alberta_framework.benchmarks.ipmnist_ceiling import _publish_run

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("wall_seconds", [10**400, -(10**400)])
def test_publish_run_refuses_huge_int_wall_seconds(
    tmp_path: Path, wall_seconds: int
) -> None:
    with pytest.raises(ValueError, match="wall_seconds must be a finite"):
        _publish_run(
            tmp_path,
            tag="stationary_sigma0_ndecay099",
            spec_name="sigma0_ndecay099",
            seed=0,
            permutation_mode="identity",
            n_tasks=1,
            per_step=np.zeros((1, 5_000), dtype=np.uint8),
            per_task=np.zeros(1, dtype=np.float64),
            wall_seconds=wall_seconds,
            provenance={},
        )
    assert list(tmp_path.iterdir()) == []
