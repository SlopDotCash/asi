"""compute_stability_gap reference must be scalar or one value per step."""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework.utils.metrics import compute_stability_gap


def test_length_one_reference_is_not_a_scalar_for_a_longer_trace() -> None:
    with pytest.raises(
        ValueError, match="must be scalar or match online_performance"
    ):
        compute_stability_gap([0.0, 0.0, 0.0], [1.0])


def test_scalar_and_full_length_references_still_work() -> None:
    scalar = compute_stability_gap([0.0, 0.0, 0.0], 1.0)
    assert scalar.mean == 1.0
    np.testing.assert_allclose(scalar.per_step, [1.0, 1.0, 1.0])

    full = compute_stability_gap([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    assert full.mean == 1.0
    np.testing.assert_allclose(full.per_step, [1.0, 1.0, 1.0])

    # A length-one reference is one value per step for a length-one trace.
    single = compute_stability_gap([0.0], [1.0])
    assert single.mean == 1.0
