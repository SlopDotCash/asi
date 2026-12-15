"""Fixed-count selection with a NumPy integer count."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from alberta_framework._fixed_count_selection import stable_smallest_mask


def test_stable_smallest_mask_reads_a_numpy_integer_count() -> None:
    scores = jnp.array([[3.0, 1.0, 2.0]])
    expected = stable_smallest_mask(scores, 2)
    assert bool(jnp.array_equal(stable_smallest_mask(scores, np.int64(2)), expected))
    assert bool(jnp.array_equal(stable_smallest_mask(scores, np.int32(2)), expected))
    with pytest.raises(ValueError, match="count"):
        stable_smallest_mask(scores, True)
