"""Fixed-count positive integer validation with NumPy integers."""

from __future__ import annotations

import numpy as np
import pytest

from alberta_framework._fixed_count_selection import require_positive_builtin_int


def test_require_positive_builtin_int_reads_a_numpy_integer() -> None:
    assert require_positive_builtin_int(np.int64(3), name="count") == 3
    assert type(require_positive_builtin_int(np.int32(3), name="count")) is int
    for value in (True, 0, -1, 2.0):
        with pytest.raises(ValueError, match="count"):
            require_positive_builtin_int(value, name="count")
