import numpy as np
import pytest

from alberta_framework.utils.metrics import (
    compute_recovery_lengths,
    compute_running_mean,
)


def test_a_numpy_integer_window_reads_as_its_value():
    got = compute_running_mean([1.0, 2.0, 3.0], window_size=np.int64(2))
    assert np.isnan(got[0])
    assert got[1:].tolist() == [1.5, 2.5]
    lengths = compute_recovery_lengths(
        [1.0, 2.0], [0], 1.0, window_size=np.int32(1)
    )
    assert lengths.tolist() == [1]


@pytest.mark.parametrize("window", [True, np.bool_(True), 2.0, 0, -1])
def test_a_window_that_is_not_a_positive_integer_is_refused(window):
    with pytest.raises(ValueError, match="window_size"):
        compute_running_mean([1.0, 2.0], window_size=window)
