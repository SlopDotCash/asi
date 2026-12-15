import numpy as np

from alberta_framework.utils.statistics import compute_timeseries_statistics


def test_nested_list_reads_like_the_array():
    rows = [[1.0, 2.0], [3.0, 4.0]]
    from_list = compute_timeseries_statistics(rows)  # type: ignore[arg-type]
    from_array = compute_timeseries_statistics(np.asarray(rows, dtype=np.float64))
    for listed, arrayed in zip(from_list, from_array, strict=True):
        assert np.array_equal(listed, arrayed)
