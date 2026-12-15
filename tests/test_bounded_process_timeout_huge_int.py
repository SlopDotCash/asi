import pytest

from alberta_framework.benchmarks.forager_matched_executor import (
    _run_bounded_process as executor_run,
)
from alberta_framework.benchmarks.forager_matched_qualification import (
    _run_bounded_process as qualification_run,
)

HUGE = 10**400


@pytest.mark.parametrize("value", [HUGE, -HUGE])
@pytest.mark.parametrize("run", [executor_run, qualification_run])
def test_huge_int_timeout_raises_value_error(run, value):
    with pytest.raises(ValueError, match="timeout must be finite and positive"):
        run(
            ["true"],
            timeout=value,
            maximum_stdout_bytes=1,
            maximum_stderr_bytes=1,
        )
