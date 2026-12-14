"""Scale-robust window/memory gates must refuse facade spellings.

``phase_window_records`` reduced any array-like trace without a
dtype or domain gate: a complex trace silently summed only its
real parts, a bool trace summed as 1.0/0.0 squared errors, and a
negative entry cancelled against positive ones inside a window
sum that still looked non-negative. ``validate_runtime_memory``
compared accounting with plain dict equality, so float spellings
(``24.0``), an int standing in for a bool flag (``1`` for
``True``), and a bool standing in for a zero count (``False``
for ``0``) all passed as the frozen budget, and conditions
outside the frozen set were ignored.
"""

import copy

import numpy as np
import pytest

from alberta_framework.evaluation.scale_robust_feature import (
    EXPECTED_MEMORY,
    frozen_stream_config,
    phase_window_records,
    validate_runtime_memory,
)

pytestmark = pytest.mark.unit


def _valid_errors() -> np.ndarray:
    config = frozen_stream_config()
    return np.full((config.num_steps,), 0.5, dtype=np.float64)


def test_phase_window_records_accept_real_nonnegative_trace():
    config = frozen_stream_config()
    records = phase_window_records(_valid_errors(), config)
    assert len(records) == 9
    assert records[0].phase_squared_error_sum == pytest.approx(0.5 * 3_000)


def test_phase_window_records_refuse_complex_trace():
    config = frozen_stream_config()
    errors = np.full((config.num_steps,), 1.0 + 100.0j, dtype=np.complex128)
    with pytest.raises(ValueError, match="real numeric dtype"):
        phase_window_records(errors, config)


def test_phase_window_records_refuse_bool_trace():
    config = frozen_stream_config()
    errors = np.ones((config.num_steps,), dtype=np.bool_)
    with pytest.raises(ValueError, match="real numeric dtype"):
        phase_window_records(errors, config)


def test_phase_window_records_refuse_negative_entry():
    config = frozen_stream_config()
    errors = _valid_errors()
    errors[0] = -5.0
    with pytest.raises(ValueError, match="non-negative"):
        phase_window_records(errors, config)


def test_validate_runtime_memory_accepts_exact_frozen_budget():
    assert validate_runtime_memory(copy.deepcopy(EXPECTED_MEMORY)) is True


@pytest.mark.parametrize(
    "condition,key,bad",
    [
        ("scale_robust_retained", "active_pair_slots", 24.0),
        ("scale_robust_retained", "candidate_archive_is_counted", 1),
        ("legacy_retained", "normalizer_scalars", False),
        ("scale_robust_retained", "active_pair_slots", "24"),
    ],
)
def test_validate_runtime_memory_refuses_facade_spellings(condition, key, bad):
    accounting = copy.deepcopy(EXPECTED_MEMORY)
    accounting[condition][key] = bad
    assert validate_runtime_memory(accounting) is False


def test_validate_runtime_memory_refuses_extra_condition():
    accounting = copy.deepcopy(EXPECTED_MEMORY)
    accounting["bogus_condition"] = {"active_pair_slots": 24}
    assert validate_runtime_memory(accounting) is False


def test_validate_runtime_memory_refuses_wrong_value_and_missing_key():
    accounting = copy.deepcopy(EXPECTED_MEMORY)
    accounting["scale_robust_retained"]["active_pair_slots"] = 25
    assert validate_runtime_memory(accounting) is False
    accounting = copy.deepcopy(EXPECTED_MEMORY)
    del accounting["legacy_retained"]["normalizer_bytes"]
    assert validate_runtime_memory(accounting) is False
