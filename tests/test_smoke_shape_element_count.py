import pytest

from alberta_framework.steps._smoke_record_validation import require_step_shape

_INT32_MAX = 2**31 - 1


def test_require_step_shape_rejects_element_count_above_int32() -> None:
    with pytest.raises(ValueError, match="element count"):
        require_step_shape("shape", (1, _INT32_MAX, _INT32_MAX), steps=1)


def test_require_step_shape_accepts_bounded_and_empty_shapes() -> None:
    assert require_step_shape("shape", (2, 3, 4), steps=2) == (2, 3, 4)
    assert require_step_shape("shape", (1, 0, _INT32_MAX), steps=1) == (
        1,
        0,
        _INT32_MAX,
    )
