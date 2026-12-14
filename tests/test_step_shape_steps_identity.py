import pytest

from alberta_framework.steps._smoke_record_validation import require_step_shape


@pytest.mark.parametrize("steps", [True, 1.0, -1, 2**31, "3", None])
def test_require_step_shape_rejects_non_exact_steps(steps):
    with pytest.raises(ValueError, match="steps must be an exact integer"):
        require_step_shape("shape", (1, 3), steps=steps)


def test_require_step_shape_rejects_non_string_name():
    with pytest.raises(ValueError, match="name must be a non-empty exact string"):
        require_step_shape(123, (3, 4), steps=3)  # type: ignore[arg-type]


def test_require_step_shape_accepts_exact_steps():
    assert require_step_shape("shape", (3, 4), steps=3) == (3, 4)
