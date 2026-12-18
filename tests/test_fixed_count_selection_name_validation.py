"""require_positive_builtin_int refuses blank/control/surrogate names.

The name is interpolated into every later error message, so a blank
name yields a nameless diagnostic and a control-character or
surrogate name can forge log lines or defer a UnicodeEncodeError to
whoever prints the error.
"""

import pytest

from alberta_framework._fixed_count_selection import require_positive_builtin_int


@pytest.mark.parametrize("name", ["", " ", "  \t ", "count\nforged", "count\x7f", "\ud800count"])
def test_blank_control_or_surrogate_name_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="non-blank exact string"):
        require_positive_builtin_int(1, name=name)


def test_ordinary_name_still_works() -> None:
    assert require_positive_builtin_int(3, name="seed count") == 3
    with pytest.raises(ValueError, match="seed count must be a positive"):
        require_positive_builtin_int(0, name="seed count")
