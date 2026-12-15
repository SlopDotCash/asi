"""Fixed-count selection blank names."""

from __future__ import annotations

import pytest

from alberta_framework._fixed_count_selection import require_positive_builtin_int


def test_a_blank_name_is_refused() -> None:
    for name in ("", " ", "\t"):
        with pytest.raises(ValueError, match="name"):
            require_positive_builtin_int(3, name=name)
    assert require_positive_builtin_int(3, name="count") == 3
