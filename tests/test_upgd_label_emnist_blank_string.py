"""UPGD label EMNIST blank strings."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.upgd_label_emnist import _require_nonempty_string


def test_a_blank_string_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ValueError, match="learner"):
            _require_nonempty_string("learner", value)
    assert _require_nonempty_string("learner", "upgd") == "upgd"
