"""Forager results blank config keys."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_results import _flatten_json


def test_a_blank_config_key_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ValueError, match="config object keys"):
            _flatten_json({value: 1})
    assert _flatten_json({"lr": 0.1}) == {"lr": 0.1}
