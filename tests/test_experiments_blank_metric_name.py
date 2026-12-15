"""Experiments metrics history blank metric names."""

from __future__ import annotations

import pytest

from alberta_framework.utils.experiments import _require_metrics_history


def test_a_blank_metric_name_is_refused() -> None:
    for key in ("", " ", "\t"):
        with pytest.raises(ValueError, match="metric names"):
            _require_metrics_history([{key: 1.0}])
    assert _require_metrics_history([{"loss": 1.0}]) == [{"loss": 1.0}]
