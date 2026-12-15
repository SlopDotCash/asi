"""Forager paired comparison blank baseline."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager_results import ForagerPairedComparison


def _comparison(**overrides: object) -> ForagerPairedComparison:
    kwargs: dict[str, object] = {
        "candidate": "cand",
        "baseline": "base",
        "candidate_privileged": False,
        "baseline_privileged": False,
        "metric": "mean_reward",
        "seeds": (1,),
        "mean_difference": 0.0,
        "ci_low": 0.0,
        "ci_high": 0.0,
        "confidence": 0.95,
    }
    kwargs.update(overrides)
    return ForagerPairedComparison(**kwargs)  # type: ignore[arg-type]


def test_a_blank_baseline_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ValueError, match="baseline"):
            _comparison(baseline=value)
    assert _comparison().baseline == "base"
