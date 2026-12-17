"""native_supervised_suite surrogate spec text must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.native_supervised_suite import BenchmarkSpec

pytestmark = pytest.mark.unit


def _spec(canonical_dataset: str, native_transform: str) -> BenchmarkSpec:
    return BenchmarkSpec(
        "ipmnist", 200, 10, False, False, canonical_dataset, native_transform, False
    )


def test_rejects_surrogate_canonical_dataset() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _spec("bad\ud800", "fixed permutation")


def test_rejects_surrogate_native_transform() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _spec("MNIST train split", "bad\udfff")


def test_ordinary_accepted() -> None:
    spec = _spec("MNIST train split", "fixed permutation")
    assert spec.benchmark_id == "ipmnist"
