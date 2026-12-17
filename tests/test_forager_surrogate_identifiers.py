"""forager surrogate identifiers must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.forager import environment_rng_schedule_sha256

pytestmark = pytest.mark.unit


def test_rejects_surrogate_identity() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        environment_rng_schedule_sha256("bad\ud800")


def test_rejects_low_surrogate_identity() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        environment_rng_schedule_sha256("bad\udfff")


def test_ordinary_identity_accepted() -> None:
    assert len(environment_rng_schedule_sha256("schedule_v1")) == 64
