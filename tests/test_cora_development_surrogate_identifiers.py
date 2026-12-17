"""cora_development surrogate external_runtime must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.cora_development import CORAFamily

pytestmark = pytest.mark.unit


def test_rejects_surrogate_external_runtime() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        CORAFamily("atari", 6, 2, 50_000_000, "bad\ud800")


def test_ordinary_external_runtime_accepted() -> None:
    family = CORAFamily("atari", 6, 2, 50_000_000, "ALE/Atari ROMs")
    assert family.external_runtime == "ALE/Atari ROMs"
