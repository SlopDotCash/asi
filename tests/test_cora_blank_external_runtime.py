"""CORA family blank external runtimes."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.cora_development import CORAFamily


def test_a_blank_external_runtime_is_refused() -> None:
    for runtime in ("", " ", "\t"):
        with pytest.raises(ValueError, match="external_runtime"):
            CORAFamily("atari", 6, 2, 50_000_000, runtime)
    family = CORAFamily("atari", 6, 2, 50_000_000, "ALE/Atari ROMs")
    assert family.external_runtime == "ALE/Atari ROMs"
