"""Surrogate screen identifiers must fail closed as ScreenError."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.foragax_open_screen import (
    FrozenConfiguration,
    ScreenError,
)

pytestmark = pytest.mark.unit


def _config(**overrides: object) -> FrozenConfiguration:
    kwargs: dict[str, object] = dict(path="p", sha256="0" * 64, agent="agent", entrypoint="entry")
    kwargs.update(overrides)
    return FrozenConfiguration(**kwargs)  # type: ignore[arg-type]


def test_rejects_surrogate_agent() -> None:
    with pytest.raises(ScreenError, match="must be valid UTF-8"):
        _config(agent="agent\ud800")


def test_rejects_surrogate_entrypoint() -> None:
    with pytest.raises(ScreenError, match="must be valid UTF-8"):
        _config(entrypoint="entry\ud800")


def test_ordinary_config_accepted() -> None:
    assert _config().agent == "agent"
