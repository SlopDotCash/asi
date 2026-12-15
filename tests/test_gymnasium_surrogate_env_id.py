"""Surrogate env ids must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.streams.gymnasium import make_gymnasium_stream

pytestmark = pytest.mark.unit


def test_rejects_surrogate_env_id() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        make_gymnasium_stream("Cart\ud800")
