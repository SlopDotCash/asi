"""Gymnasium stream blank env ids."""

from __future__ import annotations

import pytest

from alberta_framework.streams.gymnasium import make_gymnasium_stream


def test_a_blank_env_id_is_refused() -> None:
    for env_id in ("", " ", "\t"):
        with pytest.raises(ValueError, match="env_id"):
            make_gymnasium_stream(env_id)
