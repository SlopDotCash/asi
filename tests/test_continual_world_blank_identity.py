"""Continual-world blank runtime identity fields."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.continual_world_qualification import IsolatedRuntimeIdentity


def _identity(platform: str) -> IsolatedRuntimeIdentity:
    return IsolatedRuntimeIdentity(
        image_digest="sha256:" + "a" * 64,
        mujoco_archive_sha256="b" * 64,
        python_version="3.12",
        tensorflow_version="2.16",
        mujoco_py_version="2.1",
        gym_version="0.26",
        numpy_version="1.26",
        platform=platform,
    )


def test_a_blank_platform_is_refused() -> None:
    for platform in ("", " ", "\t"):
        with pytest.raises(ValueError, match="platform"):
            _identity(platform)
    assert _identity("linux").platform == "linux"
