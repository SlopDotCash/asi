"""continual_world_qualification surrogate strings must fail closed as ValueError."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks.continual_world_qualification import (
    IsolatedRuntimeIdentity,
)

pytestmark = pytest.mark.unit


def _identity(**overrides: object) -> IsolatedRuntimeIdentity:
    values: dict[str, object] = {
        "image_digest": "sha256:" + "0" * 64,
        "mujoco_archive_sha256": "0" * 64,
        "python_version": "3.12",
        "tensorflow_version": "2",
        "mujoco_py_version": "2",
        "gym_version": "0",
        "numpy_version": "1",
        "platform": "linux",
    }
    values.update(overrides)
    return IsolatedRuntimeIdentity(**values)  # type: ignore[arg-type]


def test_rejects_surrogate_python_version() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _identity(python_version="bad\ud800")


def test_rejects_surrogate_platform_low() -> None:
    with pytest.raises(ValueError, match="must be valid UTF-8"):
        _identity(platform="bad\udfff")


def test_ordinary_identity_accepted() -> None:
    assert _identity().platform == "linux"
