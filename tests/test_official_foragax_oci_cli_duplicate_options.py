"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks._official_foragax_oci_cli import build_parser

pytestmark = pytest.mark.unit


def _parser():
    return build_parser(
        base_image_default="base",
        source_commit_default="commit",
        uv_binary_sha256_default="0" * 64,
    )


def test_duplicate_scalar_option_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        _parser().parse_args(
            ["cpu-probe", "--image-id", "sha256:a", "--image-id", "sha256:b"]
        )
    assert excinfo.value.code == 2


def test_append_options_may_still_repeat() -> None:
    args = _parser().parse_args(
        [
            "emit-launch",
            "--image-id",
            "sha256:a",
            "--entrypoint",
            "src/continuing_main.py",
            "--config",
            "/opt/continual-foragax-agents/config.json",
            "--index",
            "0",
            "--gpu",
            "--device-path",
            "/dev/nvidia0",
            "--device-path",
            "/dev/nvidiactl",
        ]
    )
    assert args.device_path == ["/dev/nvidia0", "/dev/nvidiactl"]
