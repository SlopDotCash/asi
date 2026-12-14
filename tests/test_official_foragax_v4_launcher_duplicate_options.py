"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import sys

import pytest

from alberta_framework.benchmarks import _official_foragax_v4_launcher as launcher

pytestmark = pytest.mark.unit

_ARGV = [
    "launcher",
    "--python",
    "/opt/alberta-runtime/bin/python",
    "--python-flag=-I",
    "--python-flag=-B",
    "--trusted-python-path",
    "/opt/continual-foragax-agents/src",
    "--trusted-python-path-mode",
    "isolated-runpy-prepend-v1",
    "--entrypoint",
    "/opt/continual-foragax-agents/src/continuing_main.py",
    "--config",
    "/opt/continual-foragax-agents/config.json",
    "--index",
    "0",
    "--save-path",
    "/run/alberta/output/official-results",
    "--checkpoint-path",
    "/run/alberta/output/official-checkpoints",
    "--stdout-log",
    "/run/alberta/output/stdout.log",
    "--stderr-log",
    "/run/alberta/output/stderr.log",
    "--export-format",
    "oci-read-only-stdout-tar-v4",
]


def test_duplicate_scalar_option_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys, "argv", [*_ARGV, "--config", "/opt/continual-foragax-agents/other.json"]
    )
    with pytest.raises(SystemExit) as excinfo:
        launcher._arguments()
    assert excinfo.value.code == 2


def test_single_scalar_options_and_repeated_python_flag_parse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "argv", _ARGV)
    args = launcher._arguments()
    assert args.config == "/opt/continual-foragax-agents/config.json"
    assert args.python_flag == ["-I", "-B"]
