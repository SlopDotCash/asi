"""Over-long Foragax v4 launcher index expressions fail as launcher errors."""

from __future__ import annotations

import argparse

import pytest

from alberta_framework.benchmarks._official_foragax_v4_launcher import (
    LauncherError,
    _validate_arguments,
)

pytestmark = pytest.mark.unit


def _arguments(index: str) -> argparse.Namespace:
    return argparse.Namespace(
        python="/opt/alberta-runtime/bin/python",
        python_flag=["-I", "-B"],
        trusted_python_path="/opt/continual-foragax-agents/src",
        trusted_python_path_mode="isolated-runpy-prepend-v1",
        entrypoint="/opt/continual-foragax-agents/src/continuing_main.py",
        config="/opt/continual-foragax-agents/config.py",
        index=index,
        save_path="/run/alberta/output/official-results",
        checkpoint_path="/run/alberta/output/official-checkpoints",
        stdout_log="/run/alberta/output/stdout.log",
        stderr_log="/run/alberta/output/stderr.log",
        export_format="oci-read-only-stdout-tar-v4",
        max_steps=None,
        gpu=False,
    )


@pytest.mark.parametrize(
    "index",
    [
        "9" * 5000,
        "0:" + "9" * 5000,
        "9" * 5000 + ":1",
        "99999999999",
    ],
)
def test_overlong_index_is_a_launcher_error(index: str) -> None:
    with pytest.raises(LauncherError, match="index expression is not canonical"):
        _validate_arguments(_arguments(index))
