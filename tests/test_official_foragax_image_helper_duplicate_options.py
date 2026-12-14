"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks import _official_foragax_image_helper as helper

pytestmark = pytest.mark.unit


def test_duplicate_scalar_option_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        helper._parser().parse_args(
            [
                "extract-source",
                "--archive", "a.tar",
                "--archive", "b.tar",
                "--destination", "d",
                "--commit", "c",
                "--lock-sha256", "h",
            ]
        )
    assert excinfo.value.code == 2


def test_store_true_flag_may_still_repeat() -> None:
    args = helper._parser().parse_args(
        ["verify-debian", "--manifest", "m.json", "--allow-unbound", "--allow-unbound"]
    )
    assert args.allow_unbound is True
