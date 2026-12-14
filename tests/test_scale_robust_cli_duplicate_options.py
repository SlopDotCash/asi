"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation import scale_robust_feature_cli

pytestmark = pytest.mark.unit


def test_duplicate_scalar_option_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        scale_robust_feature_cli.main(['--output', 'a.json', '--output', 'b.json'])
    assert excinfo.value.code == 2


def test_single_scalar_option_still_parses() -> None:
    args = scale_robust_feature_cli._parser().parse_args(['--output', 'new.json'])
    assert str(args.output) == 'new.json'
