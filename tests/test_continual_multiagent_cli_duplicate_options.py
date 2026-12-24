"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation import continual_multiagent_cli

pytestmark = pytest.mark.unit


def test_duplicate_scalar_option_is_rejected() -> None:
    with pytest.raises(SystemExit) as excinfo:
        continual_multiagent_cli.main(['--seed-start', '1', '--seed-start', '2'])
    assert excinfo.value.code == 2


def test_single_scalar_option_still_parses() -> None:
    args = continual_multiagent_cli._parser().parse_args(['--seed-start', '7'])
    assert str(args.seed_start) == '7'
