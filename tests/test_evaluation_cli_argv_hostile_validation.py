"""Hostile argv containers for the evaluation evidence CLI entry points."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation import (
    continual_ia_cli,
    continual_multiagent_cli,
    evidence_manifest_cli,
    ftl_decision_cli,
    recurring_feature_cli,
    scale_robust_feature_cli,
)

ENTRYPOINTS = [
    continual_ia_cli.main,
    continual_multiagent_cli.main,
    evidence_manifest_cli.main,
    ftl_decision_cli.main,
    recurring_feature_cli.main,
    scale_robust_feature_cli.main,
]


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
@pytest.mark.parametrize(
    "argv",
    [
        "--help",
        b"--help",
        {"--help": 1},
        [1, 2],
        [("--help",)],
        5,
        {"--verify"},
    ],
)
def test_cli_argv_requires_exact_str_sequence(entrypoint, argv, capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        entrypoint(argv)
    assert excinfo.value.code == 2
    assert "argv must be" in capsys.readouterr().err
