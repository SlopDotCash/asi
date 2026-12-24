"""Duplicate scalar options must fail closed instead of last-wins."""

from __future__ import annotations

import pytest

from alberta_framework.forager_cli import _parser

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "argv",
    [
        ["--steps", "1", "--steps", "999"],
        ["--gamma=0.9", "--gamma=0.5"],
        ["--preset", "relearning", "--preset", "unending"],
        ["--output", "a.json", "--output", "b.json"],
    ],
)
def test_duplicate_scalar_option_is_rejected(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        _parser().parse_args(argv)
    assert excinfo.value.code == 2
    assert "may only be given once" in capsys.readouterr().err


def test_single_scalars_and_repeatable_options_still_parse() -> None:
    args = _parser().parse_args(
        [
            "--steps",
            "10",
            "--agent",
            "alberta",
            "--agent",
            "random",
            "--reference-npz",
            "a:0:a.npz",
            "--reference-npz",
            "b:1:b.npz",
            "--paper-protocol",
        ]
    )
    assert args.steps == 10
    assert args.agents == ["alberta", "random"]
    assert len(args.reference_npz) == 2
    assert args.paper_protocol is True
