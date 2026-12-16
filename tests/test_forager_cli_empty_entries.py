"""Empty comma entries in forager CLI lists are typos, not entries to drop.

``--seeds 1,,2`` (or a trailing comma) silently ran the schedule
without the missing entry instead of refusing the argument.
"""

from __future__ import annotations

import pytest

from alberta_framework import forager_cli


@pytest.mark.parametrize(
    "argv",
    (
        ("--seeds", "1,,2"),
        ("--seeds", "1,"),
        ("--seeds", ",1"),
        ("--hidden-sizes", "64,,32"),
        ("--actor-hidden-sizes", "64,"),
        ("--critic-hidden-sizes", ",64"),
        ("--reward-trace-decays", "0.9,,0.99"),
        ("--reward-trace-decays", "0.9,"),
    ),
)
def test_empty_comma_entries_are_refused(argv: tuple[str, str]) -> None:
    with pytest.raises(SystemExit) as error:
        forager_cli._parser().parse_args(argv)
    assert error.value.code == 2


def test_well_formed_lists_still_parse() -> None:
    args = forager_cli._parser().parse_args(
        (
            "--seeds",
            "1, 2",
            "--hidden-sizes",
            "64,32",
            "--reward-trace-decays",
            "0.9,0.99",
        )
    )
    assert args.seeds == (1, 2)
    assert args.hidden_sizes == (64, 32)
    assert args.reward_trace_decays == (0.9, 0.99)
