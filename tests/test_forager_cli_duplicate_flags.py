"""The Forager CLI refuses duplicate boolean flags.

Plain ``store_true`` silently accepts each flag twice (including the
--no-channel-means/--no-channel-counts aliases for one dest), so a
duplicated flag is indistinguishable from a single deliberate one.
"""

import pytest

from alberta_framework.forager_cli import _parser

FLAGS = [
    "--paper-protocol",
    "--no-channel-means",
    "--attest-reference-protocol",
    "--list-paper-baselines",
    "--protocol-only",
    "--allow-nonstandard-foragax-version",
]


@pytest.mark.parametrize("flag", FLAGS)
def test_duplicate_flag_is_refused(
    flag: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        _parser().parse_args([flag, flag])
    assert excinfo.value.code == 2
    assert "may only be given once" in capsys.readouterr().err


def test_duplicate_alias_spellings_are_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        _parser().parse_args(["--no-channel-means", "--no-channel-counts"])
    assert excinfo.value.code == 2
    assert "may only be given once" in capsys.readouterr().err


def test_single_flags_still_work() -> None:
    args = _parser().parse_args(FLAGS)
    assert args.paper_protocol is True
    assert args.no_channel_means is True
    assert args.list_paper_baselines is True
    assert args.protocol_only is True
