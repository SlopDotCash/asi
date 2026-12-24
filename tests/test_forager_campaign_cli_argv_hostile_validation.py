"""Hostile argv containers for forager-matched/foragax CLI entry points."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks import (
    foragax_open_screen,
    forager_matched_campaign,
    forager_matched_qualification,
    forager_matched_sealed_evaluation_campaign,
    official_foragax,
)

ENTRYPOINTS = [
    forager_matched_campaign,
    forager_matched_qualification,
    forager_matched_sealed_evaluation_campaign,
    foragax_open_screen,
    official_foragax,
]

HOSTILE = [{"--help": 1}, {"--help"}, "--help", b"--help", 5, [1, 2], (1,), [b"--help"]]


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
@pytest.mark.parametrize("hostile", HOSTILE)
def test_main_rejects_hostile_argv_container(entrypoint, hostile) -> None:
    with pytest.raises(SystemExit) as excinfo:
        entrypoint.main(hostile)
    assert excinfo.value.code == 2


@pytest.mark.parametrize("entrypoint", ENTRYPOINTS)
def test_main_help_still_exits_zero(entrypoint) -> None:
    with pytest.raises(SystemExit) as excinfo:
        entrypoint.main(["--help"])
    assert excinfo.value.code == 0
