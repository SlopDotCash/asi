"""Hostile argv containers for evaluation campaign CLI entry points."""

from __future__ import annotations

import pytest

from alberta_framework.evaluation import (
    activation_feature_campaign,
    bimu_matched_campaign,
    bounded_elastic_matched_runner,
)

ENTRYPOINTS = [
    activation_feature_campaign,
    bimu_matched_campaign,
    bounded_elastic_matched_runner,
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
