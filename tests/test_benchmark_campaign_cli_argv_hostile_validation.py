"""Hostile argv containers for remaining benchmark CLI entry points."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks import (
    ipmnist_screening,
    micro_continual,
    reference_life_scorecard,
    rule_discovery,
    rule_discovery_summary,
    upgd_ipmnist,
    upgd_label_emnist,
)

ENTRYPOINTS = [
    ipmnist_screening,
    micro_continual,
    rule_discovery,
    rule_discovery_summary,
    reference_life_scorecard,
    upgd_ipmnist,
    upgd_label_emnist,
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

def test_upgd_main_v2_compat_rejects_hostile_argv() -> None:
    with pytest.raises(SystemExit) as excinfo:
        upgd_ipmnist.main_v2_compat({"--help": 1})
    assert excinfo.value.code == 2
