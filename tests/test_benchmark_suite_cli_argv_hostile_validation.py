"""Hostile argv containers for benchmark suite/audit CLI entry points."""

from __future__ import annotations

import pytest

from alberta_framework.benchmarks import (
    ipmnist_campaign_tools,
    ipmnist_ceiling,
    nap_ipmnist,
    native_supervised_suite,
    new_directions_v5_v6_audit,
    plasticity_diagnostics,
)

ENTRYPOINTS = [
    nap_ipmnist,
    native_supervised_suite,
    new_directions_v5_v6_audit,
    plasticity_diagnostics,
    ipmnist_campaign_tools,
    ipmnist_ceiling,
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
    with pytest.raises(SystemExit) as excinfo:
        entrypoint.main(("--help",))
    assert excinfo.value.code == 0
