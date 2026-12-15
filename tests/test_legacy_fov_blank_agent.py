"""Legacy FOV run spec blank agent."""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework.benchmarks.forager_results import LegacyFOVSQLiteRunSpec


def test_a_blank_agent_is_refused() -> None:
    for value in ("", " ", "\t"):
        with pytest.raises(ValueError, match="agent must be a non-empty string"):
            LegacyFOVSQLiteRunSpec(
                agent=value,
                path=Path("run.db"),
                config_path=Path("config.json"),
                run_index=0,
                stored_seed=0,
                expected_config_agent="Greedy",
                expected_aperture_size=15,
            )
