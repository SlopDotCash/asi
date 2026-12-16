"""Duplicate --reference-npz (name, seed) entries fail before any run."""

from __future__ import annotations

import pytest

from alberta_framework import forager_cli

pytestmark = pytest.mark.integration


def test_duplicate_reference_npz_name_seed_rejected_before_running(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as error:
        forager_cli.main(
            (
                "--reference-npz",
                "RTU-PPO:0:results/a.npz",
                "--reference-npz",
                "RTU-PPO:0:results/b.npz",
            )
        )

    assert error.value.code == 2
    assert "duplicate --reference-npz entries for (name, seed): RTU-PPO:0" in (
        capsys.readouterr().err
    )
