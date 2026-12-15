"""Smoke CLI plain-integer option parsing (alberta_framework.cli)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import alberta_framework.cli as cli


def test_step1_seed_and_steps_read_plain_digits_only(monkeypatch) -> None:
    seen = {}

    def fake_run(config, *, steps, seed, final_window):
        seen.update(steps=steps, seed=seed)
        return SimpleNamespace(finite=True, to_dict=lambda: {"finite": True})

    monkeypatch.setattr(cli, "run_step1_smoke", fake_run)
    assert cli.step1_smoke_main(["--steps", "10", "--seed", "5"]) == 0
    assert seen == {"steps": 10, "seed": 5}
    for argv in (["--seed", "1_0"], ["--seed", "+5"], ["--steps", "1_0"]):
        with pytest.raises(SystemExit) as excinfo:
            cli.step1_smoke_main(argv)
        assert excinfo.value.code == 2
