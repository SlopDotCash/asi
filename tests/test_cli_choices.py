"""Smoke CLI choice parsing (alberta_framework.cli)."""

from __future__ import annotations

from types import SimpleNamespace

import alberta_framework.cli as cli


def _fake_result():
    return SimpleNamespace(finite=True, to_dict=lambda: {"finite": True})


def test_step1_optimizer_and_normalizer_read_in_any_capitalisation(monkeypatch) -> None:
    seen = {}

    def fake_run(config, *, steps, seed, final_window):
        seen["config"] = config
        return _fake_result()

    monkeypatch.setattr(cli, "run_step1_smoke", fake_run)
    assert cli.step1_smoke_main(["--optimizer", "LMS", "--normalizer", "EMA"]) == 0
    assert seen["config"].optimizer == "lms"
    assert seen["config"].normalizer == "ema"


def test_step2_stream_reads_in_any_capitalisation(monkeypatch) -> None:
    seen = {}

    def fake_run(config, *, steps, seed, final_window):
        seen["config"] = config
        return _fake_result()

    monkeypatch.setattr(cli, "run_step2_smoke", fake_run)
    assert cli.step2_smoke_main(["--stream", "Polynomial"]) == 0
    assert seen["config"].stream == "polynomial"
