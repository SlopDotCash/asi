"""Empty campaign directories must not silently resolve to the cwd.

``Path("")`` is ``Path(".")``, so ``--screen-dir ""`` (for example from an
unset shell variable) used to read rule-discovery shards from whatever
directory the command ran in. Both directory options are required inputs
and an empty value is a usage error, never a request for the cwd.
"""

from pathlib import Path

import pytest

import alberta_framework.benchmarks.rule_discovery_summary as summary_module
from alberta_framework.benchmarks.rule_discovery_summary import main


@pytest.mark.parametrize(
    "argv",
    [
        ["--screen-dir", "", "--confirm-dir", "confirm"],
        ["--screen-dir", "screen", "--confirm-dir", ""],
    ],
)
def test_main_rejects_empty_campaign_directory(
    argv: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_if_called(*args: object, **kwargs: object) -> dict[str, object]:
        raise AssertionError("summary builder must not run for an empty directory")

    monkeypatch.setattr(summary_module, "build_rule_discovery_summary", fail_if_called)

    with pytest.raises(SystemExit) as excinfo:
        main(argv)

    assert excinfo.value.code == 2
    assert "directory path must not be empty" in capsys.readouterr().err


def test_main_accepts_explicit_campaign_directories(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: dict[str, object] = {}

    def fake_build(
        screen_dir: Path, confirm_dir: Path, *, seeds: list[int]
    ) -> dict[str, object]:
        seen["screen_dir"] = screen_dir
        seen["confirm_dir"] = confirm_dir
        seen["seeds"] = seeds
        return {"ok": True}

    monkeypatch.setattr(summary_module, "build_rule_discovery_summary", fake_build)

    assert main(["--screen-dir", "screen", "--confirm-dir", "confirm"]) == 0
    assert seen == {
        "screen_dir": Path("screen"),
        "confirm_dir": Path("confirm"),
        "seeds": [0, 1, 2],
    }
    assert '"ok": true' in capsys.readouterr().out
