"""Empty --root must not silently alias the current working directory."""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework.evaluation import evidence_manifest_cli

pytestmark = pytest.mark.unit


def test_main_rejects_empty_root_before_building_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail(root: Path) -> dict[str, object]:
        raise AssertionError(f"manifest built for root {root!r}")

    monkeypatch.setattr(evidence_manifest_cli, "build_evidence_manifest", _fail)

    with pytest.raises(SystemExit) as excinfo:
        evidence_manifest_cli.main(["--root", ""])

    assert excinfo.value.code == 2


def test_main_accepts_explicit_nonempty_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[Path] = []

    def _build(root: Path) -> dict[str, object]:
        seen.append(root)
        return {"schema": "test"}

    monkeypatch.setattr(evidence_manifest_cli, "build_evidence_manifest", _build)
    monkeypatch.setattr(
        evidence_manifest_cli, "evidence_manifest_json", lambda manifest: "{}\n"
    )
    monkeypatch.setattr(
        evidence_manifest_cli, "evidence_manifest_exit_code", lambda manifest: 0
    )

    assert evidence_manifest_cli.main(["--root", str(tmp_path)]) == 0
    assert seen == [tmp_path]
