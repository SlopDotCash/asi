"""Atomic --output publication for the evidence-manifest CLI."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from alberta_framework.evaluation import evidence_manifest_cli

pytestmark = pytest.mark.unit


def _stub_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        evidence_manifest_cli, "build_evidence_manifest", lambda root: object()
    )
    monkeypatch.setattr(
        evidence_manifest_cli, "evidence_manifest_json", lambda manifest: "{}\n"
    )
    monkeypatch.setattr(
        evidence_manifest_cli, "evidence_manifest_exit_code", lambda manifest: 0
    )


def test_output_is_published_complete_without_temp_leftovers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_manifest(monkeypatch)
    output = tmp_path / "manifest.json"

    assert evidence_manifest_cli.main(["--output", str(output)]) == 0

    assert output.read_text(encoding="utf-8") == "{}\n"
    assert list(tmp_path.iterdir()) == [output]


def test_failed_publish_leaves_no_partial_output_to_block_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _stub_manifest(monkeypatch)

    def fail_link(src: Any, dst: Any) -> None:
        raise OSError("simulated publish failure")

    monkeypatch.setattr(os, "link", fail_link)
    output = tmp_path / "manifest.json"

    assert evidence_manifest_cli.main(["--output", str(output)]) == 2
    assert not output.exists()
    assert list(tmp_path.iterdir()) == []
