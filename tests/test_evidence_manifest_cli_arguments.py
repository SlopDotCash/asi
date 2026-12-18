"""Argument validation for the evidence-manifest CLI.

argparse prefix matching silently accepted --ro as --root and --out as
--output, so a typo'd flag could validate or write the wrong path.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from alberta_framework.evaluation.evidence_manifest_cli import _parser


@pytest.mark.unit
@pytest.mark.parametrize(
    "argv",
    [["--ro", "/tmp"], ["--out", "/tmp/manifest.json"], ["--r", "/tmp"], ["--o", "/tmp/x"]],
)
def test_abbreviated_long_options_refused(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        _parser().parse_args(argv)
    assert excinfo.value.code == 2


@pytest.mark.unit
def test_exact_long_options_still_parse(tmp_path: Path) -> None:
    args = _parser().parse_args(
        ["--root", str(tmp_path), "--output", str(tmp_path / "manifest.json")]
    )
    assert args.root == tmp_path
    assert args.output == tmp_path / "manifest.json"
