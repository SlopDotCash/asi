"""Verify mode must not silently ignore a generation --output."""
import pytest
from alberta_framework.evaluation.scale_robust_feature_cli import main

def test_verify_with_output_is_rejected(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["--verify", str(tmp_path / "a.json"), "--output", str(tmp_path / "b.json")])
    assert exc.value.code == 2

def test_verify_alone_still_reports_missing_file(tmp_path):
    assert main(["--verify", str(tmp_path / "missing.json")]) in (1, 2)
