"""Verify mode must not silently ignore generation options."""
import pytest
from alberta_framework.evaluation.continual_multiagent_cli import main

def test_verify_with_output_is_rejected(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["--verify", str(tmp_path / "a.json"), "--output", str(tmp_path / "b.json")])
    assert exc.value.code == 2

def test_verify_with_generation_option_is_rejected(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["--verify", str(tmp_path / "a.json"), "--seed-start", "1"])
    assert exc.value.code == 2

def test_verify_alone_still_reports_missing_file(tmp_path):
    assert main(["--verify", str(tmp_path / "missing.json")]) == 1
