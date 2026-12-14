"""--dry-run must not silently ignore --output-dir."""
import pytest
from alberta_framework.benchmarks.forager_matrix import main

def test_dry_run_with_output_dir_is_rejected(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path / "m.json"), "--dry-run",
              "--output-dir", str(tmp_path / "out")])
    assert exc.value.code == 2

def test_run_without_output_dir_is_rejected(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path / "m.json")])
    assert exc.value.code == 2

def test_dry_run_alone_reaches_manifest_loading(tmp_path):
    assert main([str(tmp_path / "missing.json"), "--dry-run"]) == 2
