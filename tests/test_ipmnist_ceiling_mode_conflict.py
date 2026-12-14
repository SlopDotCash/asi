"""Mode-specific ceiling options must not be silently ignored."""
import pytest
from alberta_framework.benchmarks.ipmnist_ceiling import main

def test_batch_mode_rejects_spec(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["batch", "--output-dir", str(tmp_path), "--seed", "1", "--spec", "x"])
    assert exc.value.code == 2

def test_batch_mode_rejects_n_tasks(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["batch", "--output-dir", str(tmp_path), "--seed", "1", "--n-tasks", "3"])
    assert exc.value.code == 2

def test_run_mode_rejects_epochs(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["full", "--output-dir", str(tmp_path), "--seed", "1", "--epochs", "3"])
    assert exc.value.code == 2

def test_run_mode_rejects_batch_size(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["full", "--output-dir", str(tmp_path), "--seed", "1", "--batch-size", "3"])
    assert exc.value.code == 2
