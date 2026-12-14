"""Merge mode must not silently ignore run options."""
import pytest
from alberta_framework.benchmarks.upgd_ipmnist import main

def test_merge_with_partial_out_is_rejected(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["--merge-partials", str(tmp_path / "a.json"),
              "--partial-out", str(tmp_path / "b.json")])
    assert exc.value.code == 2

def test_merge_with_run_option_is_rejected(tmp_path):
    with pytest.raises(SystemExit) as exc:
        main(["--merge-partials", str(tmp_path / "a.json"), "--learners", "upgd_w"])
    assert exc.value.code == 2

def test_direct_aggregate_still_disabled():
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2
