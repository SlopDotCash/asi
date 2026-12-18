"""plan_pytest_shards refuses duplicate/abbreviated scalar options.

Plain argparse ``store`` is last-wins, so a repeated ``--nodeids``,
``--shards`` or ``--label`` silently planned shards from the second
value and dropped the first, and ``--shard`` abbreviated ``--shards``.
``--python-version`` is append and may still repeat.
"""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = (Path(__file__).resolve().parents[1]
          / ".github" / "scripts" / "plan_pytest_shards.py")
_spec = importlib.util.spec_from_file_location("plan_pytest_shards", SCRIPT)
plan_pytest_shards = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(plan_pytest_shards)

BASE = ["--nodeids", "nodeids.txt", "--shards", "2",
        "--python-version", "3.12", "--label", "unit"]


@pytest.mark.parametrize(
    "argv",
    [
        BASE + ["--nodeids", "other.txt"],
        BASE + ["--shards", "3"],
        BASE + ["--label", "other"],
    ],
)
def test_duplicate_scalar_option_is_refused(argv, capsys):
    with pytest.raises(SystemExit) as excinfo:
        plan_pytest_shards.main(argv)
    assert excinfo.value.code == 2
    assert "may only be given once" in capsys.readouterr().err


def test_abbreviated_option_is_refused(capsys):
    with pytest.raises(SystemExit) as excinfo:
        plan_pytest_shards.main(
            ["--nodeids", "nodeids.txt", "--shard", "2",
             "--python-version", "3.12", "--label", "unit"])
    assert excinfo.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_repeated_python_version_still_appends(tmp_path, capsys, monkeypatch):
    nodeids = tmp_path / "nodeids.txt"
    nodeids.write_text("tests/test_a.py::test_one\n", encoding="utf-8")
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert plan_pytest_shards.main(
        ["--nodeids", str(nodeids), "--shards", "1",
         "--python-version", "3.11", "--python-version", "3.12",
         "--label", "unit"]) == 0
    out = capsys.readouterr().out
    assert '"python":"3.11"' in out
    assert '"python":"3.12"' in out
