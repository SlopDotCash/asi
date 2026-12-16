"""Regression tests: integer options read plain decimal digits only."""

from unittest.mock import patch

import pytest

from alberta_framework.benchmarks import upgd_label_emnist as lane


@pytest.mark.parametrize("spelling", ["4_00", "+400", " 400", "٤٠٠"])
def test_non_plain_n_tasks_spellings_are_refused(spelling: str) -> None:
    with pytest.raises(SystemExit) as caught:
        lane.main(["plan", "--plan-out", "unused.json", "--seed-list", "1",
                   "--n-tasks", spelling])
    assert caught.value.code == 2


def test_non_plain_seed_list_entry_is_refused() -> None:
    with patch.object(lane, "_cmd_plan") as cmd:
        lane.main(["plan", "--plan-out", "unused.json", "--seed-list", "1,2"])
        args = cmd.call_args.args[0]
    with pytest.raises(ValueError):
        lane._plain_int("1_0")
    assert args.seed_list == "1,2"
