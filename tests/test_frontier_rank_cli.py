"""frontier_rank must refuse unknown or conflicting mode flags.

Mode selection was two membership tests on ``sys.argv``: a typo such as
``--winner-only`` silently fell through to the human-readable table, and
``--json --winners-only`` silently dropped the JSON request, both with a
success exit.  ``build`` is stubbed so no screening shards are read.
"""
import contextlib
import importlib.util
import io
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "outputs/ipmnist_screening/frontier_rank.py"

SAMPLE = {
    "base": "upgd_ema_norm_sigma0",
    "base_screen_mean": 0.5,
    "base_confirm_mean": None,
    "results": [
        {"config_name": "sigma0_gate_beta05", "confirmation_candidate": True},
        {"config_name": "sigma0_eps1e6", "confirmation_candidate": False},
    ],
}


def load_frontier_rank():
    spec = importlib.util.spec_from_file_location("frontier_rank_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.build = lambda: SAMPLE
    return module


class FrontierRankCliTest(unittest.TestCase):
    def run_main(self, argv):
        module = load_frontier_rank()
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
            module.main(argv)
        return stdout.getvalue()

    def test_unknown_flag_is_a_usage_error(self):
        module = load_frontier_rank()
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                module.main(["--winner-only"])
        self.assertEqual(caught.exception.code, 2)

    def test_conflicting_modes_are_a_usage_error(self):
        module = load_frontier_rank()
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                module.main(["--json", "--winners-only"])
        self.assertEqual(caught.exception.code, 2)

    def test_winners_only_still_works(self):
        self.assertEqual(self.run_main(["--winners-only"]), "sigma0_gate_beta05\n")

    def test_json_still_works(self):
        self.assertIn('"config_name": "sigma0_gate_beta05"', self.run_main(["--json"]))


if __name__ == "__main__":
    unittest.main()
