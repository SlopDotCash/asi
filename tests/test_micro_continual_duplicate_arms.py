"""A repeated ladder arm must be refused before any shard work.

``--arms sgd_raw sgd_raw`` re-ran (or shard-skipped) the same
(arm, seed) pairs and only failed afterwards in merge_micro_shards
as a duplicate-shard traceback, after the whole ladder had run.
"""
import contextlib
import io
import unittest
from pathlib import Path
from unittest import mock

from alberta_framework.benchmarks import micro_continual


class DuplicateArmsTests(unittest.TestCase):
    def test_duplicate_arms_are_refused_before_running(self):
        stderr = io.StringIO()
        with mock.patch.object(
            micro_continual, "_run_or_skip_shard",
            return_value=Path("shard.json"),
        ) as run_shard:
            with contextlib.redirect_stderr(stderr), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    micro_continual.main([
                        "ladder", "--family", "input_permutation",
                        "--seeds", "0", "--arms", "sgd_raw", "sgd_raw",
                        "--out", "out",
                    ])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("--arms must not repeat an arm", stderr.getvalue())
        run_shard.assert_not_called()


if __name__ == "__main__":
    unittest.main()
