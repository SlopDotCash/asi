"""Mode-irrelevant ceiling options must be refused, not silently dropped.

``batch`` never reads --spec/--n-tasks, the ceiling modes never read
--epochs/--batch-size, and only ``carried`` reads --n-tasks, so e.g.
``stationary --n-tasks 5`` silently ran the fixed 1-task shard and
``batch --spec other`` silently ran the batch reference.
"""
import contextlib
import io
import unittest
from pathlib import Path
from unittest import mock

from alberta_framework.benchmarks import ipmnist_ceiling

_BASE = ["--output-dir", "out", "--seed", "1"]


class ModeOptionTests(unittest.TestCase):
    def run_main(self, argv):
        stderr = io.StringIO()
        with mock.patch.object(
            ipmnist_ceiling, "run_batch_reference", return_value=Path("b.json")
        ) as batch, mock.patch.object(
            ipmnist_ceiling, "run_and_publish", return_value=Path("c.npz")
        ) as publish:
            with contextlib.redirect_stderr(stderr), \
                    contextlib.redirect_stdout(io.StringIO()):
                try:
                    code = ipmnist_ceiling.main(argv)
                except SystemExit as error:
                    code = error.code
        return code, stderr.getvalue(), batch, publish

    def test_irrelevant_options_are_refused(self):
        for argv in (
            ["batch"] + _BASE + ["--spec", "other"],
            ["batch"] + _BASE + ["--n-tasks", "5"],
            ["stationary"] + _BASE + ["--epochs", "3"],
            ["full"] + _BASE + ["--batch-size", "64"],
            ["stationary"] + _BASE + ["--n-tasks", "5"],
            ["full"] + _BASE + ["--n-tasks", "5"],
        ):
            code, err, batch, publish = self.run_main(argv)
            self.assertEqual(code, 2, argv)
            self.assertIn("does not accept", err)
            batch.assert_not_called()
            publish.assert_not_called()

    def test_relevant_options_still_run_with_defaults(self):
        code, _, batch, _ = self.run_main(["batch"] + _BASE)
        self.assertEqual(code, 0)
        self.assertEqual(batch.call_args.kwargs["epochs"], 30)
        self.assertEqual(batch.call_args.kwargs["batch_size"], 128)

        code, _, _, publish = self.run_main(
            ["carried"] + _BASE + ["--n-tasks", "5"])
        self.assertEqual(code, 0)
        self.assertEqual(publish.call_args.kwargs["n_tasks"], 5)
        self.assertEqual(
            publish.call_args.kwargs["spec_name"], "sigma0_ndecay099")


if __name__ == "__main__":
    unittest.main()
