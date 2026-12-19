"""Registry-row safety for the wave-2 genome translator.

translate_wave2.py prints tuples meant to be pasted into a screening-arm
registry, with each promoted row's description on a comment line. A
description containing a newline broke out of that comment into bare
lines, and a non-finite or boolean config value printed as a bare
``nan``/``inf`` (or a silent 1.0), so a torn search artifact produced a
registry that either failed to load or silently differed from the genome.
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "outputs/rule_discovery/translate_wave2.py"
FLAGS = (
    "norm", "shift_reset", "gate", "decay_to_init", "surprise_budget",
    "meta_decay", "utility_shift_reset", "w1_shift_reset", "hidden_rms",
    "rls_head", "rls_reset_p", "nb_member", "lr_anneal", "layer_lr",
    "kalman_norm",
)
PARAMS = (
    "lr", "weight_decay", "norm_decay", "fast_decay", "shift_k",
    "utility_decay", "gate_beta", "surprise_gain", "surprise_fast",
    "surprise_slow", "meta_gain", "rls_lambda", "nb_decay", "vote_decay",
    "anneal_lo", "anneal_hi", "layer_lr_ratio", "kalman_q",
)


def payload(**row_over):
    config = {name: 0.0 for name in FLAGS}
    config.update({name: 0.1 for name in PARAMS})
    row = {
        "description": "norm | lr=0.1",
        "holdout_accuracy": 0.5,
        "holdout_per_task": [0.5, 0.5],
        "config": config,
    }
    row.update(row_over)
    return {"baseline": {"holdout_accuracy": 0.4}, "promoted": [row]}


class TranslateWave2RegistryRows(unittest.TestCase):
    def run_script(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "search.json"
            path.write_text(json.dumps(data))
            return subprocess.run(
                [sys.executable, str(SCRIPT), str(path)],
                capture_output=True, text=True, timeout=120,
            )

    def test_valid_row_translates(self):
        result = self.run_script(payload())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('"disc2_r1"', result.stdout)
        self.assertIn('"disc2_r1_pscale"', result.stdout)

    def test_torn_rows_refused_before_any_output(self):
        bad_config = payload()["promoted"][0]["config"]
        cases = [
            payload(description="norm\nINJECTED = True"),
            payload(config={**bad_config, "lr": float("nan")}),
            payload(config={**bad_config, "lr": True}),
            payload(config={**bad_config, "norm": 0.5}),
            payload(holdout_accuracy=float("inf")),
        ]
        for data in cases:
            with self.subTest(data=str(data)[:80]):
                result = self.run_script(data)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("disc2_r1", result.stdout)
                self.assertNotIn("INJECTED", result.stdout)


if __name__ == "__main__":
    unittest.main()
