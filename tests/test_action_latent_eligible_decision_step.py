"""A protocol with no eligible decision step must be refused.

With ``warmup_steps == steps`` (or warmup covering every
non-exploration step) the latent arms never make a decision query
and silently degenerate to the decision-off control.
"""
import unittest

from alberta_framework.benchmarks.action_conditioned_latent import (
    ActionLatentProtocol,
)


class EligibleDecisionStepTests(unittest.TestCase):
    def test_no_eligible_step_refused(self):
        for kwargs in (
            {"steps": 4, "phase_length": 2, "warmup_steps": 4,
             "exploration_period": 2},
            {"steps": 4, "phase_length": 2, "warmup_steps": 3,
             "exploration_period": 3},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(
                        ValueError, "eligible decision step"):
                    ActionLatentProtocol(**kwargs)

    def test_eligible_protocol_still_accepted(self):
        protocol = ActionLatentProtocol(
            steps=8, phase_length=2, warmup_steps=1, exploration_period=2)
        self.assertEqual(protocol.steps, 8)


if __name__ == "__main__":
    unittest.main()
