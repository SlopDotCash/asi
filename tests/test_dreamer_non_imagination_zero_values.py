"""Non-imagination arms must report exact zero final action values.

Only ``guarded_imagination`` updates the action values in
``_run_arm``; ``imagination_off`` and ``privileged_task_control``
keep the zero initialisation, so a nonzero pair is impossible.
"""
import unittest

from alberta_framework.benchmarks.dreamer_continual_development import (
    ArmResult,
    ResourceReceipt,
)


def receipt():
    return ResourceReceipt(
        environment_steps=3, world_model_updates=3, world_model_queries=3,
        replay_inserts=3, replay_samples=0, imagination_proposals=0,
        imagination_accepts=0, imagined_value_updates=0,
        logical_compute_units=9, persistent_bytes=8, peak_replay_bytes=24,
        elapsed_ns=0)


class NonImaginationZeroValueTests(unittest.TestCase):
    def test_nonzero_values_refused_for_non_imagination_arms(self):
        for arm_id, eligible in (("imagination_off", True),
                                 ("privileged_task_control", False)):
            with self.subTest(arm_id=arm_id):
                with self.assertRaisesRegex(
                        ValueError, "nonzero final action values"):
                    ArmResult(
                        arm_id=arm_id, task_returns=(0.0, 0.0, 0.0),
                        final_action_values=(0.1, 0.0), receipt=receipt(),
                        candidate_eligible=eligible)

    def test_zero_and_imagination_values_still_accepted(self):
        off = ArmResult(
            arm_id="imagination_off", task_returns=(0.0, 0.0, 0.0),
            final_action_values=(0.0, 0.0), receipt=receipt(),
            candidate_eligible=True)
        self.assertEqual(off.final_action_values, (0.0, 0.0))
        imagined = ArmResult(
            arm_id="guarded_imagination", task_returns=(0.0, 0.0, 0.0),
            final_action_values=(0.1, -0.2), receipt=receipt(),
            candidate_eligible=True)
        self.assertEqual(imagined.final_action_values, (0.1, -0.2))


if __name__ == "__main__":
    unittest.main()
