"""Boundary tests for the security JSON node budget.

The root mapping counts as one of the 4096 JSON nodes.  A record at the
boundary must therefore be rejected when it is constructed, not accepted
and then rejected by the canonical revalidation in ``to_dict``.
"""

from __future__ import annotations

import pytest

from alberta_framework.security import SecurityAction, SecurityRolloutStep


def _step(policy_metadata: dict[str, object]) -> SecurityRolloutStep:
    return SecurityRolloutStep(
        state=(0.0,),
        action=SecurityAction.PASS,
        reward=0.0,
        next_state=(0.0,),
        terminated=False,
        policy_metadata=policy_metadata,  # type: ignore[arg-type]
    )


def test_rollout_metadata_at_node_budget_round_trips() -> None:
    # Root mapping + 4095 scalar values = 4096 nodes.
    step = _step({f"k{index}": 0 for index in range(4095)})
    assert len(step.to_dict()["policy_metadata"]) == 4095


def test_rollout_metadata_over_node_budget_is_rejected_at_construction() -> None:
    # Root mapping + 4096 scalar values = 4097 nodes.
    with pytest.raises(ValueError, match="JSON value resource limit"):
        _step({f"k{index}": 0 for index in range(4096)})


def test_rollout_nested_metadata_counts_root_and_container() -> None:
    # Root mapping + list + 4094 scalar values = 4096 nodes.
    step = _step({"values": [0] * 4094})
    assert len(step.to_dict()["policy_metadata"]["values"]) == 4094

    with pytest.raises(ValueError, match="JSON value resource limit"):
        _step({"values": [0] * 4095})
