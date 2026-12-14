import pytest

from alberta_framework.security import SecurityAction, SecurityRolloutStep


@pytest.mark.parametrize(
    ("state", "next_state"),
    [((), ()), ((0.0,), ()), ((0.0, 1.0), (0.0,))],
)
def test_rollout_step_rejects_empty_or_mismatched_states(
    state: tuple[float, ...], next_state: tuple[float, ...]
) -> None:
    with pytest.raises(ValueError, match="non-empty and equally sized"):
        SecurityRolloutStep(
            state=state,
            action=SecurityAction.PASS,
            reward=0.0,
            next_state=next_state,
            terminated=False,
        )
