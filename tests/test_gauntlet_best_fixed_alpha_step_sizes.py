"""best_fixed_alpha_errors must reject an unusable step-size grid up front."""

from typing import Any, cast

import pytest

from alberta_framework.streams.gauntlet import best_fixed_alpha_errors


def _unreachable_learner(alpha: float) -> Any:
    raise AssertionError(f"learner factory must not run for alpha={alpha!r}")


@pytest.mark.parametrize(
    "step_sizes",
    [
        (),
        (0.0,),
        (-0.1,),
        (float("nan"),),
        (float("inf"),),
        (True,),
        ("0.1",),
        (0.1, -0.2),
    ],
)
def test_best_fixed_alpha_rejects_unusable_step_sizes(step_sizes: Any) -> None:
    with pytest.raises(ValueError, match="step_sizes"):
        best_fixed_alpha_errors(
            _unreachable_learner,
            cast(Any, None),
            1,
            cast(Any, None),
            step_sizes=step_sizes,
        )
