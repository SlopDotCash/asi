import numpy as np
import pytest

from alberta_framework.streams.partial_observation import (
    MaskMode,
    PartialObservationWrapper,
)


class _Inner:
    feature_dim = 2


_MASK = np.array([True, False])


def test_wrapper_rejects_arguments_for_other_modes() -> None:
    with pytest.raises(ValueError, match="mask_prob"):
        PartialObservationWrapper(
            _Inner(), mode=MaskMode.FIXED, fixed_mask=_MASK, mask_prob=0.9
        )
    with pytest.raises(ValueError, match="fixed_mask"):
        PartialObservationWrapper(
            _Inner(), mode=MaskMode.RANDOM, fixed_mask=_MASK
        )
    with pytest.raises(ValueError, match="schedule"):
        PartialObservationWrapper(
            _Inner(), mode=MaskMode.RANDOM, schedule=(_MASK,)
        )
    with pytest.raises(ValueError, match="fixed_mask"):
        PartialObservationWrapper(
            _Inner(), mode=MaskMode.PERIODIC, schedule=(_MASK,), fixed_mask=_MASK
        )


def test_wrapper_accepts_each_mode_with_its_own_argument() -> None:
    PartialObservationWrapper(_Inner(), mode=MaskMode.FIXED, fixed_mask=_MASK)
    PartialObservationWrapper(_Inner(), mode=MaskMode.RANDOM, mask_prob=0.9)
    PartialObservationWrapper(_Inner(), mode=MaskMode.PERIODIC, schedule=(_MASK,))
