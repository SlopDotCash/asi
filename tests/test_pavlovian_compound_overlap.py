"""A compound CS must be additional to, not sampled as, the trial CS.

compound_index in cs_active meant trials sampling that CS activated only it
(maximum of identical one-hots), silently degrading a compound/blocking
phase to single-CS trials.
"""

import pytest

from alberta_framework.streams.pavlovian import PavlovianPhase


def _phase(cs_active, compound_index):
    return PavlovianPhase(
        name="compound",
        n_steps=10,
        cs_us_contingency=1.0,
        cs_active=cs_active,
        compound_index=compound_index,
    )


@pytest.mark.parametrize("cs_active", [(1,), (0, 1)])
def test_compound_index_must_not_overlap_cs_active(cs_active):
    with pytest.raises(ValueError, match="compound_index"):
        _phase(cs_active, compound_index=1)


def test_disjoint_compound_is_accepted():
    phase = _phase((0,), compound_index=1)
    assert phase.compound_index == 1


def test_disabled_compound_is_accepted():
    phase = _phase((0, 1), compound_index=-1)
    assert phase.compound_index == -1
