"""Hostile-input gates for the public state factories in core.types.

The optimizer classes validate these same scalars at construction
(ObGD: step_size positive, kappa nonnegative, gamma/lamda in [0, 1];
IDBD family: initial step positive, meta step nonnegative), but the
``create_*_state`` factories and the age/uptime readers accepted them
silently: ``create_obgd_state(True)`` built a 1-wide state,
``step_size=nan``/``gamma=2`` were stored verbatim, a string
``birth_timestamp`` leaked a bare ``TypeError`` from the subtraction,
and ``uptime_s="5"``/``True``/``-5`` were coerced or returned as-is.
"""

from types import SimpleNamespace

import pytest

from alberta_framework.core.types import (
    agent_age_s,
    agent_uptime_s,
    create_autotdidbd_state,
    create_obgd_state,
    create_tdidbd_state,
)

NAN = float("nan")
INF = float("inf")


@pytest.mark.parametrize("feature_dim", [True, 0, -3, 2.5, "3", None])
def test_factories_reject_hostile_feature_dim(feature_dim):
    for factory in (create_obgd_state, create_tdidbd_state, create_autotdidbd_state):
        with pytest.raises(ValueError, match="feature_dim"):
            factory(feature_dim)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"step_size": NAN},
        {"step_size": -1.0},
        {"step_size": 0.0},
        {"step_size": True},
        {"kappa": INF},
        {"kappa": -0.5},
        {"gamma": 2.0},
        {"gamma": NAN},
        {"lamda": -0.1},
        {"lamda": "0.5"},
    ],
)
def test_create_obgd_state_rejects_out_of_domain_scalars(kwargs):
    with pytest.raises(ValueError):
        create_obgd_state(3, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"initial_step_size": 0.0},
        {"initial_step_size": -0.1},
        {"initial_step_size": NAN},
        {"meta_step_size": NAN},
        {"meta_step_size": -0.01},
        {"trace_decay": 2.0},
        {"trace_decay": -0.5},
    ],
)
def test_create_tdidbd_state_rejects_out_of_domain_scalars(kwargs):
    with pytest.raises(ValueError):
        create_tdidbd_state(3, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"initial_step_size": 0.0},
        {"meta_step_size": INF},
        {"trace_decay": 1.5},
        {"normalizer_decay": 0.0},
        {"normalizer_decay": -100.0},
        {"normalizer_decay": NAN},
    ],
)
def test_create_autotdidbd_state_rejects_out_of_domain_scalars(kwargs):
    with pytest.raises(ValueError):
        create_autotdidbd_state(3, **kwargs)


@pytest.mark.parametrize("birth", ["x", NAN, INF, -1.0, True, None])
def test_agent_age_s_rejects_hostile_birth_timestamp(birth):
    with pytest.raises(ValueError, match="birth_timestamp"):
        agent_age_s(SimpleNamespace(birth_timestamp=birth))


@pytest.mark.parametrize("uptime", ["5", NAN, INF, -5.0, True, None])
def test_agent_uptime_s_rejects_hostile_uptime(uptime):
    with pytest.raises(ValueError, match="uptime_s"):
        agent_uptime_s(SimpleNamespace(uptime_s=uptime))


def test_valid_factory_and_reader_inputs_unchanged():
    obgd = create_obgd_state(3, step_size=0.5, kappa=0.0, gamma=1.0, lamda=0.25)
    assert obgd.traces.shape == (3,)
    assert float(obgd.step_size) == 0.5
    td = create_tdidbd_state(2, initial_step_size=1e-38)
    assert td.log_step_sizes.shape == (2,)
    auto = create_autotdidbd_state(2, normalizer_decay=100.0)
    assert float(auto.normalizer_decay) == 100.0
    assert agent_uptime_s(SimpleNamespace(uptime_s=2.5)) == 2.5
    assert agent_uptime_s(SimpleNamespace()) == 0.0
    assert agent_age_s(SimpleNamespace(birth_timestamp=0.0)) > 0.0
