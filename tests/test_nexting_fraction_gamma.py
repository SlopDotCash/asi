from fractions import Fraction

import jax.numpy as jnp
import numpy as np

from alberta_framework.utils.nexting import forward_view_returns, multi_horizon_returns


def test_fraction_gamma_and_terminal_read_as_their_floats():
    cumulants = jnp.array([1.0, 1.0], dtype=jnp.float64)
    got = forward_view_returns(
        cumulants, Fraction(1, 2), terminal_value=Fraction(1, 4)
    )
    want = forward_view_returns(cumulants, 0.5, terminal_value=0.25)
    assert np.allclose(np.asarray(got), np.asarray(want))


def test_fraction_gammas_read_as_their_floats():
    cumulants = jnp.array([1.0, 1.0], dtype=jnp.float64)
    got = multi_horizon_returns(cumulants, [Fraction(1, 2), Fraction(9, 10)])
    want = multi_horizon_returns(cumulants, [0.5, 0.9])
    assert np.allclose(np.asarray(got), np.asarray(want))
