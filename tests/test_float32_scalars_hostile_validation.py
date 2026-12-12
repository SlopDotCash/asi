"""Hostile-safe validation for float32 scalars."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from alberta_framework.core._float32_scalars import (
    validated_float32_scalar,
    validated_float32_scalar_with_ratio,
)


class _HostileFloat(float):
    calls = 0

    def as_integer_ratio(self) -> tuple[int, int]:
        type(self).calls += 1
        raise RuntimeError("ratio hook")

    def __float__(self) -> float:
        type(self).calls += 1
        raise RuntimeError("float hook")


class _StringSubclass(str):
    pass


class _HostileInt(int):
    def __index__(self) -> int:  # pragma: no cover
        raise AssertionError("index hook")

    def __repr__(self) -> str:  # pragma: no cover
        raise AssertionError("repr hook")


class _EvilStr(str):
    def __str__(self) -> str:  # pragma: no cover
        raise RuntimeError("str hook")

    def __repr__(self) -> str:  # pragma: no cover
        raise RuntimeError("repr hook")


def test_rejects_hostile_float_without_hook() -> None:
    _HostileFloat.calls = 0
    with pytest.raises(ValueError, match="finite real"):
        validated_float32_scalar("x", _HostileFloat(1.0))
    assert _HostileFloat.calls == 0
    _HostileFloat.calls = 0
    with pytest.raises(ValueError, match="finite real"):
        validated_float32_scalar_with_ratio("x", _HostileFloat(1.0))
    assert _HostileFloat.calls == 0


def test_rejects_string_subclass_name() -> None:
    with pytest.raises(ValueError, match="exact string"):
        validated_float32_scalar(_StringSubclass("x"), 1.0)
    with pytest.raises(ValueError, match="exact string"):
        validated_float32_scalar_with_ratio(_StringSubclass("x"), 1.0)


def test_hostile_name_repr_not_invoked() -> None:
    with pytest.raises(ValueError, match="exact string"):
        validated_float32_scalar(_EvilStr("x"), 1.0)
    with pytest.raises(ValueError, match="exact string"):
        validated_float32_scalar_with_ratio(_EvilStr("x"), 1.0)


def test_rejects_bool_value() -> None:
    with pytest.raises(ValueError, match="finite real"):
        validated_float32_scalar("x", True)
    with pytest.raises(ValueError, match="finite real"):
        validated_float32_scalar("x", np.bool_(True))


def test_rejects_string_subclass_value() -> None:
    with pytest.raises(ValueError, match="finite real"):
        validated_float32_scalar("x", _StringSubclass("1.0"))


def test_rejects_bool_positive_flag() -> None:
    with pytest.raises(ValueError, match="built-in bool"):
        validated_float32_scalar("x", 1.0, positive=1)
    with pytest.raises(ValueError, match="built-in bool"):
        validated_float32_scalar("x", 1.0, positive=_StringSubclass("true"))


def test_rejects_bool_upper_inclusive_flag() -> None:
    with pytest.raises(ValueError, match="built-in bool"):
        validated_float32_scalar("x", 0.5, upper=1.0, upper_inclusive=1)


def test_rejects_hostile_float_lower_without_hook() -> None:
    _HostileFloat.calls = 0
    with pytest.raises(ValueError, match="lower must be"):
        validated_float32_scalar("x", 0.5, lower=_HostileFloat(0.1))
    assert _HostileFloat.calls == 0


def test_rejects_string_subclass_lower() -> None:
    with pytest.raises(ValueError, match="lower must be"):
        validated_float32_scalar("x", 0.5, lower=_StringSubclass("0.1"))


def test_rejects_hostile_float_upper_without_hook() -> None:
    _HostileFloat.calls = 0
    with pytest.raises(ValueError, match="upper must be"):
        validated_float32_scalar("x", 0.5, upper=_HostileFloat(1.0))
    assert _HostileFloat.calls == 0


def test_valid_int_float_fraction_numpy_pass() -> None:
    assert validated_float32_scalar("x", 2) == pytest.approx(2.0)
    assert validated_float32_scalar("x", 0.5) == pytest.approx(0.5)
    assert validated_float32_scalar("x", Fraction(1, 3)) == pytest.approx(
        validated_float32_scalar("x", 1 / 3)
    )
    assert validated_float32_scalar("x", np.float64(0.5)) == pytest.approx(0.5)
    assert validated_float32_scalar("x", np.int32(7)) == pytest.approx(7.0)
    s, n, d = validated_float32_scalar_with_ratio("x", 1.5)
    assert s == pytest.approx(1.5)
    assert n == 3 and d == 2


def test_valid_bounds_and_domain_pass() -> None:
    assert validated_float32_scalar("x", 0.5, lower=0.0, upper=1.0) == pytest.approx(0.5)
    assert validated_float32_scalar(
        "x", 1.0, lower=0.0, upper=1.0, upper_inclusive=True
    ) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="must be"):
        validated_float32_scalar(
            "x", 1.0, lower=0.0, upper=1.0, upper_inclusive=False
        )
    with pytest.raises(ValueError, match="must be"):
        validated_float32_scalar("x", 0.0, positive=True)
    assert validated_float32_scalar("x", 0.1, positive=True) == pytest.approx(0.1)


def test_value_on_inclusive_bound_is_legal_when_narrowing_crosses_it() -> None:
    # 0.7 narrows down to 0.699999988079071 and 0.99 narrows up to
    # 0.9900000095367432. At the float32 sink the value equals the bound, so
    # an inclusive bound must admit it; comparing the narrowed value against
    # the exact bound rejected both directions.
    assert validated_float32_scalar("x", 0.7, lower=0.7) == pytest.approx(0.7)
    assert validated_float32_scalar("x", 0.99, upper=0.99) == pytest.approx(0.99)
    assert validated_float32_scalar(
        "x", 0.7, lower=0.7, upper=0.7
    ) == pytest.approx(0.7)


def test_narrowing_onto_excluded_end_of_half_open_interval_is_refused() -> None:
    # The excluded end need not be binary32-exact: 0.7 and 0.70000001 share
    # one float32, so a value of 0.7 is consumed as the excluded endpoint.
    with pytest.raises(ValueError, match="once narrowed"):
        validated_float32_scalar(
            "x", 0.7, lower=0.0, upper=0.70000001, upper_inclusive=False
        )


def test_exact_domain_still_rejects_values_outside_the_bound() -> None:
    # Sharing the bound's float32 does not excuse an exact value outside it.
    with pytest.raises(ValueError, match=r"must be >= 0\.7"):
        validated_float32_scalar("x", 0.69999999, lower=0.7)
    with pytest.raises(ValueError, match=r"must be in \[-inf, 0\.99\]"):
        validated_float32_scalar("x", 0.99000001, upper=0.99)
