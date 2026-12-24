"""Hostile config container identities for optimizer_from_config."""

from __future__ import annotations

from types import MappingProxyType

import pytest

from alberta_framework.core.baseline_optimizers import Adam
from alberta_framework.core.optimizers import optimizer_from_config


class _Subclass(dict):
    pass


@pytest.mark.parametrize(
    "hostile",
    [None, 5, "config", [], [("type", "Adam")], (("type", "Adam"),)],
)
def test_optimizer_from_config_rejects_non_dict(hostile) -> None:
    with pytest.raises(ValueError, match=r"optimizer config must be an exact dict"):
        optimizer_from_config(hostile)


def test_optimizer_from_config_rejects_dict_subclass_and_proxy() -> None:
    valid = Adam().to_config()
    with pytest.raises(ValueError, match=r"optimizer config must be an exact dict"):
        optimizer_from_config(_Subclass(valid))
    with pytest.raises(ValueError, match=r"optimizer config must be an exact dict"):
        optimizer_from_config(MappingProxyType(dict(valid)))


def test_optimizer_from_config_exact_dict_unchanged() -> None:
    assert isinstance(optimizer_from_config(Adam().to_config()), Adam)
