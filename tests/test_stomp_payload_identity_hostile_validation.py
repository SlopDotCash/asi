"""Hostile payload/state identities for STOMP checkpoint payload helpers."""

from __future__ import annotations

from types import MappingProxyType

import pytest

from alberta_framework.core import options as mod


class _Subclass(dict):
    pass


@pytest.mark.parametrize(
    "hostile", [None, 5, "payload", [], [("a", 1)], (("a", 1),)]
)
def test_load_rejects_non_dict_payload(hostile) -> None:
    with pytest.raises(ValueError, match=r"payload must be an exact dict"):
        mod.load_stomp_state_with_migration(hostile)


def test_load_rejects_dict_subclass_and_proxy() -> None:
    with pytest.raises(ValueError, match=r"payload must be an exact dict"):
        mod.load_stomp_state_with_migration(_Subclass())
    with pytest.raises(ValueError, match=r"payload must be an exact dict"):
        mod.load_stomp_state_with_migration(MappingProxyType({}))


@pytest.mark.parametrize("hostile", [None, 5, "state", {}])
def test_to_payload_rejects_non_state(hostile) -> None:
    with pytest.raises(TypeError, match=r"state must be an exact"):
        mod.stomp_state_to_checkpoint_payload(hostile)
